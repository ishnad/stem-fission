"""Pure-PyTorch BS-RoFormer-SW (6-stem) loader and guitar-from-other separator.

Matches the checkpoint layout of FractalSurfer/BS-RoFormer-SW-6stem
(BS-Rofo-SW-Fixed.ckpt / BS-Rofo-SW-Fixed.yaml) with zero extra pip dependencies.
"""

from __future__ import annotations

import gc
import hashlib
import os
import threading
import time
import urllib.request
from collections import deque
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

BS_ROFORMER_SW_URL = (
    "https://huggingface.co/FractalSurfer/BS-RoFormer-SW-6stem/resolve/main/BS-Rofo-SW-Fixed.ckpt"
)
BS_ROFORMER_SW_FILENAME = "BS-Rofo-SW-Fixed.ckpt"
BS_ROFORMER_SW_SHA256 = "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e"

BS_ROFORMER_SW_STEMS = ("bass", "drums", "other", "vocals", "guitar", "piano")
GUITAR_STEM_INDEX = 4
BS_ROFORMER_SW_CHUNK_SIZE = 588800
BS_ROFORMER_SW_OVERLAP = 2
BS_ROFORMER_SW_SAMPLE_RATE = 44100

DEFAULT_FREQS_PER_BANDS: tuple[int, ...] = (
    (2,) * 24 + (4,) * 12 + (12,) * 8 + (24,) * 8 + (48,) * 8 + (128, 129)
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        freqs = 1.0 / (10000.0 ** (torch.arange(0, dim, 2).float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    def rotate_queries_or_keys(self, t: Tensor) -> Tensor:
        seq_len = t.shape[-2]
        freqs = self.freqs.float()
        positions = torch.arange(seq_len, device=t.device, dtype=freqs.dtype)
        angles = torch.outer(positions, freqs)
        cos = angles.cos()
        sin = angles.sin()
        tf = t.float()
        x0 = tf[..., 0::2]
        x1 = tf[..., 1::2]
        rotated = torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2)
        return rotated.to(t.dtype)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        dim_inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim),
            nn.Linear(dim, dim_inner),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_inner, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        dropout: float = 0.0,
        rotary_embed: RotaryEmbedding | None = None,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        dim_inner = heads * dim_head

        self.rotary_embed = rotary_embed
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, dim_inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(
            nn.Linear(dim_inner, dim, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(x)
        qkv = self.to_qkv(x).unflatten(-1, (3, self.heads, self.dim_head))
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        if self.rotary_embed is not None:
            q = self.rotary_embed.rotate_queries_or_keys(q)
            k = self.rotary_embed.rotate_queries_or_keys(k)
        out = F.scaled_dot_product_attention(q, k, v)
        gates = self.to_gates(x).transpose(1, 2).unsqueeze(-1).sigmoid()
        out = (out * gates).transpose(1, 2).flatten(-2)
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        depth: int,
        dim_head: int = 64,
        heads: int = 8,
        attn_dropout: float = 0.0,
        ff_dropout: float = 0.0,
        ff_mult: int = 4,
        norm_output: bool = True,
        rotary_embed: RotaryEmbedding | None = None,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            attn = Attention(
                dim=dim,
                heads=heads,
                dim_head=dim_head,
                dropout=attn_dropout,
                rotary_embed=rotary_embed,
            )
            self.layers.append(nn.ModuleList([attn, FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout)]))
        self.norm: nn.Module = RMSNorm(dim) if norm_output else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(nn.Module):
    def __init__(self, dim: int, dim_inputs: tuple[int, ...]) -> None:
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = nn.ModuleList(
            [nn.Sequential(RMSNorm(dim_in), nn.Linear(dim_in, dim)) for dim_in in dim_inputs]
        )

    def forward(self, x: Tensor) -> Tensor:
        parts = x.split(self.dim_inputs, dim=-1)
        outs = [to_feature(part) for part, to_feature in zip(parts, self.to_features)]
        return torch.stack(outs, dim=-2)


def _mlp(dim_in: int, dim_out: int, dim_hidden: int, depth: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    dims = (dim_in, *((dim_hidden,) * (depth - 1)), dim_out)
    for idx, (d_in, d_out) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(d_in, d_out))
        if idx < len(dims) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class MaskEstimator(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_inputs: tuple[int, ...],
        depth: int = 2,
        mlp_expansion_factor: int = 4,
    ) -> None:
        super().__init__()
        dim_hidden = dim * mlp_expansion_factor
        self.to_freqs = nn.ModuleList(
            [
                nn.Sequential(_mlp(dim, dim_in * 2, dim_hidden=dim_hidden, depth=depth), nn.GLU(dim=-1))
                for dim_in in dim_inputs
            ]
        )

    def forward(self, x: Tensor) -> Tensor:
        bands = x.unbind(dim=-2)
        outs = [mlp(band) for band, mlp in zip(bands, self.to_freqs)]
        return torch.cat(outs, dim=-1)


class BSRoformer(nn.Module):
    """Band-Split RoPE Transformer compatible with BS-Rofo-SW-Fixed.ckpt."""

    def __init__(
        self,
        dim: int = 256,
        *,
        depth: int = 12,
        stereo: bool = True,
        num_stems: int = 6,
        time_transformer_depth: int = 1,
        freq_transformer_depth: int = 1,
        freqs_per_bands: tuple[int, ...] = DEFAULT_FREQS_PER_BANDS,
        dim_head: int = 64,
        heads: int = 8,
        attn_dropout: float = 0.1,
        ff_dropout: float = 0.1,
        stft_n_fft: int = 2048,
        stft_hop_length: int = 512,
        stft_win_length: int = 2048,
        stft_normalized: bool = False,
        zero_dc: bool = True,
        mask_estimator_depth: int = 2,
        mlp_expansion_factor: int = 4,
    ) -> None:
        super().__init__()
        self.stereo = stereo
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.zero_dc = zero_dc
        self.stft_kwargs = {
            "n_fft": stft_n_fft,
            "hop_length": stft_hop_length,
            "win_length": stft_win_length,
            "normalized": stft_normalized,
        }
        expected_freqs = stft_n_fft // 2 + 1
        if sum(freqs_per_bands) != expected_freqs:
            raise ValueError(f"freqs_per_bands must sum to {expected_freqs}, got {sum(freqs_per_bands)}")

        time_rotary_embed = RotaryEmbedding(dim=dim_head)
        freq_rotary_embed = RotaryEmbedding(dim=dim_head)
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Transformer(
                            dim=dim,
                            depth=time_transformer_depth,
                            dim_head=dim_head,
                            heads=heads,
                            attn_dropout=attn_dropout,
                            ff_dropout=ff_dropout,
                            norm_output=False,
                            rotary_embed=time_rotary_embed,
                        ),
                        Transformer(
                            dim=dim,
                            depth=freq_transformer_depth,
                            dim_head=dim_head,
                            heads=heads,
                            attn_dropout=attn_dropout,
                            ff_dropout=ff_dropout,
                            norm_output=False,
                            rotary_embed=freq_rotary_embed,
                        ),
                    ]
                )
            )

        self.final_norm = RMSNorm(dim)
        freqs_per_bands_with_complex = tuple(2 * f * self.audio_channels for f in freqs_per_bands)
        self.band_split = BandSplit(dim=dim, dim_inputs=freqs_per_bands_with_complex)
        self.mask_estimators = nn.ModuleList(
            [
                MaskEstimator(
                    dim=dim,
                    dim_inputs=freqs_per_bands_with_complex,
                    depth=mask_estimator_depth,
                    mlp_expansion_factor=mlp_expansion_factor,
                )
                for _ in range(num_stems)
            ]
        )

    def forward(self, raw_audio: Tensor, active_stem_ids: list[int] | None = None) -> Tensor:
        """Maps ``raw_audio`` [batch, channels, samples] to [batch, stems, channels, samples]."""
        if raw_audio.ndim == 2:
            raw_audio = raw_audio.unsqueeze(1)
        batch, channels, samples = raw_audio.shape
        if channels != self.audio_channels:
            raise ValueError(f"Expected {self.audio_channels} channels, got {channels}")

        device = raw_audio.device
        with torch.autocast(device_type=device.type, enabled=False):
            stft_window = torch.hann_window(self.stft_kwargs["win_length"], device=device, dtype=torch.float32)
            stft_c = torch.stft(
                raw_audio.float().reshape(batch * channels, samples),
                **self.stft_kwargs,
                window=stft_window,
                return_complex=True,
            )
            n_freqs, n_frames = stft_c.shape[1], stft_c.shape[2]
            stft_real = torch.view_as_real(stft_c).reshape(batch, channels, n_freqs, n_frames, 2)
            # Match einops 'b s f t c -> b (f s) t c'
            stft_fs = stft_real.permute(0, 2, 1, 3, 4).reshape(batch, n_freqs * channels, n_frames, 2)
            # Match einops 'b f t c -> b t (f c)'
            x_in = stft_fs.permute(0, 2, 1, 3).reshape(batch, n_frames, n_freqs * channels * 2)

        x = self.band_split(x_in)
        for time_transformer, freq_transformer in self.layers:
            # Time axis: [b, t, f, d] -> [b*f, t, d]
            b, t, f, d = x.shape
            x = x.permute(0, 2, 1, 3).reshape(b * f, t, d)
            x = time_transformer(x)
            x = x.reshape(b, f, t, d).permute(0, 2, 1, 3)

            # Freq axis: [b, t, f, d] -> [b*t, f, d]
            x = x.reshape(b * t, f, d)
            x = freq_transformer(x)
            x = x.reshape(b, t, f, d)

        x = self.final_norm(x)
        heads = self.mask_estimators if active_stem_ids is None else [self.mask_estimators[i] for i in active_stem_ids]
        num_out = len(heads)
        mask = torch.stack([fn(x) for fn in heads], dim=1)
        # Match einops 'b n t (f c) -> b n f t c'
        mask = mask.unflatten(-1, (n_freqs * channels, 2)).transpose(2, 3)

        with torch.autocast(device_type=device.type, enabled=False):
            stft_complex = torch.view_as_complex(stft_fs.float().unsqueeze(1).contiguous())
            mask_complex = torch.view_as_complex(mask.float().contiguous())
            masked = stft_complex * mask_complex
            # Match einops 'b n (f s) t -> (b n s) f t'
            masked = (
                masked.unflatten(2, (n_freqs, channels))
                .permute(0, 1, 3, 2, 4)
                .reshape(batch * num_out * channels, n_freqs, n_frames)
            )
            if self.zero_dc:
                masked[:, 0] = 0.0
            recon = torch.istft(
                masked,
                **self.stft_kwargs,
                window=stft_window,
                return_complex=False,
                length=samples,
            )
        return recon.reshape(batch, num_out, channels, samples)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().lower()


def ensure_bs_roformer_sw_weights(
    weights_dir: str | Path | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> Path:
    """Ensures BS-Rofo-SW-Fixed.ckpt exists locally and passes SHA256 verification."""
    target_dir = Path(weights_dir) if weights_dir else (Path(torch.hub.get_dir()) / "checkpoints")
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / BS_ROFORMER_SW_FILENAME

    if target.is_file():
        if _sha256_file(target) == BS_ROFORMER_SW_SHA256:
            return target
        if log_cb is not None:
            log_cb(f"Existing {BS_ROFORMER_SW_FILENAME} failed SHA256 check; re-downloading...")
        target.unlink(missing_ok=True)

    if log_cb is not None:
        log_cb(f"Downloading {BS_ROFORMER_SW_FILENAME} (~667 MB) from Hugging Face...")
    tmp_path = target.with_suffix(".ckpt.tmp")
    try:
        req = urllib.request.Request(BS_ROFORMER_SW_URL, headers={"User-Agent": "stem-fission-web/1.0"})
        downloaded = 0
        last_pct = -1
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            while chunk := resp.read(4 * 1024 * 1024):
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0 and log_cb is not None:
                    pct = int(100 * downloaded / total)
                    if pct >= last_pct + 20:
                        last_pct = pct
                        log_cb(f"Downloading {BS_ROFORMER_SW_FILENAME}: {pct}% ({downloaded / 1024**2:.0f}/{total / 1024**2:.0f} MB)")
        actual_hash = _sha256_file(tmp_path)
        if actual_hash != BS_ROFORMER_SW_SHA256:
            raise RuntimeError(
                f"SHA256 mismatch for {BS_ROFORMER_SW_FILENAME}: expected {BS_ROFORMER_SW_SHA256}, got {actual_hash}"
            )
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    if log_cb is not None:
        log_cb(f"Downloaded and verified {BS_ROFORMER_SW_FILENAME}.")
    return target


def _unwrap_state_dict(raw: object) -> dict[str, Tensor]:
    if not isinstance(raw, dict):
        raise ValueError(f"Expected checkpoint dict, got {type(raw).__name__}")
    state = raw
    for key in ("state", "state_dict", "model_state_dict"):
        if key in state and isinstance(state[key], dict):
            state = state[key]
    cleaned: dict[str, Tensor] = {}
    for name, tensor in state.items():
        new_name = name.replace("_orig_mod.", "")
        if new_name.startswith("module."):
            new_name = new_name[len("module.") :]
        cleaned[new_name] = tensor
    return cleaned


def load_bs_roformer_sw(
    device: torch.device,
    weights_dir: str | Path | None = None,
    log_cb: Callable[[str], None] | None = None,
) -> BSRoformer:
    """Downloads (if missing) and loads BS-RoFormer-SW onto ``device``."""
    ckpt_path = ensure_bs_roformer_sw_weights(weights_dir=weights_dir, log_cb=log_cb)
    if log_cb is not None:
        log_cb(f"Loading BS-RoFormer-SW from {ckpt_path} onto {device}...")
    try:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        # Checkpoint SHA256 was already verified above.
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = _unwrap_state_dict(raw)
    model = BSRoformer()
    model.load_state_dict(state, strict=True)
    model.to(device).eval().requires_grad_(False)
    return model


def _build_window(chunk_size: int, fade_size: int) -> Tensor:
    window = torch.ones(chunk_size, dtype=torch.float32)
    if fade_size > 0:
        window[:fade_size] = torch.linspace(0, 1, fade_size)
        window[-fade_size:] = torch.linspace(1, 0, fade_size)
    return window


def estimate_bs_roformer_chunks(
    num_samples: int,
    *,
    chunk_size: int = BS_ROFORMER_SW_CHUNK_SIZE,
    overlap: int = BS_ROFORMER_SW_OVERLAP,
) -> int:
    """Returns the exact number of overlap-add chunks BS-RoFormer-SW will process."""
    if num_samples <= 0:
        return 0
    step = max(1, chunk_size // max(1, overlap))
    border = chunk_size - step
    total_len = num_samples + 2 * border if (num_samples > 2 * border and border > 0) else num_samples
    return len(range(0, total_len, step))


@torch.inference_mode()
def separate_guitar_from_other(
    other_waveform: Tensor,
    sample_rate: int,
    *,
    device: torch.device,
    weights_dir: str | Path | None = None,
    cancel_event: threading.Event | None = None,
    cancel_exc: type[Exception] = RuntimeError,
    on_progress: Callable[[int, int, float, float | None], None] | None = None,
    log_cb: Callable[[str], None] | None = None,
    overlap: int = BS_ROFORMER_SW_OVERLAP,
    chunk_size: int = BS_ROFORMER_SW_CHUNK_SIZE,
    model: BSRoformer | None = None,
) -> tuple[Tensor, Tensor]:
    """Splits ``other_waveform`` into ``(guitar, other_no_guitar)`` at 44100 Hz stereo float32."""
    if sample_rate != BS_ROFORMER_SW_SAMPLE_RATE:
        raise ValueError(f"Expected {BS_ROFORMER_SW_SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
    if other_waveform.ndim != 2 or other_waveform.shape[0] not in (1, 2) or other_waveform.shape[1] == 0:
        raise ValueError(f"Expected mono or stereo waveform [channels, samples], got {list(other_waveform.shape)}")
    if cancel_event is not None and cancel_event.is_set():
        raise cancel_exc("Cancelled before BS-RoFormer-SW guitar split.")

    other_cpu = other_waveform.to("cpu", torch.float32).expand(2, -1).contiguous()
    length_init = other_cpu.shape[-1]
    step = max(1, chunk_size // max(1, overlap))
    border = chunk_size - step
    fade_size = min(chunk_size // 10, border) if border > 0 else chunk_size // 10
    base_window = _build_window(chunk_size, fade_size) if border > 0 else torch.ones(chunk_size, dtype=torch.float32)

    if length_init > 2 * border and border > 0:
        padded = F.pad(other_cpu, (border, border), mode="reflect")
        pad_offset = border
    else:
        padded = other_cpu
        pad_offset = 0

    total_len = padded.shape[-1]
    starts = list(range(0, total_len, step))
    total_chunks = len(starts)
    result = torch.zeros_like(padded)
    counter = torch.zeros(total_len, dtype=torch.float32)

    owns_model = model is None
    active_model = model
    recent_durations: deque[float] = deque(maxlen=6)
    t_start = time.monotonic()

    try:
        if active_model is None:
            active_model = load_bs_roformer_sw(device=device, weights_dir=weights_dir, log_cb=log_cb)
        if on_progress is not None:
            on_progress(0, total_chunks, 0.0, None)

        use_amp = device.type == "cuda"
        for idx, start in enumerate(starts, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise cancel_exc("Cancelled during BS-RoFormer-SW guitar split.")
            c_t0 = time.monotonic()
            part = padded[:, start : start + chunk_size]
            seg_len = part.shape[-1]
            if seg_len < chunk_size:
                pad_mode = "reflect" if seg_len > chunk_size // 2 else "constant"
                part_in = F.pad(part, (0, chunk_size - seg_len), mode=pad_mode)
            else:
                part_in = part

            batch_in = part_in.unsqueeze(0).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                pred = active_model(batch_in, active_stem_ids=[GUITAR_STEM_INDEX])
            guitar_chunk = pred[0, 0, :, :seg_len].to("cpu", torch.float32)

            win = base_window[:seg_len].clone()
            if fade_size > 0 and start == 0:
                win[: min(fade_size, seg_len)] = 1.0
            if fade_size > 0 and start + chunk_size >= total_len:
                win[-min(fade_size, seg_len) :] = 1.0

            result[:, start : start + seg_len] += guitar_chunk * win
            counter[start : start + seg_len] += win

            chunk_dt = time.monotonic() - c_t0
            if not (device.type == "cuda" and idx == 1 and total_chunks > 1):
                recent_durations.append(chunk_dt)
            elapsed = time.monotonic() - t_start
            remaining = total_chunks - idx
            if remaining == 0:
                eta: float | None = 0.0
            elif recent_durations:
                eta = (sum(recent_durations) / len(recent_durations)) * remaining
            else:
                eta = None
            if on_progress is not None:
                on_progress(idx, total_chunks, elapsed, eta)

        guitar = (result / counter.clamp(min=1e-8))[:, pad_offset : pad_offset + length_init].contiguous()
        other_no_guitar = (other_cpu - guitar).contiguous()
        return guitar, other_no_guitar
    finally:
        if owns_model and active_model is not None:
            del active_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

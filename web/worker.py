"""Background single-GPU extraction queue and audio pipeline."""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import torch
import torch.nn.functional as F
import torchaudio

import stem_fission.separator as _sep_mod
from stem_fission import MODELS, QUALITY, StemSeparator, load_audio, save_wav
from stem_fission.pipeline import CHUNK_LENGTH
from stem_fission.separator import CHANNELS, HEAD_DIM, HOP_LENGTH, SAMPLE_RATE, SpectralAttention, TransformerBlock
from web.bs_roformer import estimate_bs_roformer_chunks, separate_guitar_from_other
from web.config import AppConfig, DATA_DIR, JOBS_PATH, TMP_DIR, validate_output_dir

os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(DATA_DIR / "inductor_cache"))
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

TARGET_CHANNELS = CHANNELS  # 2 (Stereo)
TARGET_SAMPLE_RATE = SAMPLE_RATE  # 44100 Hz
TARGET_BITS = 32  # 32-bit IEEE float WAV

COMBINE_PRESETS: dict[str, dict] = {
    "guitar_with_vocals": {
        "label": "Guitar Backing Track With Vocals",
        "description": "Version with vocals without guitar/other (vocals + drums + bass)",
        "stems": ("vocals", "drums", "bass"),
        "filename": "guitar_backing_with_vocals.wav",
    },
    "guitar_without_vocals": {
        "label": "Guitar Backing Track Without Vocals",
        "description": "Version without vocals without guitar/other (drums + bass)",
        "stems": ("drums", "bass"),
        "filename": "guitar_backing_without_vocals.wav",
    },
    "instrumental": {
        "label": "Instrumental / No Vocals",
        "description": "Karaoke / backing track without vocals (drums + bass + other)",
        "stems": ("drums", "bass", "other"),
        "filename": "instrumental_no_vocals.wav",
    },
    "bass_with_vocals": {
        "label": "Bass Backing Track With Vocals",
        "description": "Version with vocals without bass (vocals + drums + other)",
        "stems": ("vocals", "drums", "other"),
        "filename": "bass_backing_with_vocals.wav",
    },
    "drums_with_vocals": {
        "label": "Drum Backing Track With Vocals",
        "description": "Version with vocals without drums (vocals + bass + other)",
        "stems": ("vocals", "bass", "other"),
        "filename": "drums_backing_with_vocals.wav",
    },
}

_PROTECTED_STEM_FILENAMES = frozenset(
    {
        "vocals.wav",
        "drums.wav",
        "bass.wav",
        "other.wav",
        "guitar.wav",
        "other_no_guitar.wav",
        "reverb.wav",
        "vocals_dry.wav",
        "vocals_reverb.wav",
        "source.wav",
    }
)


def resolve_combine_preset(preset_key: str, available_files: list[str] | set[str]) -> tuple[list[str], str]:
    """Resolves a backing-track preset to its source WAV filenames and description.

    When Hybrid Guitar Split has produced ``other_no_guitar.wav``, guitar backing track
    presets automatically include it so organ/piano/keys stay intact.
    """
    spec = COMBINE_PRESETS[preset_key]
    available = set(available_files)
    if preset_key == "guitar_with_vocals":
        if "other_no_guitar.wav" in available:
            return (
                ["vocals.wav", "drums.wav", "bass.wav", "other_no_guitar.wav"],
                "vocals + drums + bass + other_no_guitar — keeps organ/piano/keys",
            )
        return (["vocals.wav", "drums.wav", "bass.wav"], "vocals + drums + bass — without other")
    if preset_key == "guitar_without_vocals":
        if "other_no_guitar.wav" in available:
            return (
                ["drums.wav", "bass.wav", "other_no_guitar.wav"],
                "drums + bass + other_no_guitar — keeps organ/piano/keys",
            )
        return (["drums.wav", "bass.wav"], "drums + bass — without vocals & other")
    return ([f"{s}.wav" for s in spec["stems"]], str(spec["description"]))

_WINDOWS_ILLEGAL_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WHITESPACE_RE = re.compile(r"\s+")
_DOWNLOAD_PCT_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")
_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
)
_YT_DLP_CAPS_LOCK = threading.Lock()
_JS_RUNTIMES_SUPPORTED: bool | None = None
_REMOTE_COMPONENTS_SUPPORTED: bool | None = None
_TRITON_AVAILABLE: bool | None = None
_MAX_LOG_LINES = 400


def triton_available() -> bool:
    """Returns True when Triton is importable (enabling TorchInductor GPU fusion)."""
    global _TRITON_AVAILABLE
    if _TRITON_AVAILABLE is None:
        _TRITON_AVAILABLE = importlib.util.find_spec("triton") is not None
    return _TRITON_AVAILABLE


class JobCancelledError(Exception):
    """Raised when a queued or running extraction job is cancelled by the user."""


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def format_duration(seconds: float | None) -> str:
    """Formats seconds as MM:SS or H:MM:SS."""
    if seconds is None:
        return "--:--"
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def sanitize_folder_name(name: str, fallback: str = "untitled") -> str:
    """Produces a Windows-safe directory name truncated to 100 characters."""
    cleaned = _WINDOWS_ILLEGAL_RE.sub(" ", name or "")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip().strip(".")
    if not cleaned:
        cleaned = fallback
    stem_check = cleaned.split(".", 1)[0].upper()
    if stem_check in _WINDOWS_RESERVED:
        cleaned = f"_{cleaned}"
    cleaned = cleaned[:100].rstrip(" .")
    return cleaned or fallback


def unique_output_folder(base_dir: Path, folder_name: str) -> Path:
    """Returns a non-existing folder path under base_dir, appending (2), (3), ... if needed."""
    candidate = base_dir / folder_name
    if not candidate.exists():
        return candidate
    index = 2
    while True:
        candidate = base_dir / f"{folder_name} ({index})"
        if not candidate.exists():
            return candidate
        index += 1


def combine_wav_stems(folder: Path, source_filenames: list[str], output_filename: str) -> Path:
    """Sums 2+ WAV stems inside ``folder`` into a Stereo 44100 Hz 32-bit float WAV."""
    seen: set[str] = set()
    unique_sources: list[str] = []
    for name in source_filenames:
        cleaned = (name or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            unique_sources.append(cleaned)
    if len(unique_sources) < 2:
        raise ValueError("Select at least 2 distinct stems to combine.")

    base_folder = folder.resolve()
    raw_stem = Path((output_filename or "").strip()).stem
    safe_name = f"{sanitize_folder_name(raw_stem, fallback='combined_mix')}.wav"
    if safe_name.lower() in _PROTECTED_STEM_FILENAMES:
        raise ValueError(f"Output filename '{safe_name}' is reserved to protect original stems.")

    waveforms: list[torch.Tensor] = []
    max_len = 0
    for filename in unique_sources:
        if Path(filename).name != filename or not filename.lower().endswith(".wav"):
            raise ValueError(f"Invalid stem filename: {filename}")
        src = (base_folder / filename).resolve()
        if src.parent != base_folder or not src.is_file():
            raise FileNotFoundError(f"Stem file not found: {filename}")
        wav, sr = load_audio(src)
        if sr != TARGET_SAMPLE_RATE:
            raise ValueError(f"Expected {TARGET_SAMPLE_RATE} Hz WAV for {filename}, got {sr} Hz.")
        if wav.ndim != 2 or wav.shape[0] not in (1, TARGET_CHANNELS):
            raise ValueError(f"Expected mono or stereo WAV for {filename}, got shape {list(wav.shape)}.")
        wav_f32 = wav.to("cpu", torch.float32).expand(TARGET_CHANNELS, -1).contiguous()
        max_len = max(max_len, wav_f32.shape[1])
        waveforms.append(wav_f32)

    combined = torch.zeros(TARGET_CHANNELS, max_len, dtype=torch.float32)
    for wav_f32 in waveforms:
        if wav_f32.shape[1] < max_len:
            wav_f32 = F.pad(wav_f32, (0, max_len - wav_f32.shape[1]))
        combined.add_(wav_f32)

    dest = (base_folder / safe_name).resolve()
    if dest.parent != base_folder:
        raise ValueError("Output path escaped the job output folder.")
    save_wav(dest, combined.contiguous(), TARGET_SAMPLE_RATE)
    return dest


def _find_yt_dlp_exe() -> str:
    scripts_dir = Path(sys.executable).resolve().parent
    candidate = scripts_dir / ("yt-dlp.exe" if os.name == "nt" else "yt-dlp")
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("yt-dlp")
    if found:
        return found
    raise FileNotFoundError("yt-dlp executable was not found in the virtual environment or PATH.")


def _find_ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise FileNotFoundError("ffmpeg executable was not found in PATH.")


def _probe_yt_dlp_caps(yt_dlp_exe: str) -> tuple[bool, bool]:
    global _JS_RUNTIMES_SUPPORTED, _REMOTE_COMPONENTS_SUPPORTED
    with _YT_DLP_CAPS_LOCK:
        if _JS_RUNTIMES_SUPPORTED is None or _REMOTE_COMPONENTS_SUPPORTED is None:
            try:
                proc = subprocess.run(
                    [yt_dlp_exe, "--help"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                    check=False,
                )
                stdout = proc.stdout or ""
                _JS_RUNTIMES_SUPPORTED = "--js-runtimes" in stdout
                _REMOTE_COMPONENTS_SUPPORTED = "--remote-components" in stdout
            except Exception:
                _JS_RUNTIMES_SUPPORTED = False
                _REMOTE_COMPONENTS_SUPPORTED = False
        return _JS_RUNTIMES_SUPPORTED, _REMOTE_COMPONENTS_SUPPORTED


def _yt_dlp_supports_js_runtimes(yt_dlp_exe: str) -> bool:
    return _probe_yt_dlp_caps(yt_dlp_exe)[0]


def _yt_dlp_supports_remote_components(yt_dlp_exe: str) -> bool:
    return _probe_yt_dlp_caps(yt_dlp_exe)[1]


def _terminate_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
    except OSError:
        pass


def validate_youtube_url(url: str) -> str:
    """Validates that a URL uses http:// or https:// and includes a hostname."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please enter a valid http:// or https:// video URL.")
    return cleaned


def convert_to_target_wav(
    input_path: Path,
    output_wav: Path,
    log_cb: Callable[[str], None],
    *,
    cancel_event: threading.Event | None = None,
    register_proc: Callable[[subprocess.Popen | None], None] | None = None,
) -> None:
    """Converts any audio file to Stereo (2 ch), 44100 Hz, 32-bit IEEE float WAV via ffmpeg."""
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Cancelled before ffmpeg conversion.")

    ffmpeg_exe = _find_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        str(TARGET_CHANNELS),
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-c:a",
        "pcm_f32le",
        str(output_wav),
    ]
    log_cb("Converting input audio to WAV (Stereo, 44100 Hz, 32-bit float)...")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if register_proc is not None:
        register_proc(proc)
    lines: list[str] = []
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                _terminate_process(proc)
                raise JobCancelledError("Cancelled during ffmpeg conversion.")
            text = line.rstrip()
            if text:
                lines.append(text)
        exit_code = proc.wait()
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Cancelled during ffmpeg conversion.")
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if register_proc is not None:
            register_proc(None)

    if exit_code != 0:
        tail = lines[-8:]
        raise RuntimeError(f"ffmpeg conversion failed (exit {exit_code}): {' | '.join(tail)}")
    if not output_wav.is_file() or output_wav.stat().st_size == 0:
        raise RuntimeError("ffmpeg completed but produced an empty or missing WAV file.")


def download_youtube_audio(
    url: str,
    temp_dir: Path,
    cookies_browser: str,
    log_cb: Callable[[str], None],
    *,
    remote_components: bool = True,
    cancel_event: threading.Event | None = None,
    register_proc: Callable[[subprocess.Popen | None], None] | None = None,
    on_download_pct: Callable[[float], None] | None = None,
) -> tuple[Path, str]:
    """Downloads the best audio stream from a YouTube URL into temp_dir."""
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Cancelled before download.")

    validated_url = validate_youtube_url(url)
    yt_dlp_exe = _find_yt_dlp_exe()
    title_file = temp_dir / "title.txt"
    output_template = str(temp_dir / "raw.%(ext)s")

    cmd = [
        yt_dlp_exe,
        "--no-playlist",
        "--newline",
        "--no-part",
        "-f",
        "bestaudio/best",
        "--print-to-file",
        "title",
        str(title_file),
        "-o",
        output_template,
    ]
    supports_js, supports_remote = _probe_yt_dlp_caps(yt_dlp_exe)
    if supports_js and shutil.which("node"):
        cmd.extend(["--js-runtimes", "node"])
    if remote_components and supports_remote:
        cmd.extend(["--remote-components", "ejs:github"])
    browser = (cookies_browser or "").strip().lower()
    if browser:
        cmd.extend(["--cookies-from-browser", browser])
    cmd.append(validated_url)

    log_cb(f"Downloading audio via yt-dlp: {validated_url}")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if register_proc is not None:
        register_proc(proc)
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                _terminate_process(proc)
                raise JobCancelledError("Cancelled during YouTube download.")
            text = line.rstrip()
            if text:
                log_cb(text)
                if on_download_pct is not None:
                    match = _DOWNLOAD_PCT_RE.search(text)
                    if match:
                        try:
                            on_download_pct(float(match.group(1)))
                        except ValueError:
                            pass
        exit_code = proc.wait()
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Cancelled during YouTube download.")
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
        if register_proc is not None:
            register_proc(None)

    if exit_code != 0:
        raise RuntimeError(f"yt-dlp failed with exit code {exit_code}. See log for details.")

    candidates = [
        p
        for p in sorted(temp_dir.glob("raw.*"))
        if p.is_file() and p.suffix.lower() not in (".part", ".ytdl", ".txt")
    ]
    if not candidates:
        raise RuntimeError("yt-dlp exited successfully, but no downloaded audio file was found.")
    audio_path = candidates[0]

    title = audio_path.stem
    if title_file.is_file():
        lines = [
            line.strip()
            for line in title_file.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        ]
        if lines:
            title = lines[0]
    log_cb(f"Downloaded title: {title} ({audio_path.name})")
    return audio_path, title


def _release_gpu_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _apply_low_vram_slicing(separator: StemSeparator, frame_chunk: int = 64) -> None:
    """Slices frame/token-independent SpectralAttention and Transformer FFN calls to cut peak VRAM.

    Mathematically identical to running the full tensor at once, without touching upstream files.
    """
    if frame_chunk <= 0:
        return

    for sep in separator.separators.values():
        for module in sep.modules():
            if isinstance(module, SpectralAttention) and not getattr(module, "_low_vram_wrapped", False):
                orig_sa_forward = module.forward

                def _sliced_sa_forward(x: torch.Tensor, _orig=orig_sa_forward, _chunk=frame_chunk) -> torch.Tensor:
                    if x.ndim == 4 and x.shape[1] > _chunk:
                        return torch.cat(
                            [_orig(x[:, start : start + _chunk]) for start in range(0, x.shape[1], _chunk)],
                            dim=1,
                        )
                    return _orig(x)

                module.forward = _sliced_sa_forward  # type: ignore[method-assign]
                module._low_vram_wrapped = True  # type: ignore[attr-defined]

            if isinstance(module, TransformerBlock) and not getattr(module.feed_forward, "_low_vram_wrapped", False):
                ff = module.feed_forward
                orig_ff_forward = ff.forward

                def _sliced_ff_forward(x: torch.Tensor, _orig=orig_ff_forward, _chunk=frame_chunk) -> torch.Tensor:
                    if x.ndim >= 2 and x.shape[0] > _chunk:
                        return torch.cat(
                            [_orig(x[start : start + _chunk]) for start in range(0, x.shape[0], _chunk)],
                            dim=0,
                        )
                    return _orig(x)

                ff.forward = _sliced_ff_forward  # type: ignore[method-assign]
                ff._low_vram_wrapped = True  # type: ignore[attr-defined]


@contextlib.contextmanager
def _fast_rope_context(dtype: torch.dtype | None = None):
    """Temporarily replaces fp32/complex RoPE and hann_window creation with cached real-valued ops."""
    orig_rotary = _sep_mod._rotary
    orig_apply_rotary = _sep_mod.apply_rotary
    orig_hann_window = torch.hann_window
    rot_cache: dict[tuple[int, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}
    win_cache: dict[tuple, torch.Tensor] = {}

    def _cached_rotary(length: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        target_dtype = dtype if dtype is not None else (torch.bfloat16 if device.type == "cuda" else torch.float32)
        key = (length, device, target_dtype)
        pair = rot_cache.get(key)
        if pair is None:
            freqs = 10000 ** (-torch.arange(0, HEAD_DIM, 2, device=device) / HEAD_DIM)
            angles = torch.outer(torch.arange(length, device=device), freqs)
            pair = (angles.cos().to(target_dtype), angles.sin().to(target_dtype))
            rot_cache[key] = pair
        return pair

    def _cached_apply_rotary(x: torch.Tensor, rotary: object) -> torch.Tensor:
        if isinstance(rotary, tuple) and len(rotary) == 2:
            cos, sin = rotary
            if cos.dtype != x.dtype:
                cos = cos.to(x.dtype)
                sin = sin.to(x.dtype)
            x0, x1 = x[..., 0::2], x[..., 1::2]
            return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2)
        return orig_apply_rotary(x, rotary)  # type: ignore[arg-type]

    def _cached_hann_window(window_length: int, *args, **kwargs) -> torch.Tensor:
        key = (window_length, kwargs.get("device"), kwargs.get("dtype"), args)
        win = win_cache.get(key)
        if win is None:
            win = orig_hann_window(window_length, *args, **kwargs)
            win_cache[key] = win
        return win

    _sep_mod._rotary = _cached_rotary  # type: ignore[assignment]
    _sep_mod.apply_rotary = _cached_apply_rotary  # type: ignore[assignment]
    torch.hann_window = _cached_hann_window  # type: ignore[assignment]
    try:
        yield
    finally:
        _sep_mod._rotary = orig_rotary
        _sep_mod.apply_rotary = orig_apply_rotary
        torch.hann_window = orig_hann_window
        rot_cache.clear()
        win_cache.clear()


def _apply_compiled_separators(
    separator: StemSeparator,
    *,
    frame_chunk: int = 128,
    log_cb: Callable[[str], None] | None = None,
) -> None:
    """Applies frame slicing and compiles each Separator._transform for full 8-second chunks.

    Short tail chunks fall back to eager execution to avoid triggering recompilation.
    """
    _apply_low_vram_slicing(separator, frame_chunk=frame_chunk)
    full_spec_frames = CHUNK_LENGTH // HOP_LENGTH + 1
    full_feat_frames = math.ceil(CHUNK_LENGTH / HOP_LENGTH)

    for sep in separator.separators.values():
        if getattr(sep, "_fast_compiled_wrapped", False):
            continue
        orig_transform = sep._transform
        compiled_transform = torch.compile(orig_transform, dynamic=False)

        def _dispatch_transform(
            spectrum: torch.Tensor,
            residuals: list[torch.Tensor],
            embedding: torch.Tensor | None,
            _orig=orig_transform,
            _compiled=compiled_transform,
            _sf=full_spec_frames,
            _ff=full_feat_frames,
        ) -> torch.Tensor:
            if (
                spectrum.ndim == 4
                and spectrum.shape[2] == _sf
                and len(residuals) > 0
                and residuals[0].shape[1] == _ff
            ):
                return _compiled(spectrum, residuals, embedding)
            return _orig(spectrum, residuals, embedding)

        sep._transform = _dispatch_transform  # type: ignore[method-assign]
        sep._fast_compiled_wrapped = True  # type: ignore[attr-defined]

    if log_cb is not None:
        log_cb(
            f"Enabled Fast Mode: torch.compile + frame slicing ({frame_chunk}) + cached RoPE "
            f"(cache: {os.environ.get('TORCHINDUCTOR_CACHE_DIR', '')})"
        )


def _resample_audio(waveform: torch.Tensor, source_rate: int, target_rate: int, device: torch.device) -> torch.Tensor:
    if source_rate == target_rate:
        return waveform
    return torchaudio.functional.resample(
        waveform.to(device),
        source_rate,
        target_rate,
        lowpass_filter_width=64,
        rolloff=0.95,
        resampling_method="sinc_interp_kaiser",
        beta=14.77,
    ).cpu()


def _chunk_window(length: int, first: bool, last: bool, overlap: int) -> torch.Tensor:
    fade = CHUNK_LENGTH // 10 if overlap > 1 else 0
    window = torch.ones(length, dtype=torch.float32)
    if not first:
        window[:fade] = torch.linspace(0, 1, fade)[:length]
    if not last:
        window[length - fade :] = torch.linspace(1, 0, fade)
    return window


@torch.inference_mode()
def _separate_with_progress(
    separator: object,
    waveform: torch.Tensor,
    sample_rate: int,
    *,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int, float, float | None], None] | None = None,
    low_vram: bool = False,
    compile_model: bool = False,
    model_name: str = "",
    log_cb: Callable[[str], None] | None = None,
    device_str: str = "auto",
    super_batch: int = 4,
) -> dict[str, torch.Tensor]:
    """Separates audio with cooperative cancellation, progress/ETA, Fast Mode, and Low-VRAM mode."""
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Cancelled before separation.")

    start_time = time.monotonic()
    if not isinstance(separator, StemSeparator):
        result = separator.separate(waveform, sample_rate)  # type: ignore[attr-defined]
        elapsed = time.monotonic() - start_time
        if on_progress is not None:
            on_progress(1, 1, elapsed, 0.0)
        return result

    if waveform.ndim != 2 or waveform.shape[0] not in (1, CHANNELS) or waveform.shape[1] == 0:
        raise ValueError(f"expected a mono or stereo waveform [channels, samples], got {list(waveform.shape)}")

    if device_str in ("", "auto"):
        target_device = separator.device
    else:
        target_device = torch.device(device_str)

    waveform_cpu = waveform.to("cpu", torch.float32).expand(CHANNELS, -1)
    mixture = _resample_audio(waveform_cpu, sample_rate, SAMPLE_RATE, target_device)

    samples = mixture.shape[-1]
    hop = CHUNK_LENGTH // separator.overlap
    margin = CHUNK_LENGTH - hop
    padding = margin if separator.extend_edges and samples > 2 * margin else 0
    if separator.extend_edges:
        starts = [*range(0, padding + samples, hop)]
    else:
        last = max(0, samples - CHUNK_LENGTH)
        starts = [*range(0, last, hop), last]
    mixture = F.pad(mixture, (padding, padding), mode="reflect")

    names = [stem for stems in separator.separators for stem in stems]
    total = torch.zeros(len(names), *mixture.shape, dtype=torch.float32)
    weight = torch.zeros(mixture.shape[-1], dtype=torch.float32)
    total_chunks = len(starts)
    recent_per_chunk: deque[float] = deque(maxlen=8)

    if on_progress is not None:
        on_progress(0, total_chunks, 0.0, None)

    if low_vram and target_device.type == "cuda":
        _apply_low_vram_slicing(separator, frame_chunk=64)
        separator.encoder.to("cpu")
        for sep in separator.separators.values():
            sep.to("cpu")
        _release_gpu_memory()

        done = 0
        sep_items = list(separator.separators.items())
        batch_size = max(1, super_batch)
        for batch_idx in range(0, total_chunks, batch_size):
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Cancelled during separation.")
            batch_starts = starts[batch_idx : batch_idx + batch_size]
            batch_t0 = time.monotonic()

            chunks_info: list[tuple[int, int, int, torch.Tensor, torch.Tensor]] = []
            for start in batch_starts:
                end = min(start + CHUNK_LENGTH, mixture.shape[-1])
                chunk = mixture[:, start:end]
                win = _chunk_window(end - start, first=start == 0, last=end == mixture.shape[-1], overlap=separator.overlap)
                chunks_info.append((start, end, end - start, chunk, win))

            # 1) Encode this super-batch on GPU, then offload encoder to CPU.
            separator.encoder.to(target_device)
            features_cpu: list[torch.Tensor] = []
            for _, _, _, chunk, _ in chunks_info:
                if cancel_event is not None and cancel_event.is_set():
                    separator.encoder.to("cpu")
                    _release_gpu_memory()
                    raise JobCancelledError("Cancelled during separation.")
                feat = separator.encoder(chunk.unsqueeze(0).to(target_device)).cpu()
                features_cpu.append(feat)
            separator.encoder.to("cpu")
            _release_gpu_memory()

            # 2) Run one separator network at a time on GPU, then offload to CPU.
            offset = 0
            for stem_names, sep in sep_items:
                count = len(stem_names)
                sep.to(target_device)
                for (start, end, chunk_len, chunk, win), feat in zip(chunks_info, features_cpu):
                    if cancel_event is not None and cancel_event.is_set():
                        sep.to("cpu")
                        _release_gpu_memory()
                        raise JobCancelledError("Cancelled during separation.")
                    mode = "reflect" if separator.extend_edges and chunk_len > CHUNK_LENGTH // 2 else "constant"
                    padded = F.pad(chunk.unsqueeze(0), (0, CHUNK_LENGTH - chunk_len), mode=mode).to(target_device)
                    est = sep(padded, feat.to(target_device), separator.passes)[0, ..., :chunk_len].cpu()
                    total[offset : offset + count, :, start:end] += est * win
                sep.to("cpu")
                _release_gpu_memory()
                offset += count

            for start, end, _, _, win in chunks_info:
                weight[start:end] += win

            batch_dt = time.monotonic() - batch_t0
            per_chunk_dt = batch_dt / len(batch_starts)
            for _ in batch_starts:
                recent_per_chunk.append(per_chunk_dt)
            done += len(batch_starts)
            elapsed = time.monotonic() - start_time
            remaining = total_chunks - done
            eta = (sum(recent_per_chunk) / len(recent_per_chunk)) * remaining if remaining > 0 else 0.0
            if on_progress is not None:
                on_progress(done, total_chunks, elapsed, eta)
    else:
        use_compile = (
            compile_model
            and not low_vram
            and target_device.type == "cuda"
            and triton_available()
            and model_name != "v1-Small"
        )
        if use_compile:
            _apply_compiled_separators(separator, frame_chunk=128, log_cb=log_cb)
            if log_cb is not None:
                log_cb("Compiling Triton kernels on first chunk (cached on disk for future runs)...")
        elif not low_vram and target_device.type == "cuda":
            _apply_low_vram_slicing(separator, frame_chunk=128)
            if compile_model and log_cb is not None:
                if model_name == "v1-Small":
                    log_cb("Fast Mode: skipping torch.compile for v1-Small (eager is already faster than compile warmup); using frame slicing.")
                elif not triton_available():
                    log_cb("Fast Mode: Triton not installed; falling back to eager frame slicing (chunk=128).")

        sep_dtype = next(separator.encoder.parameters()).dtype if use_compile else None
        ctx = _fast_rope_context(sep_dtype) if use_compile else contextlib.nullcontext()
        with ctx:
            for idx, start in enumerate(starts, start=1):
                if cancel_event is not None and cancel_event.is_set():
                    raise JobCancelledError("Cancelled during separation.")
                chunk_t0 = time.monotonic()
                end = min(start + CHUNK_LENGTH, mixture.shape[-1])
                window = separator._window(end - start, first=start == 0, last=end == mixture.shape[-1])
                estimates = window * separator._separate_chunk(mixture[:, start:end].to(target_device))
                total[..., start:end] += estimates.cpu()
                weight[start:end] += window.cpu()
                chunk_dt = time.monotonic() - chunk_t0
                # Exclude chunk 1 compile warmup spike from ETA so estimates reflect steady-state speed.
                if not (use_compile and idx == 1 and total_chunks > 1):
                    recent_per_chunk.append(chunk_dt)
                elapsed = time.monotonic() - start_time
                remaining = total_chunks - idx
                if remaining == 0:
                    eta: float | None = 0.0
                elif recent_per_chunk:
                    eta = (sum(recent_per_chunk) / len(recent_per_chunk)) * remaining
                else:
                    eta = None
                if on_progress is not None:
                    on_progress(idx, total_chunks, elapsed, eta)

    estimates_map = dict(zip(names, (total / weight)[..., padding : padding + samples]))
    stems_result: dict[str, torch.Tensor] = {}
    for stem, estimate in estimates_map.items():
        resampled = _resample_audio(estimate, SAMPLE_RATE, sample_rate, target_device)
        stems_result[stem] = F.pad(resampled, (0, waveform_cpu.shape[1] - resampled.shape[1]))
    if separator.residual in separator.stems:
        stems_result[separator.residual] = waveform_cpu - sum(stems_result.values())
    return {stem: stems_result[stem] for stem in separator.stems}


def estimate_stem_fission_chunks(num_samples: int, *, overlap: int, extend_edges: bool) -> int:
    """Returns the exact number of 8-second chunks StemSeparator will process."""
    if num_samples <= 0:
        return 0
    hop = CHUNK_LENGTH // max(1, overlap)
    margin = CHUNK_LENGTH - hop
    padding = margin if extend_edges and num_samples > 2 * margin else 0
    if extend_edges:
        return len(range(0, padding + num_samples, hop))
    last = max(0, num_samples - CHUNK_LENGTH)
    return len(range(0, last, hop)) + 1


@dataclass(frozen=True)
class StagePlan:
    key: str
    label: str
    load_label: str
    est_chunks: int
    est_sec_per_chunk: float
    est_seconds: float
    weight: float = 0.0


def estimate_stem_fission_stage_timing(
    model_name: str,
    stems: list[str] | tuple[str, ...],
    quality: str,
    num_samples: int,
    *,
    is_cuda: bool,
    compile_model: bool,
    low_vram: bool,
) -> tuple[int, float, float]:
    """Estimates (chunks, sec_per_chunk, total_seconds) calibrated on RTX 3070 Ti 8 GB."""
    spec = MODELS[model_name]
    q_name = quality.strip() if (quality and quality.strip() in QUALITY) else spec.default_quality
    passes, overlap = QUALITY[q_name]
    chunks = estimate_stem_fission_chunks(num_samples, overlap=overlap, extend_edges=spec.extend_edges)
    active_seps = max(
        1,
        sum(
            1
            for names in spec.separator_weights
            if (spec.residual in stems or not set(names).isdisjoint(stems))
        ),
    )
    eff_passes = passes if spec.separator.refinement_passes > 0 else 1

    if model_name == "v1-Small":
        sec_per_chunk = 0.35
    else:
        sec_per_chunk = 0.45 + active_seps * eff_passes * 0.92

    if not is_cuda:
        sec_per_chunk *= 12.0
    elif low_vram:
        sec_per_chunk *= 1.75
    elif not (compile_model and triton_available() and model_name != "v1-Small"):
        sec_per_chunk *= 1.50

    overhead = (
        15.0
        if (is_cuda and compile_model and not low_vram and triton_available() and model_name != "v1-Small")
        else 4.0
    )
    est_seconds = max(1.0, chunks * sec_per_chunk + overhead)
    return chunks, sec_per_chunk, est_seconds


def build_stage_plan(job: "Job", num_samples: int, *, is_cuda: bool) -> list[StagePlan]:
    """Builds the ordered, time-weighted list of inference stages for a job."""
    raw: list[StagePlan] = []

    if job.low_vram:
        primary_label = f"Separating ({job.model} / Low-VRAM)"
    elif job.compile_model and job.model != "v1-Small":
        primary_label = f"Separating ({job.model} / Fast)"
    else:
        primary_label = f"Separating ({job.model})"

    p_chunks, p_spc, p_sec = estimate_stem_fission_stage_timing(
        job.model,
        job.stems,
        job.quality,
        num_samples,
        is_cuda=is_cuda,
        compile_model=job.compile_model,
        low_vram=job.low_vram,
    )
    raw.append(
        StagePlan(
            key="primary",
            label=primary_label,
            load_label=f"Loading {job.model} model",
            est_chunks=p_chunks,
            est_sec_per_chunk=p_spc,
            est_seconds=p_sec,
        )
    )

    if job.split_guitar and job.model in ("v1-Large", "v1-Small") and "other" in job.stems:
        g_chunks = estimate_bs_roformer_chunks(num_samples)
        g_spc = 0.50 if is_cuda else 6.0
        g_overhead = 10.0 if is_cuda else 4.0
        g_sec = max(1.0, g_chunks * g_spc + g_overhead)
        raw.append(
            StagePlan(
                key="split_guitar",
                label="Splitting guitar (BS-RoFormer-SW)",
                load_label="Loading BS-RoFormer-SW model",
                est_chunks=g_chunks,
                est_sec_per_chunk=g_spc,
                est_seconds=g_sec,
            )
        )

    if job.dereverb_vocals and job.model in ("v1-Large", "v1-Small") and "vocals" in job.stems:
        if job.low_vram:
            d_label = "Dereverbing vocals (Low-VRAM)"
        elif job.compile_model:
            d_label = "Dereverbing vocals (Fast)"
        else:
            d_label = "Dereverbing vocals"
        d_chunks, d_spc, d_sec = estimate_stem_fission_stage_timing(
            "dereverb-v1-Large",
            ("vocals", "reverb"),
            "",
            num_samples,
            is_cuda=is_cuda,
            compile_model=job.compile_model,
            low_vram=job.low_vram,
        )
        raw.append(
            StagePlan(
                key="dereverb",
                label=d_label,
                load_label="Loading dereverb-v1-Large model",
                est_chunks=d_chunks,
                est_sec_per_chunk=d_spc,
                est_seconds=d_sec,
            )
        )

    total_est = sum(s.est_seconds for s in raw) or 1.0
    return [
        StagePlan(
            key=s.key,
            label=s.label,
            load_label=s.load_label,
            est_chunks=s.est_chunks,
            est_sec_per_chunk=s.est_sec_per_chunk,
            est_seconds=s.est_seconds,
            weight=s.est_seconds / total_est,
        )
        for s in raw
    ]


class MultiStageProgress:
    """Maps per-model chunk callbacks onto monotonic time-weighted overall progress and ETA."""

    def __init__(self, stages: list[StagePlan], *, start_time: float | None = None) -> None:
        if not stages:
            raise ValueError("MultiStageProgress requires at least one stage.")
        self.stages = list(stages)
        self.start_time = time.monotonic() if start_time is None else start_time
        self._prefix_pct: list[float] = []
        running = 0.0
        for st in self.stages:
            self._prefix_pct.append(running)
            running += st.weight * 100.0
        self._max_overall_pct = 0.0

    def remaining_future_eta(self, stage_idx: int) -> float:
        return sum(s.est_seconds for s in self.stages[stage_idx + 1 :])

    def elapsed(self, now: float | None = None) -> float:
        cur = time.monotonic() if now is None else now
        return max(0.0, cur - self.start_time)

    def loading_update(self, stage_idx: int, *, now: float | None = None) -> dict:
        st = self.stages[stage_idx]
        total_stages = len(self.stages)
        overall_pct = min(99.9, max(self._max_overall_pct, self._prefix_pct[stage_idx]))
        self._max_overall_pct = overall_pct
        el = self.elapsed(now)
        eta: float | None = None if stage_idx == 0 else (st.est_seconds + self.remaining_future_eta(stage_idx))
        stage_text = f"Step {stage_idx + 1}/{total_stages}: {st.load_label}" if total_stages > 1 else st.load_label
        return {
            "stage": stage_text,
            "stage_index": stage_idx + 1,
            "stage_total": total_stages,
            "stage_label": st.load_label,
            "chunks_done": 0,
            "chunks_total": st.est_chunks,
            "progress_pct": round(overall_pct, 1),
            "elapsed_seconds": round(el, 1),
            "eta_seconds": None if eta is None else round(eta, 1),
        }

    def chunk_update(
        self,
        stage_idx: int,
        done: int,
        total: int,
        stage_eta: float | None,
        *,
        now: float | None = None,
    ) -> dict:
        st = self.stages[stage_idx]
        total_stages = len(self.stages)
        is_last_stage = stage_idx == total_stages - 1
        frac = min(1.0, max(0.0, done / total)) if total > 0 else 0.0
        raw_overall = self._prefix_pct[stage_idx] + st.weight * 100.0 * frac
        if is_last_stage and total > 0 and done >= total:
            raw_overall = 100.0
        else:
            raw_overall = min(99.9, raw_overall)
        overall_pct = max(self._max_overall_pct, raw_overall)
        self._max_overall_pct = overall_pct

        el = self.elapsed(now)
        future_eta = self.remaining_future_eta(stage_idx)
        remaining_chunks = max(0, total - done)
        if remaining_chunks == 0:
            combined_eta: float | None = future_eta
        elif stage_eta is not None:
            combined_eta = max(0.0, stage_eta) + future_eta
        elif done > 0:
            combined_eta = remaining_chunks * st.est_sec_per_chunk + future_eta
        elif stage_idx > 0:
            combined_eta = st.est_seconds + future_eta
        else:
            combined_eta = None

        if total_stages > 1:
            if done == 0:
                stage_text = f"Step {stage_idx + 1}/{total_stages}: {st.label} — Chunk 0/{total}"
            else:
                stage_text = (
                    f"Step {stage_idx + 1}/{total_stages}: {st.label} — Chunk {done}/{total} "
                    f"(Overall {overall_pct:.0f}%) | Elapsed {format_duration(el)} | ETA {format_duration(combined_eta)}"
                )
        else:
            if done == 0:
                stage_text = f"{st.label} — Chunk 0/{total}"
            else:
                stage_text = (
                    f"{st.label} — Chunk {done}/{total} ({overall_pct:.0f}%) "
                    f"| Elapsed {format_duration(el)} | ETA {format_duration(combined_eta)}"
                )

        return {
            "stage": stage_text,
            "stage_index": stage_idx + 1,
            "stage_total": total_stages,
            "stage_label": st.label,
            "chunks_done": done,
            "chunks_total": total,
            "progress_pct": round(overall_pct, 1),
            "elapsed_seconds": round(el, 1),
            "eta_seconds": None if combined_eta is None else round(combined_eta, 1),
        }


@dataclass
class Job:
    id: str
    created_at: str
    source_type: str  # "youtube" or "upload"
    source_label: str
    model: str
    stems: list[str]
    quality: str  # "", "medium", "high", "highest"
    device: str  # "auto", "cuda", "cpu"
    dtype: str  # "auto", "bfloat16", "float32"
    dereverb_vocals: bool
    save_source_wav: bool
    output_dir: str
    combine_presets: list[str] = field(default_factory=list)
    split_guitar: bool = False
    youtube_url: str = ""
    upload_path: str = ""
    weights_dir: str = ""
    cookies_browser: str = ""
    compile_model: bool = False
    low_vram: bool = False
    remote_components: bool = True
    title: str = ""
    status: str = "queued"  # "queued", "running", "done", "error", "cancelled"
    stage: str = "Queued"
    stage_index: int = 0
    stage_total: int = 0
    stage_label: str = ""
    chunks_done: int = 0
    chunks_total: int = 0
    progress_pct: float = 0.0
    elapsed_seconds: float = 0.0
    eta_seconds: float | None = None
    started_at: str = ""
    finished_at: str = ""
    final_folder: str = ""
    output_files: list[str] = field(default_factory=list)
    error: str = ""
    log_lines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Job":
        known = {key: data[key] for key in cls.__dataclass_fields__ if key in data}
        return cls(**known)


class JobManager:
    """Thread-safe single-worker queue executing extraction jobs one at a time."""

    def __init__(
        self,
        *,
        jobs_path: Path | None = None,
        tmp_dir: Path | None = None,
        config_loader: Callable[[], AppConfig] | None = None,
        start_worker: bool = True,
    ) -> None:
        self.jobs_path = jobs_path or JOBS_PATH
        self.tmp_dir = tmp_dir or TMP_DIR
        self._config_loader = config_loader
        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple | None] = queue.Queue()
        self._jobs: dict[str, Job] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_procs: dict[str, subprocess.Popen] = {}
        self._load_jobs()
        self._worker: threading.Thread | None = None
        if start_worker:
            self.start_worker()

    def start_worker(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(target=self._worker_loop, name="stem-fission-worker", daemon=True)
            self._worker.start()

    def _load_jobs(self) -> None:
        if not self.jobs_path.is_file():
            return
        try:
            raw = json.loads(self.jobs_path.read_text(encoding="utf-8"))
        except Exception:
            return
        changed = False
        for item in raw if isinstance(raw, list) else []:
            try:
                job = Job.from_dict(item)
            except Exception:
                continue
            if job.status in ("queued", "running"):
                job.status = "error"
                job.stage = "Interrupted"
                job.error = "Interrupted by server restart."
                job.finished_at = _now_iso()
                changed = True
            self._jobs[job.id] = job
        if changed:
            self._save_jobs_locked()

    def _save_jobs_locked(self) -> None:
        self.jobs_path.parent.mkdir(parents=True, exist_ok=True)
        ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        payload = [j.to_dict() for j in ordered]
        fd, tmp_name = tempfile.mkstemp(dir=self.jobs_path.parent, prefix=".jobs-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
            os.replace(tmp_name, self.jobs_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def create_job(
        self,
        *,
        source_type: str,
        source_label: str,
        model: str,
        stems: list[str],
        quality: str,
        device: str,
        dtype: str,
        dereverb_vocals: bool,
        save_source_wav: bool,
        output_dir: str,
        combine_presets: list[str] | None = None,
        split_guitar: bool = False,
        youtube_url: str = "",
        upload_path: str = "",
        weights_dir: str = "",
        cookies_browser: str = "",
        compile_model: bool = False,
        low_vram: bool = False,
        remote_components: bool = True,
        job_id: str | None = None,
    ) -> Job:
        job = Job(
            id=job_id or uuid.uuid4().hex[:12],
            created_at=_now_iso(),
            source_type=source_type,
            source_label=source_label,
            title=Path(source_label).stem if source_type == "upload" else source_label,
            model=model,
            stems=list(stems),
            quality=quality,
            device=device,
            dtype=dtype,
            dereverb_vocals=dereverb_vocals,
            save_source_wav=save_source_wav,
            output_dir=output_dir,
            combine_presets=list(combine_presets or []),
            split_guitar=split_guitar,
            youtube_url=youtube_url,
            upload_path=upload_path,
            weights_dir=weights_dir,
            cookies_browser=cookies_browser,
            compile_model=compile_model,
            low_vram=low_vram,
            remote_components=remote_components,
        )
        with self._lock:
            self._jobs[job.id] = job
            self._cancel_events[job.id] = threading.Event()
            self._save_jobs_locked()
        self._queue.put(("run", job.id))
        return job

    def list_jobs(self) -> list[Job]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get_job(self, job_id: str) -> Job | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return Job.from_dict(job.to_dict()) if job is not None else None

    def cancel_job(self, job_id: str) -> tuple[bool, str]:
        """Requests cancellation of a queued or running job."""
        proc_to_kill: subprocess.Popen | None = None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False, "Job not found."
            if job.status not in ("queued", "running"):
                return False, f"Job is already {job.status}."
            event = self._cancel_events.setdefault(job_id, threading.Event())
            event.set()
            stamp = datetime.now().strftime("%H:%M:%S")
            if job.status == "queued":
                if job.final_folder and job.output_files:
                    job.status = "done"
                    job.stage = "Done"
                    job.eta_seconds = 0.0
                    job.log_lines.append(f"[{stamp}] Queued post-extraction guitar split cancelled.")
                else:
                    job.status = "cancelled"
                    job.stage = "Cancelled"
                    job.eta_seconds = None
                    job.finished_at = _now_iso()
                    job.log_lines.append(f"[{stamp}] Job cancelled while queued.")
            else:
                job.stage = "Cancelling..."
                job.log_lines.append(f"[{stamp}] Cancellation requested...")
                proc_to_kill = self._active_procs.get(job_id)
            if len(job.log_lines) > _MAX_LOG_LINES:
                job.log_lines = job.log_lines[-_MAX_LOG_LINES:]
            self._save_jobs_locked()
        if proc_to_kill is not None:
            _terminate_process(proc_to_kill)
        return True, ""

    def delete_job(self, job_id: str) -> tuple[bool, str]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False, "Job not found."
            if job.status in ("queued", "running"):
                return False, "Cannot remove a job that is queued or running."
            del self._jobs[job_id]
            self._cancel_events.pop(job_id, None)
            self._active_procs.pop(job_id, None)
            self._save_jobs_locked()
            return True, ""

    def combine_job_stems(self, job_id: str, source_filenames: list[str], output_filename: str) -> tuple[bool, str, str]:
        """Combines selected stem WAVs of a completed job into a new Stereo 44100 Hz 32-bit float WAV."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False, "", "Job not found."
            if job.status != "done" or not job.final_folder:
                return False, "", "Stems can only be combined after the job finishes."
            folder = Path(job.final_folder)
            allowed = set(job.output_files)

        if not folder.is_dir():
            return False, "", f"Output folder not found on disk: {folder}"

        for name in source_filenames:
            if name not in allowed:
                return False, "", f"File '{name}' is not part of this job's outputs."

        try:
            dest = combine_wav_stems(folder, source_filenames, output_filename)
        except Exception as exc:
            return False, "", str(exc) or exc.__class__.__name__

        stamp = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False, "", "Job no longer exists."
            if dest.name not in job.output_files:
                job.output_files.append(dest.name)
            job.log_lines.append(
                f"[{stamp}] Combined {dest.name} ({', '.join(source_filenames)}) (Stereo, {TARGET_SAMPLE_RATE} Hz, 32-bit float)"
            )
            if len(job.log_lines) > _MAX_LOG_LINES:
                job.log_lines = job.log_lines[-_MAX_LOG_LINES:]
            self._save_jobs_locked()
        return True, dest.name, ""

    def _register_proc(self, job_id: str, proc: subprocess.Popen | None) -> None:
        with self._lock:
            if proc is None:
                self._active_procs.pop(job_id, None)
            else:
                self._active_procs[job_id] = proc

    def _get_cancel_event(self, job_id: str) -> threading.Event:
        with self._lock:
            return self._cancel_events.setdefault(job_id, threading.Event())

    def _update_job(self, job_id: str, **updates) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            for key, value in updates.items():
                setattr(job, key, value)
            self._save_jobs_locked()

    def _append_log(self, job_id: str, message: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.log_lines.append(line)
            if len(job.log_lines) > _MAX_LOG_LINES:
                job.log_lines = job.log_lines[-_MAX_LOG_LINES:]
            self._save_jobs_locked()

    def enqueue_guitar_split(self, job_id: str, *, auto_guitar_mixes: bool = True) -> tuple[bool, str]:
        """Queues a post-extraction BS-RoFormer-SW guitar split on an existing job's other.wav."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False, "Job not found."
            if job.status != "done" or not job.final_folder:
                return False, "Hybrid Guitar Split can only run on a completed job."
            if "other.wav" not in job.output_files:
                return False, "This job does not have an other.wav stem to split."
            other_path = Path(job.final_folder) / "other.wav"
            if not other_path.is_file():
                return False, f"other.wav not found on disk: {other_path}"
            stamp = datetime.now().strftime("%H:%M:%S")
            job.status = "queued"
            job.stage = "Queued: Hybrid Guitar Split (BS-RoFormer-SW)"
            job.stage_index = 0
            job.stage_total = 0
            job.stage_label = ""
            job.chunks_done = 0
            job.chunks_total = 0
            job.progress_pct = 0.0
            job.elapsed_seconds = 0.0
            job.eta_seconds = None
            job.error = ""
            job.log_lines.append(f"[{stamp}] Queued Hybrid Guitar Split (BS-RoFormer-SW on other.wav).")
            if len(job.log_lines) > _MAX_LOG_LINES:
                job.log_lines = job.log_lines[-_MAX_LOG_LINES:]
            self._cancel_events[job_id] = threading.Event()
            self._save_jobs_locked()
        self._queue.put(("split_guitar", job_id, auto_guitar_mixes))
        return True, ""

    def _worker_loop(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                if isinstance(item, tuple):
                    kind = item[0]
                    if kind == "run":
                        self.run_job_sync(item[1])
                    elif kind == "split_guitar":
                        self.run_guitar_split_sync(item[1], auto_guitar_mixes=bool(item[2]))
                else:
                    self.run_job_sync(item)
            finally:
                self._queue.task_done()

    def run_guitar_split_sync(self, job_id: str, *, auto_guitar_mixes: bool = True) -> None:
        """Runs BS-RoFormer-SW on an already-completed job's other.wav without losing existing stems."""
        job = self.get_job(job_id)
        if job is None or not job.final_folder:
            return
        cancel_event = self._get_cancel_event(job_id)
        if cancel_event.is_set() or job.status == "done":
            with self._lock:
                self._cancel_events.pop(job_id, None)
            return

        log = lambda msg: self._append_log(job_id, msg)
        folder = Path(job.final_folder)
        saved_files = list(job.output_files)
        try:
            other_path = folder / "other.wav"
            if not other_path.is_file():
                raise FileNotFoundError(f"other.wav not found: {other_path}")

            self._update_job(
                job_id,
                status="running",
                stage="Loading BS-RoFormer-SW model",
                stage_index=1,
                stage_total=1,
                stage_label="Loading BS-RoFormer-SW model",
                chunks_done=0,
                chunks_total=0,
                progress_pct=0.0,
                elapsed_seconds=0.0,
                eta_seconds=None,
                error="",
            )
            log("Starting Hybrid Guitar Split (BS-RoFormer-SW) on other.wav...")
            other_wav, sr = load_audio(other_path)
            if sr != TARGET_SAMPLE_RATE:
                raise ValueError(f"Expected {TARGET_SAMPLE_RATE} Hz other.wav, got {sr} Hz")

            device_str = "cuda" if (job.device in ("", "auto") and torch.cuda.is_available()) else (
                "cpu" if job.device in ("", "auto") else job.device
            )
            target_device = torch.device(device_str)
            is_cuda = target_device.type == "cuda"
            g_chunks = estimate_bs_roformer_chunks(other_wav.shape[1])
            g_spc = 0.50 if is_cuda else 6.0
            g_overhead = 10.0 if is_cuda else 4.0
            g_stage = StagePlan(
                key="split_guitar",
                label="Splitting guitar (BS-RoFormer-SW)",
                load_label="Loading BS-RoFormer-SW model",
                est_chunks=g_chunks,
                est_sec_per_chunk=g_spc,
                est_seconds=max(1.0, g_chunks * g_spc + g_overhead),
                weight=1.0,
            )
            tracker = MultiStageProgress([g_stage])
            self._update_job(job_id, **tracker.loading_update(0))
            guitar, other_no_guitar = separate_guitar_from_other(
                other_wav,
                TARGET_SAMPLE_RATE,
                device=target_device,
                weights_dir=job.weights_dir.strip() or None,
                cancel_event=cancel_event,
                cancel_exc=JobCancelledError,
                on_progress=self._make_stage_progress_callback(job_id, tracker, 0, log),
                log_cb=log,
            )

            guitar_path = folder / "guitar.wav"
            other_ng_path = folder / "other_no_guitar.wav"
            save_wav(guitar_path, guitar.to("cpu", torch.float32).contiguous(), TARGET_SAMPLE_RATE)
            save_wav(other_ng_path, other_no_guitar.to("cpu", torch.float32).contiguous(), TARGET_SAMPLE_RATE)
            for fname in ("guitar.wav", "other_no_guitar.wav"):
                if fname not in saved_files:
                    saved_files.append(fname)
            log("Saved guitar.wav and other_no_guitar.wav (Stereo, 44100 Hz, 32-bit float)")

            if auto_guitar_mixes:
                for preset_key in ("guitar_with_vocals", "guitar_without_vocals"):
                    req_files, desc = resolve_combine_preset(preset_key, saved_files)
                    if all((folder / f).is_file() for f in req_files):
                        dest = combine_wav_stems(folder, req_files, COMBINE_PRESETS[preset_key]["filename"])
                        if dest.name not in saved_files:
                            saved_files.append(dest.name)
                        log(f"Updated {dest.name} ({desc}) (Stereo, {TARGET_SAMPLE_RATE} Hz, 32-bit float)")

            self._update_job(
                job_id,
                status="done",
                stage="Done",
                progress_pct=100.0,
                elapsed_seconds=round(tracker.elapsed(), 1),
                eta_seconds=0.0,
                output_files=saved_files,
                error="",
            )
            log("Hybrid Guitar Split complete.")
        except JobCancelledError as exc:
            log(f"CANCELLED: {exc or 'Hybrid Guitar Split cancelled.'}")
            self._update_job(
                job_id,
                status="done",
                stage="Done",
                eta_seconds=0.0,
                output_files=saved_files,
                error="Hybrid Guitar Split cancelled (original stems kept).",
            )
        except Exception as exc:
            msg = str(exc) or exc.__class__.__name__
            log(f"ERROR (Hybrid Guitar Split): {msg}")
            self._update_job(
                job_id,
                status="done",
                stage="Done",
                eta_seconds=0.0,
                output_files=saved_files,
                error=f"Hybrid Guitar Split failed: {msg} (original stems kept).",
            )
        finally:
            with self._lock:
                self._cancel_events.pop(job_id, None)
            _release_gpu_memory()

    def _make_progress_callback(self, job_id: str, label: str, log: Callable[[str], None]) -> Callable[[int, int, float, float | None], None]:
        last_logged_bucket = -1

        def _on_progress(done: int, total: int, elapsed: float, eta: float | None) -> None:
            nonlocal last_logged_bucket
            pct = (100.0 * done / total) if total > 0 else 0.0
            if done == 0:
                stage = f"{label} — Chunk 0/{total}"
            else:
                stage = f"{label} — Chunk {done}/{total} ({pct:.0f}%) | Elapsed {format_duration(elapsed)} | ETA {format_duration(eta)}"
            self._update_job(
                job_id,
                stage=stage,
                chunks_done=done,
                chunks_total=total,
                progress_pct=round(pct, 1),
                elapsed_seconds=round(elapsed, 1),
                eta_seconds=None if eta is None else round(eta, 1),
            )
            bucket = int(pct // 10)
            if done == 1 or done == total or (done > 0 and bucket > last_logged_bucket):
                last_logged_bucket = bucket
                log(stage)

        return _on_progress

    def _make_stage_progress_callback(
        self,
        job_id: str,
        tracker: MultiStageProgress,
        stage_idx: int,
        log: Callable[[str], None],
    ) -> Callable[[int, int, float, float | None], None]:
        last_logged_bucket = -1

        def _on_progress(done: int, total: int, _elapsed: float, stage_eta: float | None) -> None:
            nonlocal last_logged_bucket
            updates = tracker.chunk_update(stage_idx, done, total, stage_eta)
            self._update_job(job_id, **updates)
            stage_pct = (100.0 * done / total) if total > 0 else 0.0
            bucket = int(stage_pct // 10)
            if done == 1 or done == total or (done > 0 and bucket > last_logged_bucket):
                last_logged_bucket = bucket
                log(updates["stage"])

        return _on_progress

    def run_job_sync(self, job_id: str) -> None:
        """Executes a single job synchronously (used by the worker thread and tests)."""
        job = self.get_job(job_id)
        if job is None:
            return
        cancel_event = self._get_cancel_event(job_id)
        if job.status == "cancelled" or cancel_event.is_set():
            self._register_proc(job_id, None)
            shutil.rmtree(self.tmp_dir / job_id, ignore_errors=True)
            with self._lock:
                self._cancel_events.pop(job_id, None)
            return

        log = lambda msg: self._append_log(job_id, msg)
        reg_proc = lambda proc: self._register_proc(job_id, proc)
        job_tmp = self.tmp_dir / job_id
        separator = None
        dereverb_sep = None
        stems_out = None
        vocals_tensor = None
        other_tensor = None
        final_folder: Path | None = None
        created_final_folder = False

        try:
            job_tmp.mkdir(parents=True, exist_ok=True)
            self._update_job(
                job_id,
                status="running",
                stage="Preparing input",
                stage_index=0,
                stage_total=0,
                stage_label="",
                started_at=_now_iso(),
                error="",
                chunks_done=0,
                chunks_total=0,
                progress_pct=0.0,
                elapsed_seconds=0.0,
                eta_seconds=None,
            )
            mode_flags = []
            if job.compile_model and not job.low_vram:
                mode_flags.append("fast_compile=yes")
            if job.low_vram:
                mode_flags.append("low_vram=yes")
            if job.split_guitar:
                mode_flags.append("split_guitar=yes")
            mode_note = (", " + ", ".join(mode_flags)) if mode_flags else ""
            log(f"Started job {job_id} ({job.model}, stems={', '.join(job.stems)}, quality={job.quality or 'default'}{mode_note})")

            base_output_dir = validate_output_dir(job.output_dir)
            base_output_dir.mkdir(parents=True, exist_ok=True)

            if job.source_type == "youtube":
                self._update_job(job_id, stage="Downloading from YouTube")

                def _on_dl_pct(pct: float) -> None:
                    self._update_job(job_id, stage=f"Downloading from YouTube ({pct:.0f}%)", progress_pct=round(pct, 1))

                raw_path, title = download_youtube_audio(
                    job.youtube_url,
                    job_tmp,
                    job.cookies_browser,
                    log,
                    remote_components=job.remote_components,
                    cancel_event=cancel_event,
                    register_proc=reg_proc,
                    on_download_pct=_on_dl_pct,
                )
            elif job.source_type == "upload":
                raw_path = Path(job.upload_path)
                if not raw_path.is_file():
                    raise FileNotFoundError(f"Uploaded file not found: {raw_path}")
                title = Path(job.source_label).stem or "upload"
                log(f"Using uploaded file: {job.source_label}")
            else:
                raise ValueError(f"Unsupported source_type: {job.source_type}")

            if cancel_event.is_set():
                raise JobCancelledError("Cancelled before conversion.")

            self._update_job(job_id, title=title, stage="Converting to 44100 Hz 32-bit float stereo WAV", progress_pct=0.0)
            source_wav = job_tmp / "source.wav"
            convert_to_target_wav(raw_path, source_wav, log, cancel_event=cancel_event, register_proc=reg_proc)

            waveform, sample_rate = load_audio(source_wav)
            if sample_rate != TARGET_SAMPLE_RATE or waveform.shape[0] != TARGET_CHANNELS:
                raise RuntimeError(
                    f"Normalized source WAV has unexpected format: channels={waveform.shape[0]}, sample_rate={sample_rate}"
                )
            duration_sec = waveform.shape[1] / sample_rate
            log(f"Normalized input verified: {TARGET_CHANNELS} ch, {sample_rate} Hz, {duration_sec:.2f}s")

            if cancel_event.is_set():
                raise JobCancelledError("Cancelled before loading model.")

            device_arg = None if job.device in ("", "auto") else job.device
            dtype_map = {"auto": None, "": None, "bfloat16": torch.bfloat16, "float32": torch.float32}
            if job.dtype not in dtype_map:
                raise ValueError(f"Unsupported dtype: {job.dtype}")
            dtype_arg = dtype_map[job.dtype]
            weights_arg = job.weights_dir.strip() or None
            quality_arg = job.quality.strip() or None

            is_cuda = (job.device == "cuda") or (job.device in ("", "auto") and torch.cuda.is_available())
            stages = build_stage_plan(job, waveform.shape[1], is_cuda=is_cuda)
            stage_idx_by_key = {st.key: i for i, st in enumerate(stages)}
            tracker = MultiStageProgress(stages)
            primary_idx = stage_idx_by_key["primary"]
            if len(stages) > 1:
                summary = ", ".join(f"{i + 1}) {st.label}" for i, st in enumerate(stages))
                log(f"Planned {len(stages)} stages: {summary}")

            self._update_job(job_id, **tracker.loading_update(primary_idx))
            log(f"Loading model '{job.model}' (device={device_arg or 'auto'}, dtype={job.dtype or 'auto'})...")
            separator = StemSeparator.from_pretrained(
                job.model,
                stems=job.stems,
                quality=quality_arg,
                device=device_arg,
                dtype=dtype_arg,
                weights_dir=weights_arg,
            )
            log(f"Model loaded on device: {separator.device}")

            if cancel_event.is_set():
                raise JobCancelledError("Cancelled before separation.")

            log("Running source separation...")
            stems_out = _separate_with_progress(
                separator,
                waveform,
                TARGET_SAMPLE_RATE,
                cancel_event=cancel_event,
                on_progress=self._make_stage_progress_callback(job_id, tracker, primary_idx, log),
                low_vram=job.low_vram,
                compile_model=job.compile_model,
                model_name=job.model,
                log_cb=log,
                device_str=job.device,
            )

            if cancel_event.is_set():
                raise JobCancelledError("Cancelled before saving outputs.")

            folder_name = sanitize_folder_name(title, fallback=f"job-{job_id}")
            final_folder = unique_output_folder(base_output_dir, folder_name)
            final_folder.mkdir(parents=True, exist_ok=True)
            created_final_folder = True
            log(f"Saving stems to: {final_folder}")

            saved_files: list[str] = []
            for stem_name, tensor in stems_out.items():
                if cancel_event.is_set():
                    raise JobCancelledError("Cancelled while saving stems.")
                tensor_cpu = tensor.to("cpu", torch.float32).contiguous()
                if tensor_cpu.ndim != 2 or tensor_cpu.shape[0] != TARGET_CHANNELS:
                    raise RuntimeError(f"Stem '{stem_name}' had unexpected shape {list(tensor_cpu.shape)}")
                out_file = final_folder / f"{stem_name}.wav"
                save_wav(out_file, tensor_cpu, TARGET_SAMPLE_RATE)
                saved_files.append(out_file.name)
                log(f"Saved {out_file.name} (Stereo, {TARGET_SAMPLE_RATE} Hz, 32-bit float)")

            run_split_guitar = (
                job.split_guitar
                and job.model in ("v1-Large", "v1-Small")
                and "other" in stems_out
                and "split_guitar" in stage_idx_by_key
            )
            run_dereverb = (
                job.dereverb_vocals
                and job.model in ("v1-Large", "v1-Small")
                and "vocals" in stems_out
                and "dereverb" in stage_idx_by_key
            )
            if run_split_guitar:
                other_tensor = stems_out["other"].to("cpu", torch.float32).contiguous()
            if run_dereverb:
                vocals_tensor = stems_out["vocals"].to("cpu", torch.float32).contiguous()

            if run_split_guitar or run_dereverb:
                del separator
                separator = None
                del stems_out
                stems_out = None
                _release_gpu_memory()
                log("Released primary Stem Fission model from memory before next stage.")

            if run_split_guitar and other_tensor is not None:
                if cancel_event.is_set():
                    raise JobCancelledError("Cancelled before BS-RoFormer-SW guitar split.")
                split_idx = stage_idx_by_key["split_guitar"]
                self._update_job(job_id, **tracker.loading_update(split_idx))
                bs_device_str = "cuda" if (device_arg is None and torch.cuda.is_available()) else (device_arg or "cpu")
                guitar_wav, other_no_guitar = separate_guitar_from_other(
                    other_tensor,
                    TARGET_SAMPLE_RATE,
                    device=torch.device(bs_device_str),
                    weights_dir=weights_arg,
                    cancel_event=cancel_event,
                    cancel_exc=JobCancelledError,
                    on_progress=self._make_stage_progress_callback(job_id, tracker, split_idx, log),
                    log_cb=log,
                )
                save_wav(final_folder / "guitar.wav", guitar_wav.to("cpu", torch.float32).contiguous(), TARGET_SAMPLE_RATE)
                save_wav(
                    final_folder / "other_no_guitar.wav",
                    other_no_guitar.to("cpu", torch.float32).contiguous(),
                    TARGET_SAMPLE_RATE,
                )
                for fname in ("guitar.wav", "other_no_guitar.wav"):
                    if fname not in saved_files:
                        saved_files.append(fname)
                log("Saved guitar.wav and other_no_guitar.wav (Stereo, 44100 Hz, 32-bit float)")
                del other_tensor
                other_tensor = None
                _release_gpu_memory()

            if run_dereverb and vocals_tensor is not None:
                if cancel_event.is_set():
                    raise JobCancelledError("Cancelled before dereverb pass.")
                dereverb_idx = stage_idx_by_key["dereverb"]
                self._update_job(job_id, **tracker.loading_update(dereverb_idx))
                log("Loading model 'dereverb-v1-Large' for vocal dereverberation...")
                dereverb_sep = StemSeparator.from_pretrained(
                    "dereverb-v1-Large",
                    stems=("vocals", "reverb"),
                    quality=None,
                    device=device_arg,
                    dtype=dtype_arg,
                    weights_dir=weights_arg,
                )
                log("Running dereverb-v1-Large on extracted vocals...")
                dereverb_out = _separate_with_progress(
                    dereverb_sep,
                    vocals_tensor,
                    TARGET_SAMPLE_RATE,
                    cancel_event=cancel_event,
                    on_progress=self._make_stage_progress_callback(job_id, tracker, dereverb_idx, log),
                    low_vram=job.low_vram,
                    compile_model=job.compile_model,
                    model_name="dereverb-v1-Large",
                    log_cb=log,
                    device_str=job.device,
                )
                name_map = {"vocals": "vocals_dry.wav", "reverb": "vocals_reverb.wav"}
                for key, filename in name_map.items():
                    if cancel_event.is_set():
                        raise JobCancelledError("Cancelled while saving dereverb outputs.")
                    if key in dereverb_out:
                        tensor_cpu = dereverb_out[key].to("cpu", torch.float32).contiguous()
                        out_file = final_folder / filename
                        save_wav(out_file, tensor_cpu, TARGET_SAMPLE_RATE)
                        saved_files.append(out_file.name)
                        log(f"Saved {out_file.name} (Stereo, {TARGET_SAMPLE_RATE} Hz, 32-bit float)")
                del dereverb_out
                del dereverb_sep
                dereverb_sep = None
                del vocals_tensor
                vocals_tensor = None
                _release_gpu_memory()

            if job.save_source_wav:
                src_out = final_folder / "source.wav"
                shutil.copy2(source_wav, src_out)
                saved_files.append(src_out.name)
                log(f"Saved {src_out.name} (normalized input WAV)")

            for preset_key in job.combine_presets:
                if cancel_event.is_set():
                    raise JobCancelledError("Cancelled while combining stems.")
                if preset_key not in COMBINE_PRESETS:
                    continue
                req_files, desc = resolve_combine_preset(preset_key, saved_files)
                if all((final_folder / f).is_file() for f in req_files):
                    dest = combine_wav_stems(final_folder, req_files, COMBINE_PRESETS[preset_key]["filename"])
                    if dest.name not in saved_files:
                        saved_files.append(dest.name)
                    log(f"Combined {dest.name} ({desc}) (Stereo, {TARGET_SAMPLE_RATE} Hz, 32-bit float)")

            self._update_job(
                job_id,
                status="done",
                stage="Done",
                progress_pct=100.0,
                elapsed_seconds=round(tracker.elapsed(), 1),
                eta_seconds=0.0,
                finished_at=_now_iso(),
                final_folder=str(final_folder),
                output_files=saved_files,
            )
            log(f"Completed job {job_id}. Saved {len(saved_files)} file(s).")

        except JobCancelledError as exc:
            if created_final_folder and final_folder is not None and final_folder.exists():
                shutil.rmtree(final_folder, ignore_errors=True)
                log(f"Removed partial output folder: {final_folder}")
            log(f"CANCELLED: {exc or 'Job cancelled.'}")
            self._update_job(
                job_id,
                status="cancelled",
                stage="Cancelled",
                eta_seconds=None,
                finished_at=_now_iso(),
                final_folder="",
                output_files=[],
                error="",
            )
        except Exception as exc:
            error_msg = str(exc) or exc.__class__.__name__
            log(f"ERROR: {error_msg}")
            self._update_job(
                job_id,
                status="error",
                stage="Error",
                eta_seconds=None,
                finished_at=_now_iso(),
                error=error_msg,
            )
        finally:
            self._register_proc(job_id, None)
            with self._lock:
                self._cancel_events.pop(job_id, None)
            if dereverb_sep is not None:
                del dereverb_sep
            if separator is not None:
                del separator
            if stems_out is not None:
                del stems_out
            if vocals_tensor is not None:
                del vocals_tensor
            if other_tensor is not None:
                del other_tensor
            _release_gpu_memory()
            shutil.rmtree(job_tmp, ignore_errors=True)

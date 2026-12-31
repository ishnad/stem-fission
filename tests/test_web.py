"""Tests for the Stem Fission early-2000s web app and WAV output guarantee."""

from __future__ import annotations

import io
import json
import math
import struct
import subprocess
import tempfile
import threading
import time
import unittest
import wave
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jwt
import torch
from cryptography.hazmat.primitives.asymmetric import rsa

import stem_fission.separator as sep_mod
from stem_fission import StemSeparator, load_audio, save_wav
from stem_fission.encoder import AudioEncoder, EncoderConfig
from stem_fission.separator import SAMPLE_RATE, Separator, SeparatorConfig
from web.app import create_app
from web.config import (
    AppConfig,
    DEFAULT_OUTPUT_DIR,
    load_config,
    normalize_team_domain,
    save_config,
)
from web.bs_roformer import BSRoformer, GUITAR_STEM_INDEX, separate_guitar_from_other
from web.worker import (
    JobManager,
    _apply_compiled_separators,
    _apply_low_vram_slicing,
    _fast_rope_context,
    _separate_with_progress,
    combine_wav_stems,
    format_duration,
    resolve_combine_preset,
    sanitize_folder_name,
    unique_output_folder,
)


def _write_mono_48k_pcm16_wav(path: Path, seconds: float = 0.25) -> None:
    sample_rate = 48000
    frames = int(sample_rate * seconds)
    buf = bytearray()
    for i in range(frames):
        val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
        buf.extend(struct.pack("<h", val))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(buf))


def _read_wav_fmt_header(path: Path) -> tuple[int, int, int, int]:
    """Returns (format_tag, channels, sample_rate, bits_per_sample)."""
    data = path.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    offset = 12
    while offset + 8 <= len(data):
        name, size = struct.unpack_from("<4sI", data, offset)
        if name == b"fmt ":
            fmt_tag, channels, sample_rate, _, _, bits = struct.unpack_from("<HHIIHH", data, offset + 8)
            return fmt_tag, channels, sample_rate, bits
        offset += 8 + size + (size % 2)
    raise AssertionError("WAV file missing fmt chunk")


def _ffprobe_stream_info(path: Path) -> dict[str, str]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_name,channels,sample_rate",
            "-of",
            "default=noprint_wrappers=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = {}
    for line in proc.stdout.strip().splitlines():
        if "=" in line:
            key, val = line.split("=", 1)
            info[key.strip()] = val.strip()
    return info


class _FakeSeparator:
    def __init__(self, stems: list[str]) -> None:
        self._stems = stems
        self.device = torch.device("cpu")

    def separate(self, waveform: torch.Tensor, sample_rate: int) -> dict[str, torch.Tensor]:
        assert sample_rate == 44100
        assert waveform.shape[0] == 2
        return {stem: waveform.clone() * (0.25 if idx % 2 else 0.5) for idx, stem in enumerate(self._stems)}


class ConfigAndPathTest(unittest.TestCase):
    def test_default_output_dir_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            default_cfg = load_config(cfg_path)
            self.assertEqual(default_cfg.output_dir, DEFAULT_OUTPUT_DIR)
            self.assertEqual(default_cfg.output_dir, r"C:\Users\Admin\Desktop\stems")
            self.assertTrue(default_cfg.require_cf_access)
            self.assertTrue(default_cfg.compile_model_default)
            self.assertFalse(default_cfg.low_vram_default)

            updated = AppConfig(
                output_dir=r"C:\Temp\CustomStems",
                yt_dlp_cookies_browser="chrome",
                cf_access_team_domain="https://MyTeam/",
                cf_access_aud="aud-123",
            )
            save_config(updated, cfg_path)
            loaded = load_config(cfg_path)
            self.assertEqual(loaded.output_dir, r"C:\Temp\CustomStems")
            self.assertEqual(loaded.yt_dlp_cookies_browser, "chrome")
            self.assertEqual(loaded.cf_access_team_domain, "myteam.cloudflareaccess.com")
            self.assertEqual(loaded.cf_access_aud, "aud-123")

            # Legacy config.json containing removed allowed_emails key still loads cleanly
            legacy_data = json.loads(cfg_path.read_text(encoding="utf-8"))
            legacy_data["allowed_emails"] = ["old@example.com"]
            cfg_path.write_text(json.dumps(legacy_data), encoding="utf-8")
            self.assertEqual(load_config(cfg_path).cf_access_aud, "aud-123")

    def test_normalize_team_domain(self) -> None:
        self.assertEqual(normalize_team_domain("myteam"), "myteam.cloudflareaccess.com")
        self.assertEqual(normalize_team_domain("https://MyTeam.cloudflareaccess.com/cdn-cgi/access"), "myteam.cloudflareaccess.com")
        self.assertEqual(normalize_team_domain(""), "")

    def test_sanitize_and_unique_folder_name(self) -> None:
        self.assertEqual(sanitize_folder_name('My: Song? <"Live">/Test*'), "My Song Live Test")
        self.assertEqual(sanitize_folder_name("CON"), "_CON")
        self.assertEqual(sanitize_folder_name("...   ..."), "untitled")
        self.assertEqual(len(sanitize_folder_name("a" * 150)), 100)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            first = unique_output_folder(base, "Track")
            first.mkdir()
            second = unique_output_folder(base, "Track")
            second.mkdir()
            third = unique_output_folder(base, "Track")
            self.assertEqual(first.name, "Track")
            self.assertEqual(second.name, "Track (2)")
            self.assertEqual(third.name, "Track (3)")


class AudioFormatGuaranteeTest(unittest.TestCase):
    def test_mono_48k_pcm16_converts_to_stereo_44100_float32_stems_and_dereverb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            tmp_dir = root / "tmp"
            jobs_path = root / "jobs.json"
            upload_file = root / "weird_input.wav"
            _write_mono_48k_pcm16_wav(upload_file, seconds=0.25)

            manager = JobManager(jobs_path=jobs_path, tmp_dir=tmp_dir, start_worker=False)
            job = manager.create_job(
                source_type="upload",
                source_label="My: Song?.wav",
                upload_path=str(upload_file),
                model="v1-Large",
                stems=["vocals", "other"],
                quality="medium",
                device="cpu",
                dtype="float32",
                dereverb_vocals=True,
                save_source_wav=True,
                output_dir=str(out_dir),
            )

            def fake_from_pretrained(model: str, *, stems=None, **kwargs):
                chosen = list(stems) if stems else ["vocals", "reverb"]
                return _FakeSeparator(chosen)

            with patch("web.worker.StemSeparator.from_pretrained", side_effect=fake_from_pretrained):
                manager.run_job_sync(job.id)

            finished = manager.get_job(job.id)
            assert finished is not None
            self.assertEqual(finished.status, "done", msg=f"Job failed: {finished.error} | logs={finished.log_lines}")
            self.assertEqual(
                set(finished.output_files),
                {"vocals.wav", "other.wav", "vocals_dry.wav", "vocals_reverb.wav", "source.wav"},
            )

            final_folder = Path(finished.final_folder)
            for filename in finished.output_files:
                wav_path = final_folder / filename
                self.assertTrue(wav_path.is_file(), msg=f"Missing {wav_path}")
                # Check raw RIFF header directly.
                fmt_tag, channels, sample_rate, bits = _read_wav_fmt_header(wav_path)
                self.assertEqual((fmt_tag, channels, sample_rate, bits), (3, 2, 44100, 32), msg=filename)
                # Double-check with ffprobe.
                probe = _ffprobe_stream_info(wav_path)
                self.assertEqual(
                    probe,
                    {"codec_name": "pcm_f32le", "channels": "2", "sample_rate": "44100"},
                    msg=f"ffprobe mismatch for {filename}: {probe}",
                )


class AuthAndRoutesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        root = Path(self._tmpdir.name)
        self.cfg_path = root / "config.json"
        self.jobs_path = root / "jobs.json"
        self.tmp_dir = root / "tmp"
        self.out_dir = root / "stems"
        save_config(AppConfig(output_dir=str(self.out_dir)), self.cfg_path)
        self.app = create_app(
            config_path=self.cfg_path,
            jobs_path=self.jobs_path,
            tmp_dir=self.tmp_dir,
            start_worker=False,
        )
        self.client = self.app.test_client()

    def test_health_and_local_pages(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_data(as_text=True).strip(), "ok")

        idx = self.client.get("/")
        self.assertEqual(idx.status_code, 200)
        html = idx.get_data(as_text=True)
        self.assertIn("Stem Fission Web Utility", html)
        self.assertIn("44100 Hz, 32-bit float", html)
        self.assertIn(str(self.out_dir), html)

        settings = self.client.get("/settings")
        self.assertEqual(settings.status_code, 200)
        self.assertIn("Cloudflare Access", settings.get_data(as_text=True))

    def test_cloudflare_access_headers(self) -> None:
        # Missing headers on proxied request -> 403
        resp = self.client.get("/", headers={"Cf-Ray": "abc123", "Host": "stems.danish-khalled.com"})
        self.assertEqual(resp.status_code, 403)

        # Health endpoint stays open even when proxied
        health = self.client.get("/health", headers={"Cf-Ray": "abc123", "Host": "stems.danish-khalled.com"})
        self.assertEqual(health.status_code, 200)

        # Any email authenticated by Cloudflare Zero Trust is allowed
        for email in ("danish@example.com", "friend@example.com"):
            ok = self.client.get(
                "/",
                headers={
                    "Cf-Ray": "abc123",
                    "Host": "stems.danish-khalled.com",
                    "Cf-Access-Jwt-Assertion": "opaque-token",
                    "Cf-Access-Authenticated-User-Email": email,
                },
            )
            self.assertEqual(ok.status_code, 200)
            self.assertIn(email, ok.get_data(as_text=True))

    def test_cloudflare_access_rs256_jwt_verification(self) -> None:
        private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        wrong_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        public_key = private_key.public_key()
        issuer = "https://myteam.cloudflareaccess.com"
        aud = "test-aud-tag"

        save_config(
            AppConfig(
                output_dir=str(self.out_dir),
                cf_access_team_domain="myteam",
                cf_access_aud=aud,
            ),
            self.cfg_path,
        )

        now = int(time.time())
        valid_token = jwt.encode(
            {"iss": issuer, "aud": [aud], "email": "danish@example.com", "exp": now + 300},
            private_key,
            algorithm="RS256",
            headers={"kid": "k1"},
        )
        wrong_sig_token = jwt.encode(
            {"iss": issuer, "aud": [aud], "email": "danish@example.com", "exp": now + 300},
            wrong_key,
            algorithm="RS256",
            headers={"kid": "k1"},
        )
        wrong_aud_token = jwt.encode(
            {"iss": issuer, "aud": ["other-aud"], "email": "danish@example.com", "exp": now + 300},
            private_key,
            algorithm="RS256",
            headers={"kid": "k1"},
        )
        expired_token = jwt.encode(
            {"iss": issuer, "aud": [aud], "email": "danish@example.com", "exp": now - 60},
            private_key,
            algorithm="RS256",
            headers={"kid": "k1"},
        )

        fake_client = SimpleNamespace(get_signing_key_from_jwt=lambda _tok: SimpleNamespace(key=public_key))
        with patch("web.auth._get_jwk_client", return_value=fake_client):
            base_headers = {
                "Cf-Ray": "abc123",
                "Host": "stems.danish-khalled.com",
                "Cf-Access-Authenticated-User-Email": "danish@example.com",
            }
            self.assertEqual(
                self.client.get("/", headers={**base_headers, "Cf-Access-Jwt-Assertion": valid_token}).status_code,
                200,
            )
            self.assertEqual(
                self.client.get("/", headers={**base_headers, "Cf-Access-Jwt-Assertion": wrong_sig_token}).status_code,
                403,
            )
            self.assertEqual(
                self.client.get("/", headers={**base_headers, "Cf-Access-Jwt-Assertion": wrong_aud_token}).status_code,
                403,
            )
            self.assertEqual(
                self.client.get("/", headers={**base_headers, "Cf-Access-Jwt-Assertion": expired_token}).status_code,
                403,
            )

    def test_settings_update_and_job_validation_and_csrf(self) -> None:
        new_out = str(self.out_dir / "nested")
        resp = self.client.post(
            "/settings",
            data={
                "output_dir": new_out,
                "public_hostname": "stems.danish-khalled.com",
                "yt_dlp_cookies_browser": "firefox",
                "require_cf_access": "1",
                "cf_access_team_domain": "myteam",
                "cf_access_aud": "aud1",
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Settings saved.", resp.get_data(as_text=True))
        cfg = load_config(self.cfg_path)
        self.assertEqual(cfg.yt_dlp_cookies_browser, "firefox")
        self.assertEqual(cfg.cf_access_team_domain, "myteam.cloudflareaccess.com")
        self.assertEqual(cfg.cf_access_aud, "aud1")

        # CSRF cross-origin POST rejected
        csrf_resp = self.client.post(
            "/settings",
            data={"output_dir": new_out},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(csrf_resp.status_code, 403)

        # Validation errors on /jobs
        self.assertEqual(self.client.post("/jobs", data={}).status_code, 400)
        self.assertEqual(
            self.client.post("/jobs", data={"youtube_url": "ftp://bad.example/video"}).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/jobs",
                data={"youtube_url": "https://youtube.com/watch?v=abc", "model": "not-a-model"},
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/jobs",
                data={
                    "youtube_url": "https://youtube.com/watch?v=abc",
                    "model": "dereverb-v1-Large",
                    "stems": ["drums"],
                },
            ).status_code,
            400,
        )

    def test_download_zip_traversal_and_delete(self) -> None:
        manager: JobManager = self.app.config["JOB_MANAGER"]
        upload_src = Path(self._tmpdir.name) / "src.wav"
        _write_mono_48k_pcm16_wav(upload_src, seconds=0.1)
        job = manager.create_job(
            source_type="upload",
            source_label="song.wav",
            upload_path=str(upload_src),
            model="v1-Small",
            stems=["vocals", "drums"],
            quality="medium",
            device="cpu",
            dtype="float32",
            dereverb_vocals=False,
            save_source_wav=False,
            output_dir=str(self.out_dir),
        )
        with patch(
            "web.worker.StemSeparator.from_pretrained",
            return_value=_FakeSeparator(["vocals", "drums"]),
        ):
            manager.run_job_sync(job.id)

        with self.client.get(f"/jobs/{job.id}/download/vocals.wav") as dl:
            self.assertEqual(dl.status_code, 200)
            self.assertEqual(dl.data[:4], b"RIFF")

        with self.client.get(f"/jobs/{job.id}/download/..%2Fconfig.json") as traversal:
            self.assertIn(traversal.status_code, (403, 404))

        with self.client.get(f"/jobs/{job.id}/download.zip") as zf_resp:
            self.assertEqual(zf_resp.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(zf_resp.data), "r") as zf:
                self.assertEqual(set(zf.namelist()), {"vocals.wav", "drums.wav"})

        # Delete from history keeps WAV files on disk
        finished = manager.get_job(job.id)
        assert finished is not None
        vocals_path = Path(finished.final_folder) / "vocals.wav"
        del_resp = self.client.post(f"/jobs/{job.id}/delete")
        self.assertEqual(del_resp.status_code, 302)
        self.assertIsNone(manager.get_job(job.id))
        self.assertTrue(vocals_path.is_file())

    def test_settings_low_vram_and_remote_components_and_legacy_jobs(self) -> None:
        resp = self.client.post(
            "/settings",
            data={
                "output_dir": str(self.out_dir),
                "public_hostname": "stems.danish-khalled.com",
                "require_cf_access": "1",
                # omit compile_model_default, low_vram_default, and yt_dlp_remote_components to verify False persistence
            },
        )
        self.assertEqual(resp.status_code, 200)
        cfg = load_config(self.cfg_path)
        self.assertFalse(cfg.compile_model_default)
        self.assertFalse(cfg.low_vram_default)
        self.assertFalse(cfg.yt_dlp_remote_components)

        # Re-enable all three
        resp2 = self.client.post(
            "/settings",
            data={
                "output_dir": str(self.out_dir),
                "public_hostname": "stems.danish-khalled.com",
                "require_cf_access": "1",
                "compile_model_default": "1",
                "low_vram_default": "1",
                "yt_dlp_remote_components": "1",
            },
        )
        self.assertEqual(resp2.status_code, 200)
        cfg2 = load_config(self.cfg_path)
        self.assertTrue(cfg2.compile_model_default)
        self.assertTrue(cfg2.low_vram_default)
        self.assertTrue(cfg2.yt_dlp_remote_components)

        # Legacy jobs.json record (without new progress/low_vram fields) loads cleanly
        legacy_path = Path(self._tmpdir.name) / "legacy_jobs.json"
        legacy_path.write_text(
            json.dumps(
                [
                    {
                        "id": "legacy01",
                        "created_at": "2026-12-31 19:42:36",
                        "source_type": "youtube",
                        "source_label": "https://youtu.be/example",
                        "model": "v1-Large",
                        "stems": ["vocals", "drums", "bass", "other"],
                        "quality": "",
                        "device": "auto",
                        "dtype": "auto",
                        "dereverb_vocals": False,
                        "save_source_wav": False,
                        "output_dir": str(self.out_dir),
                        "status": "done",
                        "stage": "Done",
                    }
                ]
            ),
            encoding="utf-8",
        )
        legacy_mgr = JobManager(jobs_path=legacy_path, tmp_dir=self.tmp_dir, start_worker=False)
        loaded = legacy_mgr.get_job("legacy01")
        assert loaded is not None
        self.assertFalse(loaded.compile_model)
        self.assertFalse(loaded.low_vram)
        self.assertTrue(loaded.remote_components)
        self.assertEqual(loaded.chunks_done, 0)
        self.assertEqual(loaded.chunks_total, 0)
        self.assertIsNone(loaded.eta_seconds)

    def test_cancel_queued_and_running_job(self) -> None:
        manager: JobManager = self.app.config["JOB_MANAGER"]
        # 1) Queued cancel via HTTP endpoint
        q_job = manager.create_job(
            source_type="youtube",
            source_label="https://youtu.be/queued1",
            youtube_url="https://youtu.be/queued1",
            model="v1-Small",
            stems=["vocals"],
            quality="medium",
            device="cpu",
            dtype="float32",
            dereverb_vocals=False,
            save_source_wav=False,
            output_dir=str(self.out_dir),
        )
        with self.client.post(f"/jobs/{q_job.id}/cancel", data={"next": "/"}) as c_resp:
            self.assertEqual(c_resp.status_code, 302)
            self.assertEqual(c_resp.headers["Location"], "/")
        q_after = manager.get_job(q_job.id)
        assert q_after is not None
        self.assertEqual(q_after.status, "cancelled")

        # Worker skips cancelled queued job without calling download/model
        with patch("web.worker.download_youtube_audio") as mock_dl:
            manager.run_job_sync(q_job.id)
            mock_dl.assert_not_called()

        # Cancelled job can be removed from history
        with self.client.post(f"/jobs/{q_job.id}/delete") as d_resp:
            self.assertEqual(d_resp.status_code, 302)
        self.assertIsNone(manager.get_job(q_job.id))

        # 2) Running cancel mid-separation leaves no partial output folder
        upload_src = Path(self._tmpdir.name) / "run_cancel.wav"
        _write_mono_48k_pcm16_wav(upload_src, seconds=0.1)
        r_job = manager.create_job(
            source_type="upload",
            source_label="CancelMe.wav",
            upload_path=str(upload_src),
            model="v1-Small",
            stems=["vocals"],
            quality="medium",
            device="cpu",
            dtype="float32",
            dereverb_vocals=False,
            save_source_wav=False,
            output_dir=str(self.out_dir),
        )
        started_sep = threading.Event()

        class _SlowSep:
            def __init__(self) -> None:
                self.device = torch.device("cpu")

            def separate(self, waveform: torch.Tensor, sample_rate: int) -> dict[str, torch.Tensor]:
                started_sep.set()
                time.sleep(0.15)
                return {"vocals": waveform.clone()}

        worker = threading.Thread(target=manager.run_job_sync, args=(r_job.id,))
        with patch("web.worker.StemSeparator.from_pretrained", return_value=_SlowSep()):
            worker.start()
            self.assertTrue(started_sep.wait(timeout=5))
            ok, err = manager.cancel_job(r_job.id)
            self.assertTrue(ok, msg=err)
            worker.join(timeout=10)

        r_after = manager.get_job(r_job.id)
        assert r_after is not None
        self.assertEqual(r_after.status, "cancelled")
        self.assertEqual(r_after.output_files, [])
        self.assertFalse((self.out_dir / "CancelMe").exists())


class ProgressAndLowVramTest(unittest.TestCase):
    def _build_tiny_separator(self, device: str = "cpu") -> StemSeparator:
        torch.manual_seed(0)
        enc_cfg = EncoderConfig(dim=128, depth=1, heads=2)
        sep_cfg = SeparatorConfig(
            stems=1,
            dim=16,
            heads=2,
            bands=12,
            spectral_dim=8,
            spectral_heads=2,
            feature_layers=2,
            strides=(1, 1),
            refinement_passes=1,
        )
        encoder = AudioEncoder(enc_cfg).requires_grad_(False).eval().to(device)
        sep_v = Separator(sep_cfg).requires_grad_(False).eval().to(device)
        sep_d = Separator(sep_cfg).requires_grad_(False).eval().to(device)
        return StemSeparator(
            encoder,
            {("vocals",): sep_v, ("drums",): sep_d},
            ("vocals", "drums", "other"),
            residual="other",
            extend_edges=True,
            passes=1,
            overlap=2,
        )

    def test_format_duration(self) -> None:
        self.assertEqual(format_duration(None), "--:--")
        self.assertEqual(format_duration(0), "00:00")
        self.assertEqual(format_duration(65), "01:05")
        self.assertEqual(format_duration(3661), "1:01:01")

    def test_progress_and_low_vram_numerical_equivalence_cpu(self) -> None:
        # 10 seconds at 44100 Hz produces multiple 8-second overlapping chunks
        waveform = 0.1 * torch.randn(2, 10 * SAMPLE_RATE)
        ref_sep = self._build_tiny_separator("cpu")
        ref_out = ref_sep.separate(waveform, SAMPLE_RATE)

        test_sep = self._build_tiny_separator("cpu")
        _apply_low_vram_slicing(test_sep, frame_chunk=8)
        # Idempotent wrapping check
        _apply_low_vram_slicing(test_sep, frame_chunk=8)

        events: list[tuple[int, int, float, float | None]] = []
        out = _separate_with_progress(
            test_sep,
            waveform,
            SAMPLE_RATE,
            on_progress=lambda d, t, e, eta: events.append((d, t, e, eta)),
            low_vram=False,
            device_str="cpu",
        )
        self.assertGreater(len(events), 2)
        self.assertEqual(events[0][0], 0)
        self.assertEqual(events[-1][0], events[-1][1])
        self.assertGreaterEqual(events[-1][1], 2)
        for stem in ("vocals", "drums", "other"):
            torch.testing.assert_close(out[stem], ref_out[stem], rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_low_vram_cuda_offload_matches_reference(self) -> None:
        waveform = 0.1 * torch.randn(2, 10 * SAMPLE_RATE)
        ref_sep = self._build_tiny_separator("cuda")
        ref_out = ref_sep.separate(waveform, SAMPLE_RATE)

        low_sep = self._build_tiny_separator("cuda")
        events: list[tuple[int, int, float, float | None]] = []
        out = _separate_with_progress(
            low_sep,
            waveform,
            SAMPLE_RATE,
            on_progress=lambda d, t, e, eta: events.append((d, t, e, eta)),
            low_vram=True,
            device_str="cuda",
            super_batch=2,
        )
        self.assertEqual(events[0][0], 0)
        self.assertEqual(events[-1][0], events[-1][1])
        for stem in ("vocals", "drums", "other"):
            torch.testing.assert_close(out[stem], ref_out[stem], rtol=1e-5, atol=1e-5)

    def test_fast_rope_context_equivalence_and_restore(self) -> None:
        orig_rot = sep_mod._rotary
        orig_apply = sep_mod.apply_rotary
        orig_hann = torch.hann_window

        # Check float32 on CPU
        waveform = 0.1 * torch.randn(2, 10 * SAMPLE_RATE)
        ref_cpu = self._build_tiny_separator("cpu")
        expected_cpu = ref_cpu.separate(waveform, SAMPLE_RATE)
        with _fast_rope_context(torch.float32):
            actual_cpu = ref_cpu.separate(waveform, SAMPLE_RATE)
        for stem in ("vocals", "drums", "other"):
            torch.testing.assert_close(actual_cpu[stem], expected_cpu[stem], rtol=1e-4, atol=1e-4)

        # Verify globals restored cleanly even after context exit
        self.assertIs(sep_mod._rotary, orig_rot)
        self.assertIs(sep_mod.apply_rotary, orig_apply)
        self.assertIs(torch.hann_window, orig_hann)

        # Check bfloat16 on CUDA when available
        if torch.cuda.is_available():
            ref_gpu = self._build_tiny_separator("cuda")
            ref_gpu.encoder.to(torch.bfloat16)
            for s in ref_gpu.separators.values():
                s.to(torch.bfloat16)
            expected_gpu = ref_gpu.separate(waveform, SAMPLE_RATE)
            with _fast_rope_context(torch.bfloat16):
                actual_gpu = ref_gpu.separate(waveform, SAMPLE_RATE)
            for stem in ("vocals", "drums", "other"):
                torch.testing.assert_close(actual_gpu[stem], expected_gpu[stem], rtol=2e-2, atol=5e-3)
            self.assertIs(sep_mod._rotary, orig_rot)
            self.assertIs(sep_mod.apply_rotary, orig_apply)
            self.assertIs(torch.hann_window, orig_hann)

    def test_compiled_separator_dispatches_only_full_chunks(self) -> None:
        full_spec = torch.randn(1, 16, 801, 1025)
        full_res = [torch.randn(1, 800, 1, 16) for _ in range(3)]
        short_res = [torch.randn(1, 450, 1, 16) for _ in range(3)]

        class _DummySep:
            def __init__(self) -> None:
                self.orig_calls = 0
                self.compiled_calls = 0

            def modules(self):
                return []

            def _transform(self, spectrum, residuals, embedding):
                self.orig_calls += 1
                return torch.zeros(1)

        dummy = _DummySep()
        dummy_container = SimpleNamespace(separators={("vocals",): dummy})

        def spy_compile(fn, dynamic=False):
            def _wrapped(spectrum, residuals, embedding):
                dummy.compiled_calls += 1
                return fn(spectrum, residuals, embedding)
            return _wrapped

        with patch("web.worker.torch.compile", side_effect=spy_compile):
            _apply_compiled_separators(dummy_container, frame_chunk=128)  # type: ignore[arg-type]

        dummy._transform(full_spec, full_res, None)
        self.assertEqual(dummy.compiled_calls, 1)
        self.assertEqual(dummy.orig_calls, 1)

        # Short tail chunk (450 feature frames < 800) must bypass compiled path!
        dummy._transform(full_spec, short_res, None)
        self.assertEqual(dummy.compiled_calls, 1)
        self.assertEqual(dummy.orig_calls, 2)


class StemCombinerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        root = Path(self._tmpdir.name)
        self.cfg_path = root / "config.json"
        self.jobs_path = root / "jobs.json"
        self.tmp_dir = root / "tmp"
        self.out_dir = root / "stems"
        save_config(AppConfig(output_dir=str(self.out_dir)), self.cfg_path)
        self.app = create_app(
            config_path=self.cfg_path,
            jobs_path=self.jobs_path,
            tmp_dir=self.tmp_dir,
            start_worker=False,
        )
        self.client = self.app.test_client()

    def test_combine_wav_stems_math_format_and_protection(self) -> None:
        folder = self.out_dir / "track"
        folder.mkdir(parents=True)
        a = torch.full((2, 4410), 0.125, dtype=torch.float32)
        b = torch.full((2, 4410), -0.375, dtype=torch.float32)
        save_wav(folder / "vocals.wav", a, 44100)
        save_wav(folder / "drums.wav", b, 44100)

        dest = combine_wav_stems(folder, ["vocals.wav", "drums.wav"], "my_mix.wav")
        self.assertEqual(dest.name, "my_mix.wav")
        loaded, sr = load_audio(dest)
        self.assertEqual(sr, 44100)
        torch.testing.assert_close(loaded, a + b, rtol=1e-6, atol=1e-6)
        self.assertEqual(_read_wav_fmt_header(dest), (3, 2, 44100, 32))
        self.assertEqual(
            _ffprobe_stream_info(dest),
            {"codec_name": "pcm_f32le", "channels": "2", "sample_rate": "44100"},
        )

        # Reject overwriting protected original stem
        with self.assertRaises(ValueError):
            combine_wav_stems(folder, ["vocals.wav", "drums.wav"], "vocals.wav")
        # Reject fewer than 2 distinct stems
        with self.assertRaises(ValueError):
            combine_wav_stems(folder, ["vocals.wav", "vocals.wav"], "solo.wav")

    def test_auto_combine_presets_and_post_combine_routes(self) -> None:
        manager: JobManager = self.app.config["JOB_MANAGER"]
        upload_src = Path(self._tmpdir.name) / "song_src.wav"
        _write_mono_48k_pcm16_wav(upload_src, seconds=0.1)

        job = manager.create_job(
            source_type="upload",
            source_label="GuitarSong.wav",
            upload_path=str(upload_src),
            model="v1-Large",
            stems=["vocals", "drums", "bass", "other"],
            quality="medium",
            device="cpu",
            dtype="float32",
            dereverb_vocals=False,
            save_source_wav=False,
            combine_presets=["guitar_with_vocals", "guitar_without_vocals"],
            output_dir=str(self.out_dir),
        )
        with patch(
            "web.worker.StemSeparator.from_pretrained",
            return_value=_FakeSeparator(["vocals", "drums", "bass", "other"]),
        ):
            manager.run_job_sync(job.id)

        finished = manager.get_job(job.id)
        assert finished is not None
        self.assertEqual(finished.status, "done")
        self.assertIn("guitar_backing_with_vocals.wav", finished.output_files)
        self.assertIn("guitar_backing_without_vocals.wav", finished.output_files)

        # Post-extraction validation: fewer than 2 stems -> 400
        with self.client.post(
            f"/jobs/{job.id}/combine",
            data={"source_files": ["vocals.wav"], "output_name": "bad.wav"},
        ) as bad_resp:
            self.assertEqual(bad_resp.status_code, 400)

        # Post-extraction one-click preset
        with self.client.post(
            f"/jobs/{job.id}/combine",
            data={"preset": "instrumental"},
        ) as preset_resp:
            self.assertEqual(preset_resp.status_code, 302)
            self.assertIn("combined=instrumental_no_vocals.wav", preset_resp.headers["Location"])

        # Post-extraction custom combination
        with self.client.post(
            f"/jobs/{job.id}/combine",
            data={"source_files": ["vocals.wav", "bass.wav"], "output_name": "vocals_plus_bass"},
        ) as custom_resp:
            self.assertEqual(custom_resp.status_code, 302)
            self.assertIn("combined=vocals_plus_bass.wav", custom_resp.headers["Location"])

        # Combined WAV is individually downloadable and included in ZIP
        with self.client.get(f"/jobs/{job.id}/download/vocals_plus_bass.wav") as dl:
            self.assertEqual(dl.status_code, 200)
            self.assertEqual(dl.data[:4], b"RIFF")

        with self.client.get(f"/jobs/{job.id}/download.zip") as zf_resp:
            self.assertEqual(zf_resp.status_code, 200)
            with zipfile.ZipFile(io.BytesIO(zf_resp.data), "r") as zf:
                names = set(zf.namelist())
                self.assertIn("guitar_backing_with_vocals.wav", names)
                self.assertIn("guitar_backing_without_vocals.wav", names)
                self.assertIn("instrumental_no_vocals.wav", names)
                self.assertIn("vocals_plus_bass.wav", names)


class HybridGuitarSplitTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmpdir.cleanup)
        root = Path(self._tmpdir.name)
        self.cfg_path = root / "config.json"
        self.jobs_path = root / "jobs.json"
        self.tmp_dir = root / "tmp"
        self.out_dir = root / "stems"
        save_config(AppConfig(output_dir=str(self.out_dir)), self.cfg_path)
        self.app = create_app(
            config_path=self.cfg_path,
            jobs_path=self.jobs_path,
            tmp_dir=self.tmp_dir,
            start_worker=False,
        )
        self.client = self.app.test_client()

    def test_bs_roformer_architecture_keys_and_residual(self) -> None:
        torch.manual_seed(0)
        tiny = BSRoformer(
            dim=16,
            depth=1,
            stereo=True,
            num_stems=6,
            time_transformer_depth=1,
            freq_transformer_depth=1,
            freqs_per_bands=(512, 513),
            dim_head=8,
            heads=2,
            attn_dropout=0.0,
            ff_dropout=0.0,
            mask_estimator_depth=2,
            mlp_expansion_factor=2,
        ).eval()
        keys = set(tiny.state_dict().keys())
        self.assertIn("layers.0.0.layers.0.0.rotary_embed.freqs", keys)
        self.assertIn("band_split.to_features.0.0.gamma", keys)
        self.assertIn("mask_estimators.4.to_freqs.0.0.0.weight", keys)
        self.assertIn("final_norm.gamma", keys)

        other = 0.1 * torch.randn(2, 44100)
        out = tiny(other.unsqueeze(0), active_stem_ids=[GUITAR_STEM_INDEX])
        self.assertEqual(out.shape, (1, 1, 2, 44100))

        progress: list[tuple[int, int]] = []
        guitar, other_no_guitar = separate_guitar_from_other(
            other,
            44100,
            device=torch.device("cpu"),
            chunk_size=22050,
            overlap=2,
            model=tiny,
            on_progress=lambda d, t, _e, _eta: progress.append((d, t)),
        )
        self.assertEqual(guitar.shape, other.shape)
        self.assertEqual(other_no_guitar.shape, other.shape)
        torch.testing.assert_close(guitar + other_no_guitar, other, rtol=1e-5, atol=1e-5)
        self.assertGreaterEqual(len(progress), 2)

        # Cancel event aborts before running
        ev = threading.Event()
        ev.set()
        with self.assertRaises(RuntimeError):
            separate_guitar_from_other(other, 44100, device=torch.device("cpu"), cancel_event=ev, model=tiny)

    def test_resolve_combine_preset_switches_with_other_no_guitar(self) -> None:
        files_4stem = ["vocals.wav", "drums.wav", "bass.wav", "other.wav"]
        req1, desc1 = resolve_combine_preset("guitar_with_vocals", files_4stem)
        self.assertEqual(req1, ["vocals.wav", "drums.wav", "bass.wav"])
        self.assertIn("without other", desc1)

        files_hybrid = [*files_4stem, "guitar.wav", "other_no_guitar.wav"]
        req2, desc2 = resolve_combine_preset("guitar_with_vocals", files_hybrid)
        self.assertEqual(req2, ["vocals.wav", "drums.wav", "bass.wav", "other_no_guitar.wav"])
        self.assertIn("organ/piano/keys", desc2)

        req3, _ = resolve_combine_preset("guitar_without_vocals", files_hybrid)
        self.assertEqual(req3, ["drums.wav", "bass.wav", "other_no_guitar.wav"])

    def test_post_extraction_split_guitar_and_error_safety(self) -> None:
        manager: JobManager = self.app.config["JOB_MANAGER"]
        upload_src = Path(self._tmpdir.name) / "freebird_src.wav"
        _write_mono_48k_pcm16_wav(upload_src, seconds=0.1)
        job = manager.create_job(
            source_type="upload",
            source_label="FreeBird.wav",
            upload_path=str(upload_src),
            model="v1-Large",
            stems=["vocals", "drums", "bass", "other"],
            quality="medium",
            device="cpu",
            dtype="float32",
            dereverb_vocals=False,
            save_source_wav=False,
            output_dir=str(self.out_dir),
        )
        with patch(
            "web.worker.StemSeparator.from_pretrained",
            return_value=_FakeSeparator(["vocals", "drums", "bass", "other"]),
        ):
            manager.run_job_sync(job.id)

        with self.client.post(f"/jobs/{job.id}/split-guitar", data={"auto_guitar_mixes": "1"}) as resp:
            self.assertEqual(resp.status_code, 302)

        def fake_split(other_wav: torch.Tensor, sr: int, **kwargs):
            g = other_wav * 0.4
            return g, other_wav - g

        with patch("web.worker.separate_guitar_from_other", side_effect=fake_split):
            manager.run_guitar_split_sync(job.id, auto_guitar_mixes=True)

        after = manager.get_job(job.id)
        assert after is not None
        self.assertEqual(after.status, "done")
        for expected in (
            "guitar.wav",
            "other_no_guitar.wav",
            "guitar_backing_with_vocals.wav",
            "guitar_backing_without_vocals.wav",
        ):
            self.assertIn(expected, after.output_files)
            self.assertEqual(_read_wav_fmt_header(Path(after.final_folder) / expected), (3, 2, 44100, 32))

        # Error during post-split preserves status=done and all previously extracted stems
        ok, err = manager.enqueue_guitar_split(job.id, auto_guitar_mixes=True)
        self.assertTrue(ok, msg=err)
        with patch("web.worker.separate_guitar_from_other", side_effect=RuntimeError("boom")):
            manager.run_guitar_split_sync(job.id, auto_guitar_mixes=True)
        safe = manager.get_job(job.id)
        assert safe is not None
        self.assertEqual(safe.status, "done")
        self.assertIn("original stems kept", safe.error)
        self.assertIn("vocals.wav", safe.output_files)
        self.assertIn("guitar.wav", safe.output_files)


if __name__ == "__main__":
    unittest.main()

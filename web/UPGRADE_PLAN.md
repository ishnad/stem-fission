# Stem Fission Web UI Upgrade Plan

Status: **Implemented** (verified with unit tests + live restart of `StemFission-Web`)  
Baseline benchmark job: `9581605a0deb` (`v1-Large`, all 4 stems, default `highest` quality, 319.91s YouTube song on RTX 3070 Ti 8 GB)

## Baseline Benchmark Results (`9581605a0deb`)
- **Song:** *In My Dreams - Loudness - Guitar + Bass TABS Lesson* (`319.91s`)
- **Download + FFmpeg normalize:** `19:42:36` → `19:42:41` (`5s`)
- **Model load (first run + weights download):** `19:42:41` → `19:43:24` (`43s`)
- **Separation (`v1-Large`, `highest`, all 4 stems, with ~1.1 GB WDDM VRAM spillover):** `19:43:24` → `20:19:26` (**`36m 02s`**)
- **Output format verified (`ffprobe` on `bass.wav`):** `codec_name=pcm_f32le`, `sample_rate=44100`, `channels=2`, `duration=319.914671` (4 × `107.64 MB` WAV files).

---

## Implemented Upgrades

### 1. Live Chunk-by-Chunk Progress + ETA
- Added `_separate_with_progress` in `web/worker.py` (leaves `stem_fission/` completely untouched).
- Tracks `chunks_done`, `chunks_total`, `progress_pct`, `elapsed_seconds`, and smoothed `eta_seconds`.
- Shows an early-2000s boxy progress bar and `Chunk X/Y (Z%) | Elapsed MM:SS | ETA MM:SS` on `/jobs/<id>` and live stage/progress bar on `/`.
- Also reports `yt-dlp` download percentages during the download phase.

### 2. Cancel Button for Queued & Running Jobs
- Added `POST /jobs/<id>/cancel` (CSRF + Cloudflare Access protected) and `cancelled` (`[CANCELLED]`) status.
- Cancelling a `queued` job marks it cancelled immediately so the worker skips it.
- Cancelling a `running` job signals the per-job `threading.Event`, terminates any active `yt-dlp` or `ffmpeg` subprocess, aborts cleanly between chunks, removes any partial output folder, clears temp files, and releases GPU memory.

### 3. Low-VRAM Mode + `yt-dlp` Remote Challenge Solver Toggle
- Added `low_vram` checkbox on `/` and `low_vram_default` (default `True`) in `/settings`.
  - Offloads inactive encoder/separator networks to CPU and runs super-batches of 4 chunks on GPU.
  - Wraps frame/token-independent `SpectralAttention` and `TransformerBlock.feed_forward` calls to slice into 64-frame chunks (mathematically identical, cuts peak activation VRAM).
- Added `yt_dlp_remote_components` setting (default `True`) to pass `--remote-components ejs:github` when supported by `yt-dlp`, clearing the YouTube JS challenge solver warning seen in `9581605a0deb`.

---

## Next Step
Review `CONTRIBUTING.md`, profile a single 8-second chunk of `v1-Large` on the idle RTX 3070 Ti (`torch.profiler`, peak VRAM, SDPA backend), and decide whether to open an issue / PR upstream on `facebookresearch/stem-fission`.

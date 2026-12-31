"""Flask web application for Stem Fission (early-2000s UI)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import torch
from flask import Flask, Response, g, jsonify, redirect, render_template, request, send_file, url_for

from stem_fission import MODELS, QUALITY
from web.auth import authenticate_request, check_same_origin
from web.config import (
    ALLOWED_COOKIES_BROWSERS,
    CONFIG_PATH,
    JOBS_PATH,
    TMP_DIR,
    AppConfig,
    load_config,
    normalize_team_domain,
    save_config,
    validate_output_dir,
)
from web.worker import (
    COMBINE_PRESETS,
    JobManager,
    format_duration,
    resolve_combine_preset,
    sanitize_folder_name,
    triton_available,
    validate_youtube_url,
)

_ALLOWED_DEVICES = ("auto", "cuda", "cpu")
_ALLOWED_DTYPES = ("auto", "bfloat16", "float32")
_MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512 MB


def _get_gpu_summary() -> str:
    try:
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return f"CUDA available: {name} ({vram_gb:.1f} GB VRAM)"
    except Exception:
        pass
    return "CUDA not available (CPU fallback)"


def create_app(
    *,
    config_path: Path | None = None,
    jobs_path: Path | None = None,
    tmp_dir: Path | None = None,
    start_worker: bool = True,
) -> Flask:
    cfg_path = config_path or CONFIG_PATH
    jb_path = jobs_path or JOBS_PATH
    work_tmp = tmp_dir or TMP_DIR

    app = Flask(
        __name__,
        template_folder=str(Path(__file__).resolve().parent / "templates"),
        static_folder=str(Path(__file__).resolve().parent / "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = _MAX_UPLOAD_BYTES
    app.config["CONFIG_PATH"] = cfg_path
    app.config["TMP_DIR"] = work_tmp
    app.jinja_env.filters["duration"] = format_duration

    manager = JobManager(
        jobs_path=jb_path,
        tmp_dir=work_tmp,
        config_loader=lambda: load_config(cfg_path),
        start_worker=start_worker,
    )
    app.config["JOB_MANAGER"] = manager
    gpu_summary = _get_gpu_summary()
    triton_ok = triton_available()

    model_specs = {
        name: {
            "stems": list(spec.stems),
            "default_quality": spec.default_quality,
        }
        for name, spec in MODELS.items()
    }
    quality_names = list(QUALITY.keys())

    @app.before_request
    def _enforce_auth_and_origin():
        if request.endpoint in ("health", "static"):
            return None
        cfg = load_config(cfg_path)
        g.app_config = cfg
        allowed, user_label, reason = authenticate_request(request, cfg)
        if not allowed:
            return (
                render_template(
                    "forbidden.html",
                    reason=reason,
                    public_hostname=cfg.public_hostname,
                    auth_user="Denied",
                ),
                403,
            )
        g.auth_user = user_label
        if request.method == "POST" and not check_same_origin(request):
            return (
                render_template(
                    "forbidden.html",
                    reason="Cross-origin POST request rejected.",
                    public_hostname=cfg.public_hostname,
                    auth_user=user_label,
                ),
                403,
            )
        return None

    @app.context_processor
    def _inject_common():
        return {
            "auth_user": getattr(g, "auth_user", ""),
            "gpu_summary": gpu_summary,
            "triton_ok": triton_ok,
        }

    @app.get("/health")
    def health():
        return Response("ok\n", status=200, mimetype="text/plain")

    @app.get("/")
    def index():
        cfg: AppConfig = g.app_config
        return render_template(
            "index.html",
            cfg=cfg,
            models=model_specs,
            qualities=quality_names,
            devices=_ALLOWED_DEVICES,
            dtypes=_ALLOWED_DTYPES,
            jobs=manager.list_jobs(),
            combine_presets=COMBINE_PRESETS,
            error="",
            form={},
        )

    def _render_index_error(error: str, status_code: int = 400):
        cfg: AppConfig = g.app_config
        return (
            render_template(
                "index.html",
                cfg=cfg,
                models=model_specs,
                qualities=quality_names,
                devices=_ALLOWED_DEVICES,
                dtypes=_ALLOWED_DTYPES,
                jobs=manager.list_jobs(),
                combine_presets=COMBINE_PRESETS,
                error=error,
                form=request.form,
            ),
            status_code,
        )

    @app.post("/jobs")
    def submit_job():
        cfg: AppConfig = g.app_config
        youtube_url = (request.form.get("youtube_url") or "").strip()
        uploaded = request.files.get("audio_file")
        has_upload = uploaded is not None and bool((uploaded.filename or "").strip())

        if not youtube_url and not has_upload:
            return _render_index_error("Enter a YouTube URL or choose an audio file to upload.")
        if youtube_url and has_upload:
            return _render_index_error("Provide either a YouTube URL or an uploaded file, not both.")

        model = (request.form.get("model") or "v1-Large").strip()
        if model not in MODELS:
            return _render_index_error(f"Unknown model: {model}")

        valid_stems = list(MODELS[model].stems)
        requested_stems = [s for s in request.form.getlist("stems") if s in valid_stems]
        all_raw_stems = request.form.getlist("stems")
        if all_raw_stems and len(requested_stems) != len(all_raw_stems):
            return _render_index_error(f"Invalid stem selected for model {model}. Allowed: {', '.join(valid_stems)}.")
        stems = requested_stems or valid_stems

        quality = (request.form.get("quality") or "").strip()
        if quality and quality not in QUALITY:
            return _render_index_error(f"Invalid quality preset: {quality}")

        device = (request.form.get("device") or "auto").strip()
        if device not in _ALLOWED_DEVICES:
            return _render_index_error(f"Invalid device: {device}")

        dtype = (request.form.get("dtype") or "auto").strip()
        if dtype not in _ALLOWED_DTYPES:
            return _render_index_error(f"Invalid precision: {dtype}")

        output_dir_raw = (request.form.get("output_dir") or cfg.output_dir).strip()
        try:
            resolved_out = validate_output_dir(output_dir_raw)
        except ValueError as exc:
            return _render_index_error(str(exc))

        dereverb_vocals = request.form.get("dereverb_vocals") == "1" and model in ("v1-Large", "v1-Small") and "vocals" in stems
        save_source_wav = request.form.get("save_source_wav") == "1"
        compile_model = request.form.get("compile_model") == "1"
        low_vram = request.form.get("low_vram") == "1"
        split_guitar = request.form.get("split_guitar") == "1" and model in ("v1-Large", "v1-Small")
        selected_presets: list[str] = []
        if model in ("v1-Large", "v1-Small"):
            selected_presets = [p for p in request.form.getlist("combine_presets") if p in COMBINE_PRESETS]
            needed = set(stems)
            if split_guitar:
                needed.add("other")
            if selected_presets:
                for preset_key in selected_presets:
                    needed.update(COMBINE_PRESETS[preset_key]["stems"])
            stems = [s for s in valid_stems if s in needed]

        if youtube_url:
            try:
                youtube_url = validate_youtube_url(youtube_url)
            except ValueError as exc:
                return _render_index_error(str(exc))
            job = manager.create_job(
                source_type="youtube",
                source_label=youtube_url,
                youtube_url=youtube_url,
                model=model,
                stems=stems,
                quality=quality,
                device=device,
                dtype=dtype,
                dereverb_vocals=dereverb_vocals,
                save_source_wav=save_source_wav,
                combine_presets=selected_presets,
                split_guitar=split_guitar,
                output_dir=str(resolved_out),
                weights_dir=cfg.weights_dir,
                cookies_browser=cfg.yt_dlp_cookies_browser,
                compile_model=compile_model,
                low_vram=low_vram,
                remote_components=cfg.yt_dlp_remote_components,
            )
        else:
            assert uploaded is not None
            orig_name = Path(uploaded.filename or "audio.bin").name
            ext = Path(orig_name).suffix[:16]
            if not ext or any(ch not in ".abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789" for ch in ext):
                ext = ".bin"
            import uuid

            job_id = uuid.uuid4().hex[:12]
            job_tmp = work_tmp / job_id
            job_tmp.mkdir(parents=True, exist_ok=True)
            dest = job_tmp / f"upload{ext}"
            uploaded.save(dest)
            job = manager.create_job(
                job_id=job_id,
                source_type="upload",
                source_label=orig_name,
                upload_path=str(dest),
                model=model,
                stems=stems,
                quality=quality,
                device=device,
                dtype=dtype,
                dereverb_vocals=dereverb_vocals,
                save_source_wav=save_source_wav,
                combine_presets=selected_presets,
                split_guitar=split_guitar,
                output_dir=str(resolved_out),
                weights_dir=cfg.weights_dir,
                cookies_browser=cfg.yt_dlp_cookies_browser,
                compile_model=compile_model,
                low_vram=low_vram,
                remote_components=cfg.yt_dlp_remote_components,
            )

        return redirect(url_for("job_detail", job_id=job.id))

    def _build_resolved_presets(output_files: list[str]) -> list[dict]:
        available = set(output_files)
        items: list[dict] = []
        for key, spec in COMBINE_PRESETS.items():
            req_files, desc = resolve_combine_preset(key, available)
            if all(f in available for f in req_files):
                items.append(
                    {
                        "key": key,
                        "label": spec["label"],
                        "description": desc,
                        "filename": spec["filename"],
                    }
                )
        return items

    @app.get("/jobs/<job_id>")
    def job_detail(job_id: str):
        job = manager.get_job(job_id)
        if job is None:
            return Response("Job not found.\n", status=404, mimetype="text/plain")
        return render_template(
            "job.html",
            job=job,
            combine_presets=COMBINE_PRESETS,
            resolved_presets=_build_resolved_presets(job.output_files),
            combine_error="",
        )

    @app.post("/jobs/<job_id>/split-guitar")
    def split_guitar_job(job_id: str):
        job = manager.get_job(job_id)
        if job is None:
            return Response("Job not found.\n", status=404, mimetype="text/plain")
        auto_mixes = request.form.get("auto_guitar_mixes") == "1"
        ok, err = manager.enqueue_guitar_split(job_id, auto_guitar_mixes=auto_mixes)
        if not ok:
            return (
                render_template(
                    "job.html",
                    job=manager.get_job(job_id) or job,
                    combine_presets=COMBINE_PRESETS,
                    resolved_presets=_build_resolved_presets(job.output_files),
                    combine_error=err,
                ),
                400,
            )
        return redirect(url_for("job_detail", job_id=job_id))

    @app.post("/jobs/<job_id>/combine")
    def combine_job(job_id: str):
        job = manager.get_job(job_id)
        if job is None:
            return Response("Job not found.\n", status=404, mimetype="text/plain")

        preset_key = (request.form.get("preset") or "").strip()
        if preset_key:
            spec = COMBINE_PRESETS.get(preset_key)
            if spec is None:
                return (
                    render_template(
                        "job.html",
                        job=job,
                        combine_presets=COMBINE_PRESETS,
                        resolved_presets=_build_resolved_presets(job.output_files),
                        combine_error=f"Unknown preset: {preset_key}",
                    ),
                    400,
                )
            source_files, _ = resolve_combine_preset(preset_key, job.output_files)
            output_name = spec["filename"]
        else:
            source_files = request.form.getlist("source_files")
            output_name = (request.form.get("output_name") or "custom_mix.wav").strip()

        ok, filename, err = manager.combine_job_stems(job_id, source_files, output_name)
        if not ok:
            latest = manager.get_job(job_id) or job
            return (
                render_template(
                    "job.html",
                    job=latest,
                    combine_presets=COMBINE_PRESETS,
                    resolved_presets=_build_resolved_presets(latest.output_files),
                    combine_error=err,
                ),
                400,
            )
        return redirect(url_for("job_detail", job_id=job_id, combined=filename))

    @app.get("/api/jobs")
    def api_jobs():
        return jsonify([job.to_dict() for job in manager.list_jobs()])

    @app.get("/api/jobs/<job_id>")
    def api_job(job_id: str):
        job = manager.get_job(job_id)
        if job is None:
            return jsonify({"error": "Job not found"}), 404
        return jsonify(job.to_dict())

    @app.post("/jobs/<job_id>/cancel")
    def cancel_job(job_id: str):
        ok, err = manager.cancel_job(job_id)
        if not ok:
            status = 404 if err == "Job not found." else 400
            return Response(f"{err}\n", status=status, mimetype="text/plain")
        next_url = (request.form.get("next") or "").strip()
        if next_url.startswith("/") and not next_url.startswith("//"):
            return redirect(next_url)
        return redirect(url_for("job_detail", job_id=job_id))

    @app.post("/jobs/<job_id>/delete")
    def delete_job(job_id: str):
        ok, err = manager.delete_job(job_id)
        if not ok:
            return Response(f"{err}\n", status=400, mimetype="text/plain")
        return redirect(url_for("index"))

    @app.get("/jobs/<job_id>/download/<path:filename>")
    def download_stem(job_id: str, filename: str):
        job = manager.get_job(job_id)
        if job is None or job.status != "done":
            return Response("File not available.\n", status=404, mimetype="text/plain")
        if Path(filename).name != filename or filename not in job.output_files:
            return Response("Forbidden.\n", status=403, mimetype="text/plain")
        folder = Path(job.final_folder).resolve()
        target = (folder / filename).resolve()
        if target.parent != folder or not target.is_file():
            return Response("File not found on disk.\n", status=404, mimetype="text/plain")
        return send_file(target, as_attachment=True, download_name=filename, mimetype="audio/wav")

    @app.get("/jobs/<job_id>/download.zip")
    def download_zip(job_id: str):
        job = manager.get_job(job_id)
        if job is None or job.status != "done" or not job.output_files:
            return Response("Archive not available.\n", status=404, mimetype="text/plain")
        folder = Path(job.final_folder).resolve()
        buffer = io.BytesIO()
        added = 0
        with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_STORED) as zf:
            for filename in job.output_files:
                if Path(filename).name != filename:
                    continue
                target = (folder / filename).resolve()
                if target.parent == folder and target.is_file():
                    zf.write(target, arcname=filename)
                    added += 1
        if added == 0:
            return Response("No output files found on disk.\n", status=404, mimetype="text/plain")
        buffer.seek(0)
        zip_name = f"{sanitize_folder_name(job.title or job.id, fallback=job.id)}.zip"
        return send_file(buffer, as_attachment=True, download_name=zip_name, mimetype="application/zip")

    @app.get("/settings")
    def settings_get():
        return render_template(
            "settings.html",
            cfg=g.app_config,
            browsers=ALLOWED_COOKIES_BROWSERS,
            message="",
            error="",
        )

    @app.post("/settings")
    def settings_post():
        cfg: AppConfig = g.app_config
        output_dir_raw = (request.form.get("output_dir") or "").strip()
        try:
            resolved_out = validate_output_dir(output_dir_raw)
        except ValueError as exc:
            return (
                render_template(
                    "settings.html",
                    cfg=cfg,
                    browsers=ALLOWED_COOKIES_BROWSERS,
                    message="",
                    error=str(exc),
                ),
                400,
            )

        weights_dir_raw = (request.form.get("weights_dir") or "").strip()
        if weights_dir_raw:
            try:
                weights_dir_raw = str(validate_output_dir(weights_dir_raw))
            except ValueError as exc:
                return (
                    render_template(
                        "settings.html",
                        cfg=cfg,
                        browsers=ALLOWED_COOKIES_BROWSERS,
                        message="",
                        error=f"Weights folder invalid: {exc}",
                    ),
                    400,
                )

        browser = (request.form.get("yt_dlp_cookies_browser") or "").strip().lower()
        if browser not in ALLOWED_COOKIES_BROWSERS:
            browser = ""

        updated = AppConfig(
            output_dir=str(resolved_out),
            weights_dir=weights_dir_raw,
            host=cfg.host,
            port=cfg.port,
            public_hostname=(request.form.get("public_hostname") or cfg.public_hostname).strip() or cfg.public_hostname,
            yt_dlp_cookies_browser=browser,
            require_cf_access=request.form.get("require_cf_access") == "1",
            cf_access_team_domain=normalize_team_domain(request.form.get("cf_access_team_domain") or ""),
            cf_access_aud=(request.form.get("cf_access_aud") or "").strip(),
            compile_model_default=request.form.get("compile_model_default") == "1",
            low_vram_default=request.form.get("low_vram_default") == "1",
            split_guitar_default=request.form.get("split_guitar_default") == "1",
            yt_dlp_remote_components=request.form.get("yt_dlp_remote_components") == "1",
        )
        save_config(updated, cfg_path)
        g.app_config = updated
        return render_template(
            "settings.html",
            cfg=updated,
            browsers=ALLOWED_COOKIES_BROWSERS,
            message="Settings saved.",
            error="",
        )

    return app


def main() -> None:
    import waitress

    cfg = load_config()
    app = create_app()
    print(f"Stem Fission Web UI listening on http://{cfg.host}:{cfg.port}")
    print(f"Public hostname (via Cloudflare Tunnel): https://{cfg.public_hostname}")
    print(f"Default output folder: {cfg.output_dir}")
    print("Output format: WAV - Stereo (2 ch), 44100 Hz, 32-bit float")
    waitress.serve(app, host=cfg.host, port=cfg.port, threads=4)


if __name__ == "__main__":
    main()

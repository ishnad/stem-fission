"""Configuration persistence and validation for the Stem Fission web UI."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
CONFIG_PATH = DATA_DIR / "config.json"
JOBS_PATH = DATA_DIR / "jobs.json"
TMP_DIR = DATA_DIR / "tmp"

DEFAULT_OUTPUT_DIR = r"C:\Users\Admin\Desktop\stems"
ALLOWED_COOKIES_BROWSERS = ("", "chrome", "edge", "firefox", "brave", "opera", "vivaldi", "chromium")

_CONFIG_LOCK = threading.Lock()


@dataclass
class AppConfig:
    """User-configurable settings stored in web/data/config.json."""

    output_dir: str = DEFAULT_OUTPUT_DIR
    weights_dir: str = ""
    host: str = "127.0.0.1"
    port: int = 8765
    public_hostname: str = "stems.danish-khalled.com"
    yt_dlp_cookies_browser: str = ""
    require_cf_access: bool = True
    cf_access_team_domain: str = ""
    cf_access_aud: str = ""
    allowed_emails: list[str] = field(default_factory=list)
    compile_model_default: bool = True
    low_vram_default: bool = False
    yt_dlp_remote_components: bool = True


def normalize_team_domain(team_domain: str) -> str:
    """Normalizes a Cloudflare Access team domain to '<team>.cloudflareaccess.com'."""
    value = team_domain.strip()
    if not value:
        return ""
    for prefix in ("https://", "http://"):
        if value.lower().startswith(prefix):
            value = value[len(prefix) :]
    value = value.strip().rstrip("/").split("/", 1)[0].lower()
    if value and "." not in value:
        value = f"{value}.cloudflareaccess.com"
    return value


def validate_output_dir(path_str: str) -> Path:
    """Validates and resolves a configured output directory path."""
    raw = (path_str or "").strip()
    if not raw:
        raise ValueError("Output folder cannot be empty.")
    if "\x00" in raw:
        raise ValueError("Output folder contains invalid characters.")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise ValueError("Output folder must be an absolute path (for example, C:\\Users\\Admin\\Desktop\\stems).")
    return path.resolve()


def parse_allowed_emails(raw: str | list[str]) -> list[str]:
    """Parses comma-, semicolon-, or newline-separated allowed emails."""
    if isinstance(raw, list):
        items = raw
    else:
        normalized = raw.replace(";", "\n").replace(",", "\n")
        items = normalized.splitlines()
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        email = item.strip().lower()
        if email and email not in seen:
            seen.add(email)
            result.append(email)
    return result


def load_config(path: Path | None = None) -> AppConfig:
    """Loads AppConfig from JSON, returning defaults if the file does not exist."""
    target = path or CONFIG_PATH
    with _CONFIG_LOCK:
        if not target.is_file():
            return AppConfig()
        data = json.loads(target.read_text(encoding="utf-8"))
        defaults = asdict(AppConfig())
        merged = {key: data.get(key, default) for key, default in defaults.items()}
        merged["allowed_emails"] = parse_allowed_emails(merged.get("allowed_emails") or [])
        merged["cf_access_team_domain"] = normalize_team_domain(str(merged.get("cf_access_team_domain") or ""))
        merged["yt_dlp_cookies_browser"] = str(merged.get("yt_dlp_cookies_browser") or "").strip().lower()
        if merged["yt_dlp_cookies_browser"] not in ALLOWED_COOKIES_BROWSERS:
            merged["yt_dlp_cookies_browser"] = ""
        try:
            merged["port"] = int(merged.get("port", 8765))
        except (TypeError, ValueError):
            merged["port"] = 8765
        merged["require_cf_access"] = bool(merged.get("require_cf_access", True))
        merged["compile_model_default"] = bool(merged.get("compile_model_default", True))
        merged["low_vram_default"] = bool(merged.get("low_vram_default", False))
        merged["yt_dlp_remote_components"] = bool(merged.get("yt_dlp_remote_components", True))
        return AppConfig(**merged)


def save_config(cfg: AppConfig, path: Path | None = None) -> None:
    """Atomically writes AppConfig to disk."""
    target = path or CONFIG_PATH
    payload = asdict(cfg)
    payload["cf_access_team_domain"] = normalize_team_domain(cfg.cf_access_team_domain)
    payload["allowed_emails"] = parse_allowed_emails(cfg.allowed_emails)
    with _CONFIG_LOCK:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=".config-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
            os.replace(tmp_name, target)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

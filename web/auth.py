"""Cloudflare Access authentication and CSRF origin checks."""

from __future__ import annotations

import threading
from urllib.parse import urlparse

import jwt
from flask import Request

from web.config import AppConfig, normalize_team_domain

_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_JWK_LOCK = threading.Lock()
_JWK_CLIENTS: dict[str, jwt.PyJWKClient] = {}


def _extract_hostname(host_header: str) -> str:
    value = (host_header or "").strip().lower()
    if not value:
        return ""
    if value.startswith("["):
        end = value.find("]")
        return value[1:end] if end != -1 else value
    return value.split(":", 1)[0]


def is_proxied_request(req: Request) -> bool:
    """Returns True when a request appears to arrive via Cloudflare or a reverse proxy."""
    proxy_headers = ("Cf-Ray", "Cf-Connecting-IP", "Cf-Visitor", "X-Forwarded-For")
    if any(req.headers.get(header) for header in proxy_headers):
        return True
    hostname = _extract_hostname(req.host)
    if hostname and hostname not in _LOCAL_HOSTS:
        return True
    remote = (req.remote_addr or "").strip().lower()
    if remote and remote not in _LOCAL_HOSTS:
        return True
    return False


def _get_jwk_client(issuer: str) -> jwt.PyJWKClient:
    jwks_url = f"{issuer}/cdn-cgi/access/certs"
    with _JWK_LOCK:
        client = _JWK_CLIENTS.get(jwks_url)
        if client is None:
            client = jwt.PyJWKClient(jwks_url, cache_keys=True)
            _JWK_CLIENTS[jwks_url] = client
        return client


def verify_cf_access_jwt(token: str, team_domain: str, aud: str) -> dict:
    """Cryptographically verifies a Cloudflare Access RS256 JWT assertion."""
    host = normalize_team_domain(team_domain)
    if not host:
        raise ValueError("Cloudflare Access team domain is empty.")
    issuer = f"https://{host}"
    client = _get_jwk_client(issuer)
    signing_key = client.get_signing_key_from_jwt(token)
    return jwt.decode(
        token,
        signing_key.key,
        algorithms=["RS256"],
        audience=aud.strip(),
        issuer=issuer,
    )


def authenticate_request(req: Request, cfg: AppConfig) -> tuple[bool, str, str]:
    """Authenticates an incoming request.

    Returns ``(allowed, user_label, error_reason)``.
    """
    if not is_proxied_request(req):
        return True, "Local (127.0.0.1)", ""

    email = (req.headers.get("Cf-Access-Authenticated-User-Email") or "").strip()
    token = (req.headers.get("Cf-Access-Jwt-Assertion") or "").strip()

    if not cfg.require_cf_access:
        return True, email or "Proxied (Access check disabled)", ""

    if not token or not email:
        return (
            False,
            "",
            "Missing Cloudflare Access headers (Cf-Access-Jwt-Assertion / Cf-Access-Authenticated-User-Email). "
            "Protect this hostname with a Cloudflare Zero Trust Access policy.",
        )

    team_domain = normalize_team_domain(cfg.cf_access_team_domain)
    aud = cfg.cf_access_aud.strip()
    if team_domain and aud:
        try:
            claims = verify_cf_access_jwt(token, team_domain, aud)
        except Exception as exc:
            return False, "", f"Cloudflare Access token verification failed: {exc}"
        jwt_email = str(claims.get("email") or "").strip()
        if jwt_email and jwt_email.lower() != email.lower():
            return False, "", "Cloudflare Access token email does not match authenticated header."

    if cfg.allowed_emails:
        allowed_set = {addr.strip().lower() for addr in cfg.allowed_emails if addr.strip()}
        if email.lower() not in allowed_set:
            return False, "", f"User '{email}' is not in the configured allowed emails list."

    return True, email, ""


def check_same_origin(req: Request) -> bool:
    """Rejects cross-site POST requests when Origin or Referer is supplied."""
    host = (req.host or "").strip().lower()
    if not host:
        return True

    origin = (req.headers.get("Origin") or "").strip()
    if origin:
        if origin.lower() == "null":
            return False
        return urlparse(origin).netloc.lower() == host

    referer = (req.headers.get("Referer") or "").strip()
    if referer:
        return urlparse(referer).netloc.lower() == host

    return True

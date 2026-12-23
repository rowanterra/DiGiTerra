"""Deployment profile, identity, CSRF, and request rate.

The same code serves two deployments with opposite assumptions. On a desktop the
only user is the person at the keyboard, and a login screen would be an obstacle
with nothing behind it. On a shared or EDX installation every request arrives from
somewhere unproven. Rather than leave that difference to a handful of separate
variables that an operator has to get right one at a time, DIGITERRA_PROFILE picks
a set:

    desktop (default)  no identity, no CSRF token, no rate limit.
    server             identity required, CSRF required, rate limits on.

Any single control can still be set on its own, which is what a pilot needs while
its proxy is being arranged.

Identity here is delegation, not a login system. EDX and comparable environments
terminate single sign-on at a reverse proxy and pass the result in a header, so
this module trusts a named header only when the request arrives from a listed
proxy address, and offers a shared secret for a deployment that has no such proxy
yet. Neither is a substitute for an account system with its own sessions, and the
security review says so.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import os
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from flask import g, jsonify, request

logger = logging.getLogger(__name__)

CSRF_COOKIE_NAME = "digiterra_csrf"
CSRF_HEADER_NAME = "X-DiGiTerra-CSRF"
IDENTITY_ATTR = "identity"

# Methods that change something. A GET may be expensive, which the rate limit
# covers, but it is not what a cross-site form can abuse.
UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

# Paths that answer before a session can hold a token, and the static files.
CSRF_EXEMPT_PATHS = {"/health"}

# Sent with every response. The pages still use inline scripts and onclick
# attributes, so script-src keeps 'unsafe-inline'; the policy blocks scripts,
# styles, frames, and connections from any other origin, and framing by another
# site. Images and downloads use data: and blob: URLs built in the page.
#
# The desktop profile also allows 'unsafe-eval'. pywebview builds
# window.pywebview.api with new Function, so without it the Save dialog
# (DesktopApi.save_file) never exists in the desktop window. The server profile
# keeps eval blocked.
_CSP_DIRECTIVES = [
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'self'",
]
CONTENT_SECURITY_POLICY = "; ".join(_CSP_DIRECTIVES)
DESKTOP_CONTENT_SECURITY_POLICY = "; ".join(
    "script-src 'self' 'unsafe-inline' 'unsafe-eval'" if d.startswith("script-src") else d for d in _CSP_DIRECTIVES
)
SECURITY_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "SAMEORIGIN",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


def content_security_policy() -> str:
    """The policy for the active profile."""
    return CONTENT_SECURITY_POLICY if is_server_profile() else DESKTOP_CONTENT_SECURITY_POLICY


def _url_prefix() -> str:
    raw = os.environ.get("URL_PREFIX", "").strip().strip("/")
    return f"/{raw}" if raw else ""


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def profile() -> str:
    value = os.environ.get("DIGITERRA_PROFILE", "").strip().lower() or "desktop"
    if value not in {"desktop", "server"}:
        # A misspelled profile is refused. A silent fall back to desktop would
        # start a server without authentication, CSRF checks, or rate limits.
        raise ValueError(f"DIGITERRA_PROFILE is '{value}'. The accepted values are 'desktop' and 'server'.")
    return value


def is_server_profile() -> bool:
    return profile() == "server"


def auth_required() -> bool:
    return _flag("DIGITERRA_REQUIRE_AUTH", is_server_profile())


def csrf_required() -> bool:
    return _flag("DIGITERRA_REQUIRE_CSRF", is_server_profile())


def rate_limit_enabled() -> bool:
    return _flag("DIGITERRA_RATE_LIMIT", is_server_profile())


def identity_header() -> str:
    return os.environ.get("DIGITERRA_AUTH_HEADER", "X-Forwarded-User").strip()


def _trusted_proxies() -> list:
    raw = os.environ.get("DIGITERRA_TRUSTED_PROXIES", "").strip()
    nets = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            nets.append(ipaddress.ip_network(part, strict=False))
        except ValueError:
            logger.warning("Ignoring unreadable entry in DIGITERRA_TRUSTED_PROXIES: %s", part)
    return nets


def _from_trusted_proxy() -> bool:
    """True when the immediate peer is one of the listed proxy addresses.

    A header can be set by anyone who can reach the port, so it is read only when
    the connection itself comes from an address the operator named.
    """
    nets = _trusted_proxies()
    if not nets:
        return False
    peer = request.remote_addr or ""
    try:
        addr = ipaddress.ip_address(peer)
    except ValueError:
        return False
    return any(addr in net for net in nets)


def resolve_identity() -> str | None:
    """The user this request belongs to, or None when it cannot be established."""
    if not auth_required():
        return "local"
    header = identity_header()
    if header and _from_trusted_proxy():
        value = (request.headers.get(header) or "").strip()
        if value:
            return value[:200]
    secret = os.environ.get("DIGITERRA_SHARED_SECRET", "").strip()
    if secret:
        offered = (request.headers.get("X-DiGiTerra-Token") or "").strip()
        if offered and hmac.compare_digest(offered, secret):
            return "shared-secret"
    return None


# ---------------------------------------------------------------------------
# The server key signs the session cookie and the CSRF token, so a value that the
# client made up is refused. DIGITERRA_SESSION_KEY sets the key; otherwise the key
# is 32 random bytes in a file with owner-only permissions, written at first use.
SESSION_KEY_FILE_NAME = "session_signing.key"
_key_lock = threading.Lock()
_key_cache: dict[str, bytes] = {}


def _session_key_file() -> Path:
    from python_scripts import config

    return Path(config.APP_SUPPORT_DIR) / SESSION_KEY_FILE_NAME


def server_key() -> bytes:
    env = os.environ.get("DIGITERRA_SESSION_KEY", "").strip()
    if env:
        return env.encode("utf-8")
    path = _session_key_file()
    with _key_lock:
        cached = _key_cache.get(str(path))
        if cached:
            return cached
        key = b""
        try:
            if path.is_file():
                key = path.read_text(encoding="utf-8").strip().encode("utf-8")
            if not key:
                path.parent.mkdir(parents=True, exist_ok=True)
                key = secrets.token_hex(32).encode("utf-8")
                path.write_text(key.decode("utf-8"), encoding="utf-8")
                try:
                    os.chmod(path, 0o600)
                except OSError:
                    pass
        except OSError as e:
            # Without a file the key lasts for this process; sessions end at a restart.
            logger.warning("Session signing key file unavailable: %s", e)
            key = key or secrets.token_hex(32).encode("utf-8")
        _key_cache[str(path)] = key
        return key


def _mac(*parts: str) -> str:
    message = "\x1f".join(parts).encode("utf-8")
    return hmac.new(server_key(), message, hashlib.sha256).hexdigest()[:32]


def sign_session(session_id: str, identity: str) -> str:
    """The cookie value for a session of this user: the id and a signature over both.

    The signature covers the identity, so one user's cookie is refused for another
    user, and an id that the server did not issue has no valid signature.
    """
    return f"{session_id}.{_mac('session', session_id, identity)}"


def read_signed_session(value: str | None, identity: str | None) -> str | None:
    """The session id of a signed cookie that belongs to `identity`, otherwise None."""
    if not value or identity is None or "." not in value:
        return None
    session_id, _, signature = value.partition(".")
    if not hmac.compare_digest(signature, _mac("session", session_id, identity)):
        return None
    return session_id


# ---------------------------------------------------------------------------
# CSRF. The token is a cookie the browser returns and a header the page sends;
# a cross-site form can cause the cookie to be sent but cannot read it to set the
# header. The cookie is therefore readable by script on purpose. The token is a
# signature over the session id, so a cookie and header that someone else chose
# do not pass, and a token of one session does not pass for another.
def issue_csrf_token(session_id: str | None = None) -> str:
    session_id = session_id if session_id is not None else (getattr(g, "session_id", "") or "")
    return _mac("csrf", session_id)


def csrf_token_valid() -> bool:
    sent = request.headers.get(CSRF_HEADER_NAME, "") or (request.form.get("csrf_token") or "")
    return bool(sent) and hmac.compare_digest(sent, issue_csrf_token())


# ---------------------------------------------------------------------------
# Host and Origin. A page on another site can send a request to a local port, and
# a DNS-rebinding page can do so under its own host name. The desktop profile
# therefore answers only to a loopback host name. A server lists its host names
# in DIGITERRA_ALLOWED_HOSTS, which also fixes the host of a redirect.
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def allowed_hosts() -> tuple[str, ...]:
    """Host names this deployment answers to. An empty tuple means no check."""
    raw = os.environ.get("DIGITERRA_ALLOWED_HOSTS", "").strip()
    if raw:
        names = tuple(part.strip().lower() for part in raw.split(",") if part.strip())
        return () if "*" in names else names
    return () if is_server_profile() else LOOPBACK_HOSTS


def _host_name(netloc: str) -> str:
    """The host of host:port, lower case, without the brackets of an IPv6 address."""
    try:
        return (urlsplit(f"//{netloc}").hostname or "").lower()
    except ValueError:
        return ""


def _host_in(name: str, names: tuple[str, ...]) -> bool:
    return any(name == n or (n.startswith(".") and name.endswith(n)) for n in names)


def host_allowed() -> bool:
    names = allowed_hosts()
    return not names or _host_in(_host_name(request.host or ""), names)


def origin_allowed() -> bool:
    """False for a write whose Origin header names another site."""
    origin = request.headers.get("Origin")
    if origin is None:
        return True
    try:
        netloc = urlsplit(origin).netloc.lower()
    except ValueError:
        return False
    if not netloc:
        return False
    if netloc == (request.host or "").lower():
        return True
    # A proxy can replace the Host header with the name of the upstream.
    if _from_trusted_proxy() and netloc == (request.headers.get("X-Forwarded-Host") or "").strip().lower():
        return True
    names = allowed_hosts()
    return bool(os.environ.get("DIGITERRA_ALLOWED_HOSTS", "").strip()) and _host_in(_host_name(netloc), names)


# ---------------------------------------------------------------------------
# Rate limiting. A token bucket per client, in this process, which is the same
# place the session state lives; a deployment behind more than one process needs a
# shared store, and the security review says so.
_lock = threading.Lock()
_buckets: dict[str, tuple[float, float]] = {}


def _limits() -> tuple[float, float]:
    """Requests per minute and burst size."""
    per_minute = float(os.environ.get("DIGITERRA_RATE_PER_MINUTE", "120") or 120)
    burst = float(os.environ.get("DIGITERRA_RATE_BURST", "40") or 40)
    return per_minute, burst


def _client_address() -> str:
    """The address the rate limit counts.

    Behind a listed proxy every connection has the proxy's address, so the last
    entry of X-Forwarded-For, which that proxy wrote, is the client. From any
    other peer the header is ignored, because the sender can write anything there.
    """
    if _from_trusted_proxy():
        forwarded = [part.strip() for part in (request.headers.get("X-Forwarded-For") or "").split(",")]
        if forwarded and forwarded[-1]:
            return forwarded[-1][:64]
    return request.remote_addr or "unknown"


def _client_key() -> str:
    ident = getattr(g, IDENTITY_ATTR, None)
    if ident and ident not in {"local", "shared-secret"}:
        return f"user:{ident}"
    return f"addr:{_client_address()}"


def rate_allow(key: str | None = None, cost: float = 1.0) -> bool:
    """Take `cost` tokens from this client's bucket, or refuse."""
    if not rate_limit_enabled():
        return True
    per_minute, burst = _limits()
    if per_minute <= 0:
        return True
    key = key or _client_key()
    now = time.monotonic()
    with _lock:
        tokens, last = _buckets.get(key, (burst, now))
        tokens = min(burst, tokens + (now - last) * (per_minute / 60.0))
        if tokens < cost:
            _buckets[key] = (tokens, now)
            return False
        _buckets[key] = (tokens - cost, now)
        # The map is bounded so a stream of addresses cannot grow it without end.
        if len(_buckets) > 4096:
            cutoff = now - 3600
            for k, (_, seen) in list(_buckets.items()):
                if seen < cutoff:
                    del _buckets[k]
        return True


def reset_rate_state() -> None:
    with _lock:
        _buckets.clear()


# ---------------------------------------------------------------------------
def install(app) -> None:
    """Attach the profile's controls to the application."""

    def health():  # noqa: ANN202 - Flask view
        """Liveness and readiness answer for a container probe; needs no identity."""
        return jsonify({"status": "ok"})

    app.add_url_rule("/health", "health", health)
    prefix = _url_prefix()
    if prefix:
        app.add_url_rule(f"{prefix}/health", "prefixed_health", health)

    @app.before_request
    def _security_gate():  # noqa: ANN202 - Flask hook
        path = request.path or "/"
        if prefix and path.startswith(prefix + "/"):
            path = path[len(prefix) :]
        if path in CSRF_EXEMPT_PATHS:
            return None
        if not host_allowed():
            return jsonify({"error": "This host name is not served by this installation."}), 400
        if path.startswith("/static/"):
            return None

        identity = resolve_identity()
        setattr(g, IDENTITY_ATTR, identity)
        if identity is None:
            return jsonify({"error": "This deployment requires an authenticated request."}), 401

        # A run costs far more than a page view, so it takes more of the bucket.
        cost = 10.0 if path.rstrip("/") in {"/process", "/predict", "/upload", "/join/apply"} else 1.0
        # The check of a join reads a file as an upload does, and the page sends one
        # for each change of a matching column.
        if path.rstrip("/") == "/join/check":
            cost = 4.0
        if not rate_allow(cost=cost):
            return jsonify({"error": "Too many requests. Wait a moment and try again."}), 429

        if request.method in UNSAFE_METHODS and not origin_allowed():
            return jsonify({"error": "The request comes from another site and was refused."}), 403
        if csrf_required() and request.method in UNSAFE_METHODS and not csrf_token_valid():
            return jsonify({"error": "Missing or stale CSRF token. Reload the page and try again."}), 403
        return None

    @app.after_request
    def _security_headers(response):  # noqa: ANN202 - Flask hook
        for name, value in SECURITY_HEADERS.items():
            if name == "Content-Security-Policy":
                value = content_security_policy()
            response.headers.setdefault(name, value)
        return response

    @app.after_request
    def _issue_csrf_cookie(response):  # noqa: ANN202 - Flask hook
        # A request that was refused for want of an identity has no session to bind to.
        if getattr(g, IDENTITY_ATTR, "local") is None or not getattr(g, "session_id", None):
            return response
        token = issue_csrf_token()
        from core.state import cookie_suffix

        name = CSRF_COOKIE_NAME + cookie_suffix()
        if request.cookies.get(name) != token:
            secure = request.is_secure or _flag("DIGITERRA_COOKIE_SECURE", False)
            # Readable by script by design: the page must echo it in a header.
            response.set_cookie(name, token, httponly=False, samesite="Lax", secure=secure)
        return response

    if is_server_profile() and not allowed_hosts():
        logger.warning(
            "DIGITERRA_ALLOWED_HOSTS is not set. The server answers to every Host header, "
            "and a redirect takes its host from that header."
        )
    logger.info(
        "Security profile %s: auth=%s csrf=%s rate_limit=%s",
        profile(),
        auth_required(),
        csrf_required(),
        rate_limit_enabled(),
    )

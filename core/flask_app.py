# DiGiTerra Flask app. Routes in routes/; session state in core.state. See docs/CONFIGURATION.md.

import logging
import os
import re
import uuid
from pathlib import Path

from flask import Flask, g, jsonify, request, send_from_directory
from werkzeug.exceptions import BadRequest

from core.memory_areas import keep_few_memory_areas
from python_scripts import config

# Before the first thread of a run or a request.
keep_few_memory_areas()

BASE_DIR = config.BASE_DIR
APP_SUPPORT_DIR = config.APP_SUPPORT_DIR
UPLOAD_DIR = config.UPLOAD_DIR
LOG_DIR = config.LOG_DIR
URL_PREFIX = config.URL_PREFIX

_user_vis_path = Path(os.environ.get("DIGITERRA_OUTPUT_DIR", str(APP_SUPPORT_DIR / "user_visualizations")))
os.environ.setdefault("DIGITERRA_OUTPUT_DIR", str(_user_vis_path))
_user_vis_path.mkdir(parents=True, exist_ok=True)
config.update_vis_dir(_user_vis_path)


def _configure_logging():
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    from core.helpers import make_console_streams_tolerant

    make_console_streams_tolerant()
    logging.basicConfig(level=level, format=fmt, datefmt="%Y-%m-%d %H:%M:%S", force=True)
    # SHAP KernelExplainer logs very chatty INFO (num_full_subsets, phi, weights) on every explain call.
    logging.getLogger("shap").setLevel(logging.WARNING)
    root = logging.getLogger()
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        from datetime import datetime

        log_file = LOG_DIR / f"digiterra_{datetime.now().strftime('%Y-%m-%d')}.log"
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S"))
        root.addHandler(fh)
    except OSError:
        pass
    return logging.getLogger(__name__)


logger = _configure_logging()

from core import jobs  # noqa: E402  logging must be configured before the routes import
from core.constants import DEFAULT_MAX_UPLOAD_MB, HTTP_BAD_REQUEST  # noqa: E402  logging must be configured first
from core.errors import register_error_handlers  # noqa: E402  logging must be configured before the routes import
from core.json_text import JsonOfThePage  # noqa: E402  logging must be configured before the routes import
from core.security import (  # noqa: E402
    auth_required,
    is_server_profile,
    read_signed_session,
    resolve_identity,
    sign_session,
)
from core.security import install as install_security  # noqa: E402  logging is configured above
from core.state import flush as state_flush  # noqa: E402  logging is configured above
from core.state import session_cookie_name  # noqa: E402  logging must be configured before the routes import
from python_scripts.preprocessing.progress_tracker import (  # noqa: E402  logging is configured above
    active_owner_sessions,
)  # noqa: E402  logging must be configured before the routes import
from routes import register_blueprints  # noqa: E402  logging must be configured before the routes import

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
app.json = JsonOfThePage(app)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
# Reject an oversized body before it is read into memory or written to disk.
_max_mb = float(os.environ.get("DIGITERRA_MAX_UPLOAD_MB", "0") or 0)
app.config["MAX_CONTENT_LENGTH"] = int((_max_mb if _max_mb > 0 else DEFAULT_MAX_UPLOAD_MB) * 1024 * 1024)

# Session ids this app issues are 32 hex characters.
_VALID_SESSION_ID = re.compile(r"[0-9a-f]{32}")


_JSON_OBJECT_MESSAGE = "The request body is not a JSON object. Reload the page, then send the request again."


@app.before_request
def _json_body_is_an_object():
    """Answer 400 for a JSON body that is a list, text, a number, true, NaN, or nested too deeply.

    Each route reads its values with body.get, so such a body raised an error inside the
    route and the answer was 500 (2026-12-24).
    """
    if request.method not in ("POST", "PUT", "PATCH") or not request.is_json:
        return None
    if not request.get_data(cache=True).strip():
        return None
    try:
        body = request.get_json(silent=False)
    except (RecursionError, BadRequest):
        return jsonify({"error": _JSON_OBJECT_MESSAGE}), HTTP_BAD_REQUEST
    if not isinstance(body, dict):
        return jsonify({"error": _JSON_OBJECT_MESSAGE}), HTTP_BAD_REQUEST
    return None


@app.before_request
def _ensure_session_cookie():
    existing = request.cookies.get(session_cookie_name())
    g.session_identity = None
    if auth_required():
        # Where an identity is required, the cookie is the id and a signature over
        # the id and the user. A value the client made up, or another user's cookie,
        # has no valid signature and is replaced by a new session.
        g.session_identity = resolve_identity()
        existing = read_signed_session(existing, g.session_identity)
    if existing and _VALID_SESSION_ID.fullmatch(existing):
        g.session_id = existing
        g.new_session_id = None
    else:
        # A cookie that is not 32 lowercase hexadecimal characters is replaced, so a
        # crafted value cannot name a path outside the session storage or output directory.
        new_id = uuid.uuid4().hex
        g.session_id = new_id
        g.new_session_id = new_id
        # A new session is the moment to drop directories nobody will return to.
        config.sweep_stale_outputs()
    # Generated files go to this session's own directory.
    g.vis_scope_token = config.set_session_scope(g.session_id)


@app.teardown_request
def _clear_session_scope(exc=None):
    token = getattr(g, "vis_scope_token", None)
    if token is not None:
        config.reset_session_scope(token)
    # A change made while answering this request becomes visible to other
    # processes here rather than on every key that was set.
    sid = getattr(g, "session_id", None)
    if sid:
        try:
            state_flush(sid)
        except Exception:  # a failed write must not fail the response
            pass


@app.after_request
def _set_session_cookie(response):
    new_id = getattr(g, "new_session_id", None)
    # A request refused for want of an identity gets no session cookie.
    if new_id and auth_required() and getattr(g, "session_identity", None) is None:
        return response
    if new_id:
        if auth_required():
            new_id = sign_session(new_id, g.session_identity)
        secure = request.is_secure or os.environ.get("DIGITERRA_COOKIE_SECURE", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        response.set_cookie(session_cookie_name(), new_id, httponly=True, samesite="Lax", secure=secure)
    return response


_access_log = logging.getLogger("digiterra.access")


def access_line(remote, identity, method, path, status, length) -> str:
    """One access line. The query string is left out, and control characters are removed."""

    def clean(value):
        text = "-" if value in (None, "") else str(value)
        return "".join(ch for ch in text if ch.isprintable() and ch != '"')[:200]

    return f'{clean(remote)} {clean(identity)} "{clean(method)} {clean(path)}" {status} {clean(length)}'


@app.after_request
def _write_access_line(response):
    # waitress writes no access log, so the server profile writes the line here.
    # DIGITERRA_ACCESS_LOG=0 turns the line off, for a proxy that keeps the access log.
    if is_server_profile() and os.environ.get("DIGITERRA_ACCESS_LOG", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }:
        _access_log.info(
            access_line(
                request.remote_addr,
                getattr(g, "session_identity", None),
                request.method,
                request.path,
                response.status_code,
                response.calculate_content_length(),
            )
        )
    return response


# The sweep skips a session with a run in flight, and runs on a timer as well as
# when a new session cookie is issued.
config.set_active_session_provider(lambda: active_owner_sessions() | jobs.active_sessions())
config.start_sweep_timer()

# The profile's controls run before the blueprints see a request.
install_security(app)
register_blueprints(app)
register_error_handlers(app)

if URL_PREFIX:

    @app.route(f"{URL_PREFIX}/static/<path:filename>")
    def prefixed_static(filename):
        return send_from_directory(app.static_folder, filename)


def create_app():
    return app


def run_app(host=None, port=None, debug=False):
    host = host or os.environ.get("DIGITERRA_HOST", "127.0.0.1")
    port = port or int(os.environ.get("DIGITERRA_PORT", "5000"))
    try:
        app.run(host=host, port=port, debug=debug)
    finally:
        from python_scripts.preprocessing import search_workers

        search_workers.close()

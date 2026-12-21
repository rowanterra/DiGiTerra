"""Shared configuration and paths for DiGiTerra.

Single source of truth for BASE_DIR, APP_SUPPORT_DIR, UPLOAD_DIR, LOG_DIR, VIS_DIR, and URL_PREFIX.
"""

import os
import platform
import re
import shutil
import threading
import time
import uuid
from contextvars import ContextVar
from pathlib import Path

# Repo root (parent of python_scripts/)
BASE_DIR = Path(os.environ.get("DIGITERRA_BASE_DIR", Path(__file__).resolve().parent.parent))

# Platform-specific app support and log directories
if platform.system() == "Windows":
    _default_app_support = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "DiGiTerra"
    LOG_DIR = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / "DiGiTerra" / "Logs"
elif platform.system() == "Linux":
    xdg_data_home = os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")
    xdg_cache_home = os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")
    _default_app_support = Path(xdg_data_home) / "DiGiTerra"
    LOG_DIR = Path(xdg_cache_home) / "DiGiTerra" / "logs"
else:
    _default_app_support = Path.home() / "Library" / "Application Support" / "DiGiTerra"
    LOG_DIR = Path.home() / "Library" / "Logs" / "DiGiTerra"

APP_SUPPORT_DIR = Path(os.environ.get("DIGITERRA_APP_SUPPORT_DIR", str(_default_app_support)))
UPLOAD_DIR = APP_SUPPORT_DIR / "uploads"

# URL prefix for deployment (e.g. /digiterra). Set env URL_PREFIX=digiterra.
_url_prefix_raw = os.environ.get("URL_PREFIX", "").strip().strip("/")
URL_PREFIX = ("/" + _url_prefix_raw) if _url_prefix_raw else ""

# Output directory for visualizations and generated files (plots, PDFs, predictions).
# app.py calls update_vis_dir() at startup to set the base to APP_SUPPORT_DIR /
# "user_visualizations" or DIGITERRA_OUTPUT_DIR.
#
# Generated files carry fixed names (predictions.csv, correlation_pearson.png,
# model_performance.xlsx). Writing them all into one directory means the second
# person to run a model overwrites the first person's outputs, and the download
# routes hand back whichever file is current. Each session therefore gets its own
# subdirectory, selected through a context variable that the request handler and
# the training thread both set.
_VIS_BASE = Path(os.environ.get("DIGITERRA_OUTPUT_DIR", str(APP_SUPPORT_DIR / "user_visualizations")))

_session_scope: ContextVar = ContextVar("digiterra_vis_scope", default=None)


def _scope_slug(session_id) -> str:
    """A filesystem-safe directory name for a session id."""
    text = str(session_id or "")
    safe = "".join(ch for ch in text if ch.isalnum() or ch in "-_")[:64]
    return safe or "default"


def set_session_scope(session_id):
    """Point generated-file paths at this session's own directory."""
    return _session_scope.set(_scope_slug(session_id))


def reset_session_scope(token):
    """Undo a set_session_scope call.

    A streamed response keeps its request context alive, and Flask runs the
    teardown once more when the stream closes, so the token can arrive here a
    second time (RuntimeError) or from another context (ValueError). Either way
    the scope is cleared.
    """
    try:
        _session_scope.reset(token)
    except (ValueError, RuntimeError):
        _session_scope.set(None)


# A run writes its files into a staging folder inside the session folder. The files
# move into the session folder when the run commits. A run that is stopped or that
# fails removes its staging folder, so the files of the earlier run stay as they were.
STAGING_PREFIX = ".run_"
STALE_STAGING_SECONDS = 24 * 3600

_staging_scope: ContextVar = ContextVar("digiterra_vis_staging", default=None)


def begin_output_staging():
    """Send the files that this thread writes into a new staging folder."""
    session_dir = VIS_DIR.session_dir()
    cutoff = time.time() - STALE_STAGING_SECONDS
    for old in session_dir.glob(STAGING_PREFIX + "*"):
        # A staging folder this old belongs to a process that ended before its run did.
        try:
            if old.is_dir() and old.stat().st_mtime < cutoff:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass
    name = STAGING_PREFIX + uuid.uuid4().hex[:12]
    (session_dir / name).mkdir(parents=True, exist_ok=True)
    _staging_scope.set(name)
    return name


def commit_output_staging() -> int:
    """Move the staged files into the session folder. Returns the number of files moved."""
    name = _staging_scope.get()
    if name is None:
        return 0
    _staging_scope.set(None)
    session_dir = VIS_DIR.session_dir()
    staging = session_dir / name
    moved = 0
    if staging.is_dir():
        for source in sorted(staging.rglob("*")):
            if not source.is_file():
                continue
            target = session_dir / source.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, target)
            moved += 1
        shutil.rmtree(staging, ignore_errors=True)
    return moved


def discard_output_staging() -> None:
    """Remove the staging folder of this thread with the files in it."""
    name = _staging_scope.get()
    if name is None:
        return
    _staging_scope.set(None)
    shutil.rmtree(VIS_DIR.session_dir() / name, ignore_errors=True)


# The session whose output folder was used last. The desktop window has one
# session, and its Save dialog reads files from the folder of that session alone.
_LAST_SCOPE = None


def last_session_scope():
    """The session id of the output folder that was used last, or None."""
    return _LAST_SCOPE


class _ScopedVisDir:
    """A directory that resolves to the current session's subdirectory.

    Modules bind this object once at import (``from config import VIS_DIR``) and
    build paths from it with ``/``. Resolution happens per use, so one imported
    name serves every session without a global reassignment.
    """

    __slots__ = ("_base",)

    def __init__(self, base: Path):
        self._base = Path(base)

    @property
    def base(self) -> Path:
        return self._base

    def _rebase(self, base: Path):
        self._base = Path(base)

    def session_dir(self) -> Path:
        """The folder of the session, without the staging folder of a run."""
        scope = _session_scope.get()
        path = self._base if scope is None else self._base / scope
        path.mkdir(parents=True, exist_ok=True)
        if scope is not None:
            touch_session_dir(path)
            global _LAST_SCOPE
            _LAST_SCOPE = scope
        return path

    def current(self) -> Path:
        path = self.session_dir()
        staging = _staging_scope.get()
        if staging is not None:
            path = path / staging
            path.mkdir(parents=True, exist_ok=True)
        return path

    def __truediv__(self, other) -> Path:
        return self.current() / other

    def joinpath(self, *parts) -> Path:
        return self.current().joinpath(*parts)

    def mkdir(self, *args, **kwargs):
        return self.current().mkdir(*args, **kwargs)

    def glob(self, pattern):
        return self.current().glob(pattern)

    def iterdir(self):
        return self.current().iterdir()

    def resolve(self) -> Path:
        return self.current().resolve()

    def exists(self) -> bool:
        return self.current().exists()

    def is_dir(self) -> bool:
        return self.current().is_dir()

    @property
    def name(self) -> str:
        return self.current().name

    @property
    def parent(self) -> Path:
        return self.current().parent

    def __fspath__(self) -> str:
        return str(self.current())

    def __str__(self) -> str:
        return str(self.current())

    def __repr__(self) -> str:
        return f"_ScopedVisDir({self._base!r})"

    def __eq__(self, other):
        if isinstance(other, _ScopedVisDir):
            return self._base == other._base
        if isinstance(other, (str, Path)):
            return self.current() == Path(other)
        return NotImplemented

    def __hash__(self):
        return hash(self.current())


VIS_DIR = _ScopedVisDir(_VIS_BASE)
_VIS_BASE.mkdir(parents=True, exist_ok=True)


# Stale-directory sweep. Session output directories and upload leftovers are
# never removed by the session that made them, so a long-running server fills
# its disk. Removal is limited to session directories (32 hex characters) whose
# last use is older than the age limit and whose session has no run in flight.
STALE_SESSION_HOURS = float(os.environ.get("DIGITERRA_STALE_SESSION_HOURS", "24") or 0)
_SWEEP_INTERVAL_SECONDS = 600.0
_last_sweep = [0.0]
_SESSION_DIR_NAME = re.compile(r"[0-9a-f]{32}")

# A run longer than the age limit would otherwise have its output directory
# removed by an unrelated visitor's sweep. The application registers a callable
# that names the sessions with work in flight; those are never removed.
_active_session_provider: list = [None]
# Directories are touched as they are used, throttled so the syscall does not
# run on every path lookup during a plot.
_TOUCH_INTERVAL_SECONDS = 60.0
_last_touch: dict = {}


def set_active_session_provider(provider) -> None:
    """Register a callable returning the session ids that must not be swept."""
    _active_session_provider[0] = provider


def _protected_sessions() -> set:
    provider = _active_session_provider[0]
    if provider is None:
        return set()
    try:
        return {str(s) for s in provider()}
    except Exception:
        # A sweep must never remove a directory because the provider failed.
        return {"*"}


def touch_session_dir(path: Path, now: float | None = None) -> None:
    """Mark a session directory as in use so the sweep leaves it alone."""
    now = time.time() if now is None else now
    key = str(path)
    if now - _last_touch.get(key, 0.0) < _TOUCH_INTERVAL_SECONDS:
        return
    _last_touch[key] = now
    try:
        os.utime(path, (now, now))
    except OSError:
        pass


def sweep_stale_outputs(now: float | None = None, force: bool = False) -> int:
    """Remove session output directories and stray uploads older than the age limit.

    A session with a run in flight is skipped whatever its age. Returns the number
    of entries removed. A zero age limit disables the sweep.
    """
    if STALE_SESSION_HOURS <= 0:
        return 0
    now = time.time() if now is None else now
    if not force and now - _last_sweep[0] < _SWEEP_INTERVAL_SECONDS:
        return 0
    _last_sweep[0] = now
    cutoff = now - STALE_SESSION_HOURS * 3600
    protected = _protected_sessions()
    if "*" in protected:
        return 0
    removed = 0
    try:
        for child in _VIS_BASE.iterdir():
            if not (child.is_dir() and _SESSION_DIR_NAME.fullmatch(child.name)):
                continue
            if child.name in protected or child.stat().st_mtime >= cutoff:
                continue
            shutil.rmtree(child, ignore_errors=True)
            _last_touch.pop(str(child), None)
            removed += 1
    except OSError:
        pass
    try:
        for child in UPLOAD_DIR.iterdir():
            if child.is_file() and child.stat().st_mtime < cutoff:
                child.unlink(missing_ok=True)
                removed += 1
    except OSError:
        pass
    return removed


def start_sweep_timer() -> None:
    """Run the sweep on a timer so cleanup does not depend on a visitor arriving."""
    if STALE_SESSION_HOURS <= 0:
        return

    def _tick():
        while True:
            time.sleep(_SWEEP_INTERVAL_SECONDS)
            try:
                sweep_stale_outputs(force=True)
            except Exception:
                pass

    threading.Thread(target=_tick, name="digiterra-sweep", daemon=True).start()


def update_vis_dir(new_path: Path):
    """Point the base output directory at new_path. Called at startup from app.py."""
    global _VIS_BASE
    _VIS_BASE = Path(new_path)
    _VIS_BASE.mkdir(parents=True, exist_ok=True)
    VIS_DIR._rebase(_VIS_BASE)

"""Shared configuration and paths for DiGiTerra.

Single source of truth for BASE_DIR, APP_SUPPORT_DIR, UPLOAD_DIR, LOG_DIR, VIS_DIR, and URL_PREFIX.
"""

import json
import logging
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

# The desktop launcher changes the working folder, so a relative path is completed here.
APP_SUPPORT_DIR = Path(os.path.abspath(os.environ.get("DIGITERRA_APP_SUPPORT_DIR", str(_default_app_support))))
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
_VIS_BASE = Path(os.path.abspath(os.environ.get("DIGITERRA_OUTPUT_DIR", str(APP_SUPPORT_DIR / "user_visualizations"))))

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
logger = logging.getLogger(__name__)

STAGING_PREFIX = ".run_"
STALE_STAGING_SECONDS = 24 * 3600

_staging_scope: ContextVar = ContextVar("digiterra_vis_staging", default=None)


# A staging folder is named .run_<process id>-<process token>_<run id>. The process id
# and the token name the running copy of the application that owns the folder, so a
# folder that a closed copy left is told apart from the folder of a second open copy.
_PROCESS_TOKEN = uuid.uuid4().hex[:8]
_STAGING_NAME = re.compile(r"^\.run_(\d+)-([0-9a-f]{8})_[0-9a-f]{12}$")


def _process_is_running(pid: int) -> bool:
    """Whether a process with this id exists. An answer that cannot be read counts as running."""
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            kernel = ctypes.windll.kernel32
            handle = kernel.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                # Error 5 is access denied, which a running process of another user gives.
                return kernel.GetLastError() == 5
            try:
                code = ctypes.c_ulong()
                if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return True
                return code.value == 259  # STILL_ACTIVE
            finally:
                kernel.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def staging_folder_is_abandoned(folder: Path, now: float | None = None) -> bool:
    """Whether no running copy of the application owns this staging folder."""
    match = _STAGING_NAME.fullmatch(folder.name)
    if match:
        pid, token = int(match.group(1)), match.group(2)
        if pid == os.getpid():
            # The same process id with another token is an earlier process.
            return token != _PROCESS_TOKEN
        if not _process_is_running(pid):
            return True
    # A folder with another name, or one whose process id is in use, is removed by age.
    try:
        age = (time.time() if now is None else now) - folder.stat().st_mtime
    except OSError:
        return False
    return age > STALE_STAGING_SECONDS


def remove_abandoned_staging(session_dir: Path | None = None) -> int:
    """Remove the staging folders that a closed copy of the application left.

    With no folder given, every session folder under the output folder is searched.
    The staging folder of a run in this process, or in a second open copy, stays.
    Returns the number of folders removed.
    """
    if session_dir is not None:
        candidates = list(Path(session_dir).glob(STAGING_PREFIX + "*"))
    else:
        candidates = [*_VIS_BASE.glob(STAGING_PREFIX + "*"), *_VIS_BASE.glob("*/" + STAGING_PREFIX + "*")]
    removed = 0
    for folder in candidates:
        try:
            if folder.is_dir() and staging_folder_is_abandoned(folder):
                shutil.rmtree(folder, ignore_errors=True)
                removed += 1
        except OSError:
            pass
    return removed


def begin_output_staging():
    """Send the files that this thread writes into a new staging folder."""
    session_dir = VIS_DIR.session_dir()
    remove_abandoned_staging(session_dir)
    name = f"{STAGING_PREFIX}{os.getpid()}-{_PROCESS_TOKEN}_{uuid.uuid4().hex[:12]}"
    (session_dir / name).mkdir(parents=True, exist_ok=True)
    _staging_scope.set(name)
    return name


def _move_staged_file(source: Path, target: Path) -> None:
    """Move one staged file over its target (core.files.move_file_over)."""
    from core.files import move_file_over

    move_file_over(source, target)


def _restore_earlier_file(kept: Path, target: Path) -> None:
    from core.files import move_file_over

    move_file_over(kept, target)


HELD_FILE_WAIT_SECONDS = float(os.environ.get("DIGITERRA_HELD_FILE_WAIT_SECONDS", "5") or 0)


class OutputFileHeld(ValueError):
    """Another program has a file of the session open, so a run cannot replace the file."""


def held_file_message(name: str) -> str:
    return (
        f"The file {name} of the earlier run is open in another program. "
        "The run cannot replace an open file. Close the file, then run again."
    )


def file_is_held(path) -> bool:
    """True when the file exists and the operating system refuses to open it for writing.

    On Windows a program such as a spreadsheet or a PDF reader keeps an open file locked,
    and a write to the file then fails with "Permission denied".
    """
    try:
        with open(path, "r+b"):
            return False
    except PermissionError:
        return True
    except OSError:
        return False


def _first_held_file(session_dir: Path, names) -> str | None:
    root = Path(session_dir).resolve()
    for name in sorted(set(names)):
        target = (Path(session_dir) / name).resolve()
        if root in target.parents and target.is_file() and file_is_held(target):
            return name
    return None


def _wait_for_held_files(session_dir: Path, names, seconds: float | None = None) -> str | None:
    """The name of a file that is still held after the wait, or None.

    Antivirus and sync programs hold a new file for a moment, so the check repeats.
    """
    limit = time.monotonic() + (HELD_FILE_WAIT_SECONDS if seconds is None else seconds)
    while True:
        held = _first_held_file(session_dir, names)
        if held is None or time.monotonic() >= limit:
            return held
        time.sleep(0.25)


def refuse_held_outputs() -> None:
    """Stop a run before the fit when a file of the earlier run is open in another program.

    The files that the earlier run wrote are the files that this run is likely to write.
    Before 2026-12-22 the run trained first and failed at the end with "[Errno 13]
    Permission denied", so the new model was lost.
    """
    session_dir = VIS_DIR.session_dir()
    try:
        names = json.loads((session_dir / RUN_OUTPUTS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return
    held = _first_held_file(session_dir, [name for name in names if isinstance(name, str)])
    if held is not None:
        raise OutputFileHeld(held_file_message(held))


def set_stale(session_dir: Path, name: str, stale: bool) -> None:
    """Put one file name on the list of files that the routes do not serve, or take it off."""
    names = set(stale_outputs(session_dir))
    if (name in names) == stale:
        return
    names = names | {name} if stale else names - {name}
    try:
        if names:
            (Path(session_dir) / STALE_OUTPUTS_FILE).write_text(json.dumps(sorted(names)), encoding="utf-8")
        else:
            (Path(session_dir) / STALE_OUTPUTS_FILE).unlink(missing_ok=True)
    except OSError:
        logger.warning("The list of files that are not served was not written.")


RUN_ID_FILE = ".last_run_id"


def write_run_id(session_dir: Path, run_id: str | None) -> None:
    """Name the run whose files the session folder has, or remove the name."""
    target = Path(session_dir) / RUN_ID_FILE
    if run_id:
        target.write_text(str(run_id), encoding="utf-8")
    else:
        target.unlink(missing_ok=True)


def read_run_id(session_dir: Path) -> str | None:
    try:
        return (Path(session_dir) / RUN_ID_FILE).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def commit_output_staging(run_id: str | None = None) -> int:
    """Move the staged files into the session folder. Returns the number of files moved.

    run_id names the run in the folder before the first file moves. The session and the
    run record get the same name later, so an export can tell a folder whose files are
    from a run that the session did not keep, such as after the server stopped here.
    """
    name = _staging_scope.get()
    if name is None:
        return 0
    _staging_scope.set(None)
    session_dir = VIS_DIR.session_dir()
    staging = session_dir / name
    moved = 0
    if staging.is_dir():
        # A move that fails puts the earlier files back, and the name of the earlier run with them.
        earlier_run_id = read_run_id(session_dir)
        if run_id:
            try:
                write_run_id(session_dir, run_id)
            except PermissionError as failed:
                # Another program has the file of the run name open. The run moved no file yet,
                # so the earlier results stay as they are (Windows, 2026-12-24).
                shutil.rmtree(staging, ignore_errors=True)
                raise OutputFileHeld(held_file_message(RUN_ID_FILE)) from failed
        written = []
        # The earlier copy of each file waits in this folder until every file is moved.
        # A move that fails puts the earlier copies back, so the folder has the whole
        # set of the earlier run and not a mix (2026-12-22).
        earlier = session_dir / f"{name}_earlier"
        done: list[tuple[Path, Path | None]] = []
        # A target that another program has open cannot be replaced. The check waits a few
        # seconds and then ends the run before a file moves, so no file is put back.
        staged = [path.relative_to(staging).as_posix() for path in staging.rglob("*") if path.is_file()]
        held = _wait_for_held_files(session_dir, staged)
        if held is not None:
            shutil.rmtree(staging, ignore_errors=True)
            if run_id:
                try:
                    write_run_id(session_dir, earlier_run_id)
                except OSError:
                    logger.warning("The name of the earlier run was not put back.")
            raise OutputFileHeld(held_file_message(held))
        try:
            for source in sorted(staging.rglob("*")):
                if not source.is_file():
                    continue
                relative = source.relative_to(staging)
                target = session_dir / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                kept = None
                if target.is_file():
                    kept = earlier / relative
                    kept.parent.mkdir(parents=True, exist_ok=True)
                    _move_staged_file(target, kept)
                done.append((target, kept))
                _move_staged_file(source, target)
                written.append(relative.as_posix())
                moved += 1
        except BaseException as failed:
            for target, kept in reversed(done):
                try:
                    target.unlink(missing_ok=True)
                    if kept is not None and kept.is_file():
                        _restore_earlier_file(kept, target)
                except OSError:
                    logger.warning("The earlier copy of %s was not put back.", target.name)
            shutil.rmtree(earlier, ignore_errors=True)
            shutil.rmtree(staging, ignore_errors=True)
            if run_id:
                try:
                    write_run_id(session_dir, earlier_run_id)
                except OSError:
                    logger.warning("The name of the earlier run was not put back.")
            if isinstance(failed, PermissionError):
                name_of_file = Path(getattr(failed, "filename", "") or "").name or "of the earlier run"
                raise OutputFileHeld(held_file_message(name_of_file)) from failed
            raise
        shutil.rmtree(earlier, ignore_errors=True)
        shutil.rmtree(staging, ignore_errors=True)
        _remove_outputs_of_the_earlier_run(session_dir, written)
    return moved


RUN_OUTPUTS_FILE = ".last_run_outputs.json"


def remove_run_outputs(session_dir: Path, also: tuple[str, ...] = ()) -> None:
    """Delete the files that the last run wrote, and the named files, from one session folder.

    A model loaded from a bundle replaces the model of the session. The plots, workbook
    and record of the earlier run describe another model, so they leave the folder.
    """
    session_dir = Path(session_dir)
    record = session_dir / RUN_OUTPUTS_FILE
    try:
        names = [name for name in json.loads(record.read_text(encoding="utf-8")) if isinstance(name, str)]
    except (OSError, ValueError, TypeError):
        names = []
    root = session_dir.resolve()
    left: list[str] = []
    for name in set(names) | set(also) | set(stale_outputs(session_dir)):
        target = (session_dir / name).resolve()
        if root in target.parents and target.is_file():
            try:
                target.unlink(missing_ok=True)
            except OSError:
                left.append(name)
                logger.warning("A file of the earlier run could not be deleted: %s", name)
    record.unlink(missing_ok=True)
    try:
        if left:
            (session_dir / STALE_OUTPUTS_FILE).write_text(json.dumps(sorted(left)), encoding="utf-8")
        else:
            (session_dir / STALE_OUTPUTS_FILE).unlink(missing_ok=True)
    except OSError:
        pass
    write_run_id(session_dir, None)


def _remove_outputs_of_the_earlier_run(session_dir: Path, written: list[str]) -> None:
    """Delete the files that the earlier run wrote and this run did not.

    A run writes some files only for some data, such as the feature map, which needs
    two numeric features. Without this step the page showed the earlier run's copy
    beside the new model. Files that no run wrote, such as predictions, are kept.
    """
    record = session_dir / RUN_OUTPUTS_FILE
    try:
        earlier = json.loads(record.read_text(encoding="utf-8"))
        earlier = [name for name in earlier if isinstance(name, str)]
    except (OSError, ValueError, TypeError):
        earlier = []
    root = session_dir.resolve()
    # The new files are in place, so the run is finished. A file of the earlier run that
    # cannot be deleted, such as a picture that is open on Windows, does not undo the run.
    # Its name goes on a list, the routes do not serve a listed name, and the next run
    # deletes the file.
    left = []
    for name in (set(earlier) | set(stale_outputs(session_dir))) - set(written):
        target = (session_dir / name).resolve()
        if root not in target.parents or not target.is_file():
            continue
        try:
            target.unlink(missing_ok=True)
        except OSError:
            left.append(name)
            logger.warning("A file of the earlier run could not be deleted: %s", name)
    try:
        record.write_text(json.dumps(sorted(written)), encoding="utf-8")
    except OSError:
        pass
    try:
        if left:
            (session_dir / STALE_OUTPUTS_FILE).write_text(json.dumps(sorted(left)), encoding="utf-8")
        else:
            (session_dir / STALE_OUTPUTS_FILE).unlink(missing_ok=True)
    except OSError:
        pass


STALE_OUTPUTS_FILE = ".stale_outputs.json"


def stale_outputs(session_dir: Path) -> list[str]:
    """Files of an earlier run that could not be deleted. The routes answer 404 for these names."""
    try:
        names = json.loads((Path(session_dir) / STALE_OUTPUTS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return []
    return [name for name in names if isinstance(name, str)] if isinstance(names, list) else []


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
    # A copy of the application that was closed during a run left its staging folder.
    try:
        remove_abandoned_staging()
    except Exception:
        pass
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

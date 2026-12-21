"""Admission control for training runs.

Every accepted POST to /process starts a thread that trains a model, and the
search and cross-validation paths ask for every core. Without a cap, one client
can create as many of those as it can send requests. This module holds the
count: one run at a time per browser session, and a fixed number across the
process. A request past either limit is refused before a thread exists.
"""

from __future__ import annotations

import os
import sys
import threading

# Two runs at once already saturate a small host, because each one fans out over
# every core inside scikit-learn.
MAX_CONCURRENT_TRAINING = int(os.environ.get("DIGITERRA_MAX_CONCURRENT_TRAINING", "2") or 2)

_lock = threading.Lock()
_active: dict[str, str] = {}  # storage session id -> training id
# Runs the user stopped whose thread has not ended yet. A thread cannot be ended
# from outside, so the run goes on to its next progress update. The session can
# start a new run at once, and the stopped run counts toward the process limit
# until its thread ends.
_stopping: set[str] = set()


# Stopped runs that may still be ending before they count toward the limit, in the
# desktop profile. One person uses the desktop app, and a run inside a long fit ends
# only when that fit returns, so pressing Stop and Run again must work. In the server
# profile every stopped run counts, so starting and stopping runs cannot pile up threads.
DESKTOP_STOPPED_ALLOWANCE = 4


def _stopped_allowance() -> int:
    if os.environ.get("DIGITERRA_PROFILE", "").strip().lower() == "server":
        return 0
    return DESKTOP_STOPPED_ALLOWANCE


class SlotUnavailable(Exception):
    """No slot was free. `reason` is the message for the client."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def acquire(storage_session_id: str, training_id: str) -> None:
    """Claim the slot for this browser session, or raise SlotUnavailable."""
    with _lock:
        if storage_session_id in _active:
            raise SlotUnavailable("A model is already training for this session. Wait for it to finish or stop it.")
        counted = len(_active) + max(0, len(_stopping) - _stopped_allowance())
        if MAX_CONCURRENT_TRAINING and counted >= MAX_CONCURRENT_TRAINING:
            if len(_active) < MAX_CONCURRENT_TRAINING:
                raise SlotUnavailable("A stopped run is still ending. Try again in a moment.")
            raise SlotUnavailable("The server is training the maximum number of models. Try again shortly.")
        _active[storage_session_id] = training_id


def release(storage_session_id: str, training_id: str | None = None) -> None:
    """Free the slot. A stale release for a superseded run is ignored."""
    with _lock:
        if training_id is not None:
            _stopping.discard(training_id)
        current = _active.get(storage_session_id)
        if current is not None and (training_id is None or current == training_id):
            del _active[storage_session_id]


def active_training(storage_session_id: str) -> str | None:
    """The id of the run in flight for this browser session, or None."""
    with _lock:
        return _active.get(storage_session_id)


def release_stopped(storage_session_id: str, training_id: str) -> None:
    """Free the session's slot for a run the user stopped, while its thread winds down."""
    with _lock:
        if _active.get(storage_session_id) == training_id:
            del _active[storage_session_id]
            _stopping.add(training_id)


def active_sessions() -> set[str]:
    """Browser sessions with a run in flight."""
    with _lock:
        return set(_active)


def active_count() -> int:
    with _lock:
        return len(_active)


# ---------------------------------------------------------------------------
# Progress streams. Each open stream holds one request thread for its whole
# life, so the count is capped the same way training runs are: one stream per
# training id and a fixed number across the process, leaving threads free for
# ordinary requests. Default: the Dockerfile runs eight threads, so four streams.
MAX_CONCURRENT_STREAMS = int(os.environ.get("DIGITERRA_MAX_CONCURRENT_STREAMS", "4") or 0)

_streams: dict[str, str] = {}  # training id -> stream token


def stream_acquire(training_id: str, token: str) -> None:
    """Claim the one stream slot for this training id, or raise SlotUnavailable."""
    with _lock:
        if training_id in _streams:
            raise SlotUnavailable("A progress stream for this run is already open.")
        if MAX_CONCURRENT_STREAMS and len(_streams) >= MAX_CONCURRENT_STREAMS:
            raise SlotUnavailable("The server has the maximum number of progress streams open. Try again shortly.")
        _streams[training_id] = token


def stream_release(training_id: str, token: str) -> None:
    """Free the slot; a release for a superseded token is ignored, so it is safe to call twice."""
    with _lock:
        if _streams.get(training_id) == token:
            del _streams[training_id]


def stream_count() -> int:
    with _lock:
        return len(_streams)


# ---------------------------------------------------------------------------
# Per-job core budget. scikit-learn searches and forests were asked for every
# core (n_jobs=-1); with MAX_CONCURRENT_TRAINING runs at once that oversubscribes
# the host. Each run gets its share unless DIGITERRA_JOB_CORES fixes a number.
def job_n_jobs() -> int:
    fixed = os.environ.get("DIGITERRA_JOB_CORES", "").strip()
    if fixed:
        return max(1, int(fixed))
    # In the built desktop app a joblib worker process starts the app's own executable,
    # and each worker opened another DiGiTerra window. The built app uses one process.
    if getattr(sys, "frozen", False):
        return 1
    cores = os.cpu_count() or 1
    concurrent = MAX_CONCURRENT_TRAINING or 1
    return max(1, cores // concurrent)


# Sessions with a run in flight are protected from eviction in core.state.
from core import state as _state  # noqa: E402

_state.set_active_sessions_provider(active_sessions)

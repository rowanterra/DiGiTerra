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
import time
from contextlib import contextmanager

# Two runs at once already saturate a small host, because each one fans out over
# every core inside scikit-learn.
MAX_CONCURRENT_TRAINING = int(os.environ.get("DIGITERRA_MAX_CONCURRENT_TRAINING", "2") or 2)

_lock = threading.Lock()
_active: dict[str, str] = {}  # storage session id -> training id
# Runs the user stopped whose thread has not ended yet. A thread cannot be ended
# from outside, so the run goes on to its next progress update. The session can
# start a new run at once, and the stopped run counts toward the process limit
# until its thread ends.
_stopping: dict[str, float] = {}  # training id -> time of the stop (time.monotonic)
# After this time a stopped run is reported as one that will not end, with the remedy.
STOPPED_RUN_WAIT_SECONDS = 300


class SlotUnavailable(Exception):
    """No slot was free. `reason` is the message for the client."""

    def __init__(self, reason: str, stopped_run: bool = False):
        super().__init__(reason)
        self.reason = reason
        # A stopped run that has not ended holds the slot. The page asks again until it ends.
        self.stopped_run = stopped_run


def a_slot_is_free() -> bool:
    """Whether a run would find a free slot. The page asks this after a refusal for a stopped run."""
    with _lock:
        return not MAX_CONCURRENT_TRAINING or len(_active) + len(_stopping) < MAX_CONCURRENT_TRAINING


# A run shows its result a moment before its thread frees the slot.
ENDED_RUN_WAIT_SECONDS = 10


def let_an_ended_run_free_its_slot(storage_session_id: str, has_a_result) -> None:
    """Wait while the run of the session has its result and still holds the slot.

    A person who starts the next run, or the next file, as soon as the result is on the
    page was told that a run is in progress. has_a_result: training id to True or False.
    """
    deadline = time.monotonic() + ENDED_RUN_WAIT_SECONDS
    while time.monotonic() < deadline:
        running = active_training(storage_session_id)
        if running is None or not has_a_result(running):
            return
        time.sleep(0.02)


def acquire(storage_session_id: str, training_id: str) -> None:
    """Claim the slot for this browser session, or raise SlotUnavailable."""
    with _lock:
        if storage_session_id in _active:
            raise SlotUnavailable("A model is already training for this session. Wait for it to finish or stop it.")
        if _changing.get(storage_session_id):
            raise TableChanging(FILE_BEING_READ_MESSAGE)
        # A stopped run inside a long fit uses a core until that fit returns, so it counts
        # toward the limit in both profiles. Stop and Run again works once. A second
        # Stop and Run waits for a stopped run to end, so fits cannot pile up.
        counted = len(_active) + len(_stopping)
        if MAX_CONCURRENT_TRAINING and counted >= MAX_CONCURRENT_TRAINING:
            if len(_active) < MAX_CONCURRENT_TRAINING:
                longest = max((time.monotonic() - since for since in _stopping.values()), default=0.0)
                if longest >= STOPPED_RUN_WAIT_SECONDS:
                    # A fit that never returns holds its slot until the process ends. The
                    # limit stays, so such fits cannot pile up, and the message names the remedy.
                    raise SlotUnavailable(
                        f"A stopped run has not ended after {int(longest // 60)} minutes and holds a training "
                        "slot. Save what is needed, then close and start DiGiTerra again to free the slot.",
                        stopped_run=True,
                    )
                raise SlotUnavailable(
                    "A stopped run is still finishing its current step. Wait for it to end, then run again.",
                    stopped_run=True,
                )
            raise SlotUnavailable("The server is training the maximum number of models. Try again shortly.")
        _active[storage_session_id] = training_id


def release(storage_session_id: str, training_id: str | None = None) -> None:
    """Free the slot. A stale release for a superseded run is ignored."""
    with _lock:
        if training_id is not None:
            _stopping.pop(training_id, None)
        current = _active.get(storage_session_id)
        if current is not None and (training_id is None or current == training_id):
            del _active[storage_session_id]


# The run reads the table of the session when the run starts and again for the run record.
# A new table during the run put the feature ranges of the new file in the record of the
# run on the earlier file (2026-12-24), so a request that replaces the table is refused.
RUN_IN_PROGRESS_MESSAGE = (
    "A run is in progress in this session. Wait for the run to end, or stop the run, then send the request again."
)


FILE_BEING_READ_MESSAGE = (
    "A request that changes the table or the settings of this session is still in progress. "
    "Wait for the request to end, then start the run again."
)
RUN_WAITING_MESSAGE = (
    "A run of this session is waiting to start. Wait for the run to end, or stop the run, then send the request again."
)
# Sessions with a request in flight that replaces the table, with the count of such requests.
_changing: dict[str, int] = {}


class TableChanging(SlotUnavailable):
    """A request that replaces the table of the session is in flight, so no run starts."""


class TableChangeRefused(Exception):
    """A run is in flight, so the table is not replaced. `reason` is the message for the client."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@contextmanager
def changing_table(storage_session_id: str):
    """Mark the session for the time of a request that replaces the table.

    The check for a run and the mark are one step under the lock, and acquire refuses a
    session with the mark. A check at the start of the request alone left a window: a
    run that started while the second file was being read kept the name of the first
    file, and its record had the feature ranges of the second file (2026-12-24).
    """
    with _lock:
        if storage_session_id in _active:
            raise TableChangeRefused(RUN_IN_PROGRESS_MESSAGE)
        _changing[storage_session_id] = _changing.get(storage_session_id, 0) + 1
    try:
        # A run that waits in the queue trains on the table of the session when its turn
        # comes, so the table stays as the request for the run saw it. The mark is set
        # first: /process looks for the mark after it puts a run in the queue.
        if _session_has_a_waiting_run(storage_session_id):
            raise TableChangeRefused(RUN_WAITING_MESSAGE)
        yield
    finally:
        with _lock:
            left = _changing.get(storage_session_id, 0) - 1
            if left > 0:
                _changing[storage_session_id] = left
            else:
                _changing.pop(storage_session_id, None)


def table_is_changing(storage_session_id: str) -> bool:
    """True while a request that replaces the table or the settings of the session is in flight."""
    with _lock:
        return bool(_changing.get(storage_session_id))


def _session_has_a_waiting_run(storage_session_id: str) -> bool:
    from core import queue

    return queue.queue_enabled() and queue.session_waiting(storage_session_id)


def table_change_refusal(storage_session_id: str) -> str | None:
    """The message for a request that replaces the table while a run is in flight, or None."""
    with _lock:
        return RUN_IN_PROGRESS_MESSAGE if storage_session_id in _active else None


def active_training(storage_session_id: str) -> str | None:
    """The id of the run in flight for this browser session, or None."""
    with _lock:
        return _active.get(storage_session_id)


def release_stopped(storage_session_id: str, training_id: str) -> None:
    """Free the session's slot for a run the user stopped, while its thread winds down."""
    with _lock:
        if _active.get(storage_session_id) == training_id:
            del _active[storage_session_id]
            _stopping[training_id] = time.monotonic()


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

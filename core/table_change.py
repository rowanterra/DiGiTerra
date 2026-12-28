"""A route that replaces the table of the session, or the model, does not overlap a run."""

import threading
from functools import wraps

from flask import jsonify, request

from core import jobs
from core.constants import HTTP_CONFLICT
from core.state import get_session_id
from python_scripts.preprocessing.progress_tracker import get_result

# One change of the table of a session at a time. A route reads the table, makes a new one and
# stores the table and its record in two steps. Two requests at once, as from two tabs, could
# start from the same table, or leave the table of one with the record of the other: columns
# of past values then stayed in the table after Remove (2026-12-27).
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
LOCKS_KEPT = 512


def table_and_record_together(session_id) -> threading.Lock:
    """The lock under which the table of the session and its record belong together."""
    with _LOCKS_GUARD:
        if len(_LOCKS) > LOCKS_KEPT:
            for key in [k for k, lock in _LOCKS.items() if not lock.locked()]:
                del _LOCKS[key]
        return _LOCKS.setdefault(str(session_id), threading.Lock())


def _receive_the_request() -> None:
    """Read the whole request, so a slow upload does not hold the lock of the session."""
    if request.mimetype == "multipart/form-data":
        _ = request.files
    else:
        request.get_data()


def replaces_table(view):
    """Answer 409 while a run is in flight, and keep a run from starting until the view returns.

    Requests of one session that replace the table run one after the other.
    """

    @wraps(view)
    def guarded(*args, **kwargs):
        session_id = get_session_id()
        jobs.let_an_ended_run_free_its_slot(session_id, lambda run: get_result(run) is not None)
        try:
            with jobs.changing_table(session_id):
                _receive_the_request()
                with table_and_record_together(session_id):
                    return view(*args, **kwargs)
        except jobs.TableChangeRefused as refused:
            return jsonify({"error": refused.reason}), HTTP_CONFLICT

    return guarded

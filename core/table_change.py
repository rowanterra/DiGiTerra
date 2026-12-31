"""A route that replaces the table of the session, or the model, does not overlap a run."""

import threading
from functools import wraps

import numpy as np
from flask import jsonify, make_response, request

from core import jobs
from core.constants import HTTP_CONFLICT
from core.state import TABLE_ID_KEY, get_session_id, get_session_storage
from python_scripts.preprocessing.progress_tracker import get_result

# One change of the table of a session at a time. A route reads the table, makes a new one and
# stores the table and its record in two steps. Two requests at once, as from two tabs, could
# start from the same table, or leave the table of one with the record of the other: columns
# of past values then stayed in the table after Remove (2026-12-27).
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
LOCKS_KEPT = 512


# The name of the table that a page read, on the answer to the request that made the table and
# on each later request of the page. All tabs of a browser share one session. A second tab
# opened another file, and a run of the first tab then trained the new file with the columns
# taken by position (2026-12-28).
TABLE_HEADER = "X-DiGiTerra-Table"
TABLE_OF_ANOTHER_TAB_MESSAGE = (
    "The file was changed in another tab or window, and the column selection on this page belongs to an "
    "earlier table. Upload the file again in this tab, or continue in the other tab."
)


def page_has_an_earlier_table() -> bool:
    """Whether the request comes from a page that read another table than the session now has.

    A request without the header, as from a script, names no table and passes. A session
    without a table has its own messages.
    """
    sent, now = request.headers.get(TABLE_HEADER), get_session_storage().get(TABLE_ID_KEY)
    return bool(sent and now) and sent != now


def table_of_another_tab_answer():
    return jsonify({"error": TABLE_OF_ANOTHER_TAB_MESSAGE, "table_changed": True}), HTTP_CONFLICT


def names_columns_of_the_page(view):
    """Answer 409 when the columns of the request were selected from an earlier table."""

    @wraps(view)
    def guarded(*args, **kwargs):
        _receive_the_request()
        if page_has_an_earlier_table():
            return table_of_another_tab_answer()
        return view(*args, **kwargs)

    return guarded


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

    Requests of one session that replace the table run one after the other. The whole request
    is read before the mark that keeps a run from starting, so an upload that stalls holds
    nothing of its session. An upload that ends during a run is refused.
    """

    @wraps(view)
    def guarded(*args, **kwargs):
        session_id = get_session_id()
        jobs.let_an_ended_run_free_its_slot(session_id, lambda run: get_result(run) is not None)
        try:
            refusal = jobs.table_change_refusal(session_id)
            if refusal:
                raise jobs.TableChangeRefused(refusal)
            _receive_the_request()
            # A run can have started, or ended, while the request arrived.
            jobs.let_an_ended_run_free_its_slot(session_id, lambda run: get_result(run) is not None)
            with jobs.changing_table(session_id):
                with table_and_record_together(session_id):
                    before = get_session_storage().get(TABLE_ID_KEY)
                    answer = make_response(view(*args, **kwargs))
                    now = get_session_storage().get(TABLE_ID_KEY)
                    if now != before:
                        answer.headers[TABLE_HEADER] = now
                    return answer
        except jobs.TableChangeRefused as refused:
            return jsonify({"error": refused.reason}), HTTP_CONFLICT

    return guarded


_KIND_OF_COLUMNS = {
    "indicators": "feature",
    "predictors": "target",
    "transformerCols": "category",
    "stratifyColumn": "stratify",
}


def column_letter(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA."""
    letters = ""
    while index >= 0:
        letters = chr(index % 26 + 65) + letters
        index = index // 26 - 1
    return letters


def column_of(field: str, value, columns) -> str:
    """The name of the one column that a field names, by position or by name. Raises ValueError for another value."""
    names = list(columns)
    position = str(value).isdigit() and not isinstance(value, bool)
    if position and int(value) < len(names):
        return names[int(value)]
    if isinstance(value, str) and not position and value in names:
        return value
    named = f"column {column_letter(int(value))}" if position else f"{value!r}"
    raise ValueError(
        f"{field} names {named}, which the file does not have. The file has {len(names)} columns "
        f"(A to {column_letter(len(names) - 1)})."
    )


def refusal_of_columns(field: str, value, n_cols: int) -> str | None:
    """The sentence for the first column of a selection that the table does not have, or None.

    A selection is a whole number from 0 to n_cols - 1, alone or in a list. A string, a bool, a
    fraction or a negative number is refused: a negative index would silently count from the
    right-hand end of the file.
    """
    for item in value if isinstance(value, (list, tuple)) else [value]:
        whole = isinstance(item, (int, np.integer)) and not isinstance(item, bool)
        if whole and 0 <= int(item) < n_cols:
            continue
        named = f"column {column_letter(int(item))}" if whole and int(item) >= 0 else f"{item!r}"
        return (
            f"The {_KIND_OF_COLUMNS[field]} columns include {named}, which the file does not have. The file has "
            f"{n_cols} columns (A to {column_letter(n_cols - 1)}). Column letters are written like A-D or A-D,F,H."
        )
    return None

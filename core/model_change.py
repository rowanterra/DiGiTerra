"""A page that shows one model gets no result of a model that the session got later.

All tabs of a browser share one session, and a session has one model and the files of one
run. A page showed the results of one model while another tab trained a second one, and
Predict, the downloads and a newly selected graphic of the first page then came from the
second model with no message (2026-12-28). A page now names the run that it shows, in a
header or in the address of a file, and gets HTTP 409 when the session has another model.
"""

import time
from functools import wraps
from html import escape
from pathlib import Path

from flask import jsonify, make_response, request
from werkzeug.exceptions import NotFound

from core import jobs
from core.constants import HTTP_CONFLICT, HTTP_NOT_FOUND
from core.helpers import ensure_user_vis_dir
from core.state import get_session_id, get_session_storage
from python_scripts.config import read_run_id
from python_scripts.preprocessing.progress_tracker import get_result, peek_tracker
from python_scripts.what_if import model_token

RUN_HEADER = "X-DiGiTerra-Run"
EARLIER_MODEL_MESSAGE = (
    "The model of this session has changed, for example in another tab or window, and this page shows an "
    "earlier model. Train the model again on this page, or reload the page to use the new model."
)
RESULTS_GONE_MESSAGE = (
    "The session no longer has the results of this page, for example because DiGiTerra was restarted in another "
    "tab or window. Reload the page, then upload the file again."
)
FILE_MADE_AGAIN_MESSAGE = (
    "DiGiTerra made this file again for a later request, for example in another tab or window, and the file "
    "no longer belongs to this page. Repeat the step on this page to get its file."
)


def run_of_session(store) -> str | None:
    """The name by which a page knows the model of the session, or None without a model.

    A model file of an early version has no run name in its record. Such a model gets a
    name from its columns and targets.
    """
    if store.get("run_id"):
        return str(store.get("run_id"))
    return model_token(store) if store.get("model") is not None else None


def run_on_the_page() -> str | None:
    """The run that the page of this request shows, or None for a page without a run and for a script."""
    return request.headers.get(RUN_HEADER) or request.args.get("run") or None


def page_has_an_earlier_model() -> bool:
    """Whether the request comes from a page that shows another model than the session has.

    A request that names no run, as from a script, passes. A run names itself in the folder
    before its first file moves and in the session after its model, so both names count. A
    session without a model has its own messages.
    """
    sent = run_on_the_page()
    if not sent:
        return False
    names = (read_run_id(ensure_user_vis_dir()), run_of_session(get_session_storage()))
    return any(name and name != sent for name in names)


def let_a_run_finish_its_record(seconds: float = 10) -> None:
    """Wait while a run of the session has written its model and not yet its run record.

    What If read the new model with no record in this time, and showed columns without ranges
    and a note that the table has changed (2026-12-28).
    """
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        run = jobs.active_training(get_session_id())
        tracker = peek_tracker(run) if run else None
        if tracker is None or not tracker.committed or get_result(run) is not None:
            return
        time.sleep(0.02)


def _changed(message: str):
    """The answer 409. A link that opens in a tab of its own shows the sentence, not JSON."""
    if "text/html" in request.accept_mimetypes.values():
        answer = make_response(
            f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>DiGiTerra</title><p>{escape(message)}</p>'
        )
    else:
        answer = jsonify({"error": message, "model_changed": True})
    return answer, HTTP_CONFLICT


def shows_model_of_the_page(view):
    """Answer 409 when the page shows an earlier model, also when the model changes during the request."""

    @wraps(view)
    def guarded(*args, **kwargs):
        let_a_run_finish_its_record()
        if page_has_an_earlier_model():
            return _changed(EARLIER_MODEL_MESSAGE)
        answer = make_response(view(*args, **kwargs))
        if page_has_an_earlier_model():
            answer.close()
            return _changed(EARLIER_MODEL_MESSAGE)
        return answer

    return guarded


def file_mark(path) -> str:
    """The time at which a file was written, as text, because JavaScript rounds a number this long."""
    return str(Path(path).stat().st_mtime_ns)


def file_marks(folder, names) -> dict[str, str]:
    """The marks of the files that one answer names, for the links of the page.

    Correlation figures, the sample map and the graphics of a prediction keep one file name.
    The same step in another tab writes the file again.
    """
    marks = {}
    for name in names:
        try:
            marks[name] = file_mark(Path(folder) / name)
        except (OSError, TypeError):
            continue
    return marks


def _made_again(path) -> bool:
    made = request.args.get("made")
    try:
        return bool(made) and file_mark(path) != made
    except OSError:
        return False


def _results_are_gone() -> bool:
    """Whether the page shows a run and the session has none, as in a second tab after a restart."""
    return bool(run_on_the_page()) and run_of_session(get_session_storage()) is None


def serves_a_file_of_the_page(view):
    """`shows_model_of_the_page`, and 409 when the file is gone or was written again after the page got its mark."""

    @wraps(view)
    def guarded(filename):
        try:
            path = ensure_user_vis_dir() / filename
            if _made_again(path):
                return _changed(FILE_MADE_AGAIN_MESSAGE)
            try:
                answer = make_response(view(filename))
            except NotFound as missing:
                answer = missing.get_response()
            if answer.status_code == HTTP_NOT_FOUND and _results_are_gone():
                return _changed(RESULTS_GONE_MESSAGE)
            if _made_again(path):
                answer.close()
                return _changed(FILE_MADE_AGAIN_MESSAGE)
            return answer
        except ValueError:
            # A name with a null byte has no file. The view answers 404.
            return view(filename)

    return shows_model_of_the_page(guarded)


def refusal_of_a_saved_file(path: Path, marks) -> str | None:
    """The message when the desktop window saves a file that no longer belongs to its page, or None."""
    if not isinstance(marks, dict):
        return None
    run, made = marks.get("run"), marks.get("made")
    now = read_run_id(path.parent)
    if run and now and str(run) != now:
        return EARLIER_MODEL_MESSAGE
    if made and file_mark(path) != str(made):
        return FILE_MADE_AGAIN_MESSAGE
    return None

"""A route that replaces the table of the session, or the model, does not overlap a run."""

from functools import wraps

from flask import jsonify

from core import jobs
from core.constants import HTTP_CONFLICT
from core.state import get_session_id


def replaces_table(view):
    """Answer 409 while a run is in flight, and keep a run from starting until the view returns."""

    @wraps(view)
    def guarded(*args, **kwargs):
        try:
            with jobs.changing_table(get_session_id()):
                return view(*args, **kwargs)
        except jobs.TableChangeRefused as refused:
            return jsonify({"error": refused.reason}), HTTP_CONFLICT

    return guarded

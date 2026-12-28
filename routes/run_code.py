"""The Python code of the last finished run of the session."""

import json

from flask import Blueprint, jsonify

from core.helpers import ensure_user_vis_dir
from core.model_change import shows_model_of_the_page
from core.state import get_session_storage
from python_scripts.reporting.bundle import MANIFEST_NAME
from python_scripts.reporting.run_code import build_run_code

bp = Blueprint("run_code", __name__)
RUN_CODE_NAME = "run_code.py"
logger = __import__("logging").getLogger(__name__)


def _write_file(code: str | None) -> None:
    """Keep run_code.py in the session folder equal to the code on the page. No code, no file."""
    path = ensure_user_vis_dir() / RUN_CODE_NAME
    try:
        if code is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(code, encoding="utf-8", newline="\n")
    except OSError as e:
        logger.warning("File of the run code not updated: %s", e)


def _run_record(store) -> dict | None:
    """The run record of the last run of the session, or None when the two do not name one run."""
    try:
        with open(ensure_user_vis_dir() / MANIFEST_NAME, encoding="utf-8") as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return None
    if not store.get("run_id") or manifest.get("run_id") != store.get("run_id"):
        return None
    return manifest


def code_of_the_run(store) -> str | None:
    """The code of the run for the zip of the results, or None when the run has no code."""
    record = _run_record(store)
    try:
        return build_run_code(store, {"data_checks": record.get("data_checks")})["code"] if record else None
    except Exception as e:
        logger.warning("Run code not written: %s", e, exc_info=True)
        return None


@bp.route("/run-code")
@shows_model_of_the_page
def run_code():
    """Return the code of the run, or the settings of the run that have no code."""
    store = get_session_storage()
    record = _run_record(store)
    if record is None:
        out = build_run_code({})
        out["reasons"] = ["The session has no finished run with a run record."]
        _write_file(None)
        return jsonify(out)
    try:
        out = build_run_code(store, {"data_checks": record.get("data_checks")})
        _write_file(out["code"])
        return jsonify(out)
    except Exception as e:  # the page shows the reason in place of code
        logger.warning("Run code not written: %s", e, exc_info=True)
        out = build_run_code({})
        out["reasons"] = ["DiGiTerra did not write code for this run."]
        _write_file(None)
        return jsonify(out)

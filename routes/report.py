"""The zip with the report of a session and the files of every step."""

import io
import logging
import uuid

from flask import Blueprint, jsonify, request, send_file
from werkzeug.utils import secure_filename

from core import jobs
from core.constants import HTTP_CONFLICT, HTTP_INTERNAL_SERVER_ERROR, HTTP_NOT_FOUND
from core.files import move_file_over
from core.helpers import ensure_user_vis_dir
from core.model_change import run_of_session, run_on_the_page, shows_model_of_the_page
from core.state import get_session_id, get_session_storage
from python_scripts.app_prediction import PREDICTION_SOURCES_KEY
from python_scripts.reporting.report import build_report
from python_scripts.reporting.results_zip import write_results_zip
from routes.run_code import code_of_the_run

bp = Blueprint("report", __name__)
logger = logging.getLogger(__name__)
ZIP_NAME = "results.zip"
RUN_IN_PROGRESS = "A run is in progress. Download the results when the run has ended."


def _run_with_results() -> str | None:
    """The run whose results the page shows. A page can use a model of the session and show no results."""
    return run_on_the_page() if request.args.get("results") else None


def _keep_a_copy(content: bytes) -> None:
    """Keep the zip in the session folder, where the Save dialog of the desktop application reads it."""
    folder = ensure_user_vis_dir()
    partial = folder / f"{ZIP_NAME}.{uuid.uuid4().hex[:8]}.part"
    try:
        partial.write_bytes(content)
        move_file_over(partial, folder / ZIP_NAME)
    except OSError as error:
        partial.unlink(missing_ok=True)
        logger.warning("The copy of %s was not kept: %s", ZIP_NAME, error)


@bp.route("/download/results.zip")
@shows_model_of_the_page
def results_zip():
    """The report, its LaTeX source, and the plots, workbooks and tables of the session.

    The uploaded table is not in the zip. A zip never has the files of two runs: the answer
    is 409 during a run and when a run started or ended while the zip was written.
    """
    session, store = get_session_id(), get_session_storage()
    run = run_of_session(store)
    if jobs.active_training(session):
        return jsonify({"error": RUN_IN_PROGRESS}), HTTP_CONFLICT
    if store.get("data") is None and run is None:
        return jsonify({"error": "The session has no uploaded file and no model yet."}), HTTP_NOT_FOUND
    if request.method == "HEAD":
        # The page asks first whether it gets the file. Nothing is written for that.
        return ""
    try:
        report = build_report(store, ensure_user_vis_dir(), run_with_results=_run_with_results())
        code = code_of_the_run(store) if report.trained else None
        content = write_results_zip(report, code, store.get(PREDICTION_SOURCES_KEY))
    except Exception as error:
        logger.error("The results were not written: %s", error, exc_info=True)
        return jsonify({"error": "The results could not be written."}), HTTP_INTERNAL_SERVER_ERROR
    if jobs.active_training(session) or run_of_session(get_session_storage()) != run:
        return jsonify({"error": RUN_IN_PROGRESS}), HTTP_CONFLICT
    _keep_a_copy(content)
    model = secure_filename(str(report.model or "")) or "exploration"
    name = f"digiterra_results_{model}_{report.made_at:%Y-%m-%d_%H%MUTC}.zip"
    return send_file(io.BytesIO(content), as_attachment=True, download_name=name)

"""Data exploration: auto-detect, correlation matrices, pairplot, sample map."""

import logging
import os
from pathlib import Path

from flask import Blueprint, jsonify, request

from core.constants import HTTP_OK
from core.files import error_text
from core.helpers import ensure_user_vis_dir, with_prefix
from core.model_change import file_marks
from core.state import get_session_storage
from core.table_change import names_columns_of_the_page
from python_scripts.app_exploration import (
    handle_auto_detect_nan_zeros,
    handle_auto_detect_transformers,
    handle_corr,
    handle_pairplot,
    handle_sample_map,
)
from python_scripts.reporting.report import keep_exploration

bp = Blueprint("exploration", __name__)
logger = logging.getLogger(__name__)


def _files_of(result: dict) -> list[str]:
    """The names of the files that the page links to or draws from this answer."""
    addresses = [result.get("pairplot_image"), result.get("image"), *(result.get("correlation_images") or {}).values()]
    names = [str(address).rsplit("/", 1)[-1] for address in addresses if address]
    names += [result.get("coordinates_file"), (result.get("pca") or {}).get("weights_file")]
    if result.get("correlation_images"):
        names += ["correlation_matrices.pdf", "correlation_matrices.xlsx"]
    return [name for name in names if name]


def _answer(handler, store, data, what, kind):
    """The answer of a handler, with a message in place of HTTP 500 when an output file is open.

    On Windows a spreadsheet program or a PDF reader keeps an open file locked, and the
    write that replaces the file fails with "[Errno 13] Permission denied".
    """
    try:
        folder = ensure_user_vis_dir()
        result, status = handler(store, data, folder, with_prefix)
        if status == HTTP_OK:
            result["file_marks"] = file_marks(folder, _files_of(result))
            keep_exploration(store, kind, data, result, result["file_marks"])
        return result, status
    except OSError as error:
        logger.exception("The files of the %s were not written", what)
        folder = Path(str(error.filename)).parent if error.filename else None
        if not isinstance(error, PermissionError) or (folder is not None and not os.access(folder, os.W_OK)):
            return {"error": error_text(error)}, 400
        name = Path(str(error.filename)).name if error.filename else "of the earlier result"
        return (
            {
                "error": f"The file {name} is open in another program. DiGiTerra cannot replace an open file. "
                f"Close the file, then use the {what} again."
            },
            400,
        )


@bp.route("/auto-detect-transformers", methods=["POST"])
@names_columns_of_the_page
def auto_detect_transformers():
    """Auto-detect categorical columns from selected indicators."""
    store = get_session_storage()
    data = request.json or {}
    result, status = handle_auto_detect_transformers(store, data)
    return jsonify(result), status


@bp.route("/auto-detect-nan-zeros", methods=["POST"])
@names_columns_of_the_page
def auto_detect_nan_zeros():
    """Auto-detect NaN or zeros in indicator and target columns."""
    store = get_session_storage()
    data = request.json or {}
    result, status = handle_auto_detect_nan_zeros(store, data)
    return jsonify(result), status


@bp.route("/correlationMatrices", methods=["POST"])
@names_columns_of_the_page
def corr():
    """Generate correlation matrices for numeric columns."""
    store = get_session_storage()
    data = request.json or {}
    result, status = _answer(handle_corr, store, data, "Evaluate button", "evaluate")
    return jsonify(result), status


@bp.route("/pairplot", methods=["POST"])
@names_columns_of_the_page
def pairplot():
    """Generate pairplot visualization for two numeric columns."""
    store = get_session_storage()
    data = request.json or {}
    result, status = _answer(handle_pairplot, store, data, "pairplot", "pairplot")
    return jsonify(result), status


@bp.route("/sample-map", methods=["POST"])
@names_columns_of_the_page
def sample_map():
    """Draw the rows of the file as a PCA or t-SNE map."""
    store = get_session_storage()
    data = request.json or {}
    result, status = _answer(handle_sample_map, store, data, "map", "map")
    return jsonify(result), status

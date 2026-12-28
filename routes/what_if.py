"""What If on the Inference page: the prediction of the session's model for one typed row."""

import logging

from flask import Blueprint, jsonify, request

from core.constants import HTTP_BAD_REQUEST, HTTP_CONFLICT, HTTP_INTERNAL_SERVER_ERROR
from core.helpers import ensure_user_vis_dir
from core.model_change import shows_model_of_the_page
from core.state import get_session_storage
from python_scripts.what_if import ModelChanged, WhatIfError, describe, predict_row

bp = Blueprint("what_if", __name__)
logger = logging.getLogger(__name__)


@bp.route("/what-if", methods=["GET"])
@shows_model_of_the_page
def what_if_fields():
    """The feature columns of the model with their ranges and start values.

    With ?row=N the answer also has the values of file row N of the table of the run.
    """
    store = get_session_storage()
    row = request.args.get("row")
    try:
        file_row = int(row) if row not in (None, "") else None
    except ValueError:
        return jsonify({"error": "The row is a whole number, as in 12."}), HTTP_BAD_REQUEST
    try:
        return jsonify(describe(store, ensure_user_vis_dir(), file_row))
    except WhatIfError as e:
        return jsonify({"error": str(e)}), HTTP_BAD_REQUEST


@bp.route("/what-if", methods=["POST"])
@shows_model_of_the_page
def what_if_predict():
    """Predict one typed row. Nothing is written to the session folder."""
    store = get_session_storage()
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        body = {}
    try:
        return jsonify(
            predict_row(store, ensure_user_vis_dir(), body.get("values"), body.get("curve"), body.get("token"))
        )
    except ModelChanged as e:
        return jsonify({"error": str(e), "model_changed": True}), HTTP_CONFLICT
    except WhatIfError as e:
        return jsonify({"error": str(e)}), HTTP_BAD_REQUEST
    except Exception as e:
        logger.error("Typed row not predicted: %s", e, exc_info=True)
        return jsonify({"error": "The prediction failed. The log has the detail."}), HTTP_INTERNAL_SERVER_ERROR

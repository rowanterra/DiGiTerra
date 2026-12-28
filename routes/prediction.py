"""Prediction (inference) route."""

from flask import Blueprint, current_app, jsonify, request

from core.helpers import allowed_file, ensure_user_vis_dir, normalize_predict_preprocess_mode, with_prefix
from core.model_change import file_marks, run_of_session, shows_model_of_the_page
from core.state import get_session_storage
from python_scripts.app_prediction import run_predict
from python_scripts.reporting.report import keep_prediction

bp = Blueprint("prediction", __name__)


@bp.route("/predict", methods=["POST"])
@shows_model_of_the_page
def predict():
    """Generate predictions using a trained model."""
    store = get_session_storage()
    run = run_of_session(store)
    result, status = run_predict(
        store,
        request,
        current_app.config["UPLOAD_FOLDER"],
        ensure_user_vis_dir(),
        with_prefix,
        allowed_file,
        normalize_predict_preprocess_mode,
    )
    if status == 200:
        result["run_id"] = run
        graphics = ("inference_visualization", "spread_visualization", "map_visualization")
        result["file_marks"] = file_marks(ensure_user_vis_dir(), [result.get(key) for key in graphics])
        keep_prediction(store, run, result)
    return jsonify(result), status

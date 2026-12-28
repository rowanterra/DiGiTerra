"""Model preprocessing route."""

import logging
import uuid

import numpy as np
import pandas as pd
from flask import Blueprint, jsonify, request

from core.constants import COLUMN_NAME_DISPLAY_LENGTH, HTTP_BAD_REQUEST
from core.state import TABLE_ID_KEY, get_session_storage
from core.table_change import names_columns_of_the_page, replaces_table
from python_scripts.preprocessing.detection_limits import PENDING_KEY, apply_pending_rule, describe
from python_scripts.preprocessing.past_values import STORE_KEY as PAST_VALUES_KEY
from python_scripts.preprocessing.past_values import PastValuesSpec, add_past_values, remove_past_columns

bp = Blueprint("preprocess", __name__)
logger = logging.getLogger(__name__)


def _column_letter(index: int) -> str:
    """0 -> A, 25 -> Z, 26 -> AA."""
    letters = ""
    while index >= 0:
        letters = chr(index % 26 + 65) + letters
        index = index // 26 - 1
    return letters


def _bad_column_indices(value, n_cols: int):
    """Return the first unusable column selection, or None when every one is usable.

    A selection is a whole number from 0 to n_cols - 1, alone or in a list. A string,
    a bool, a fraction or a negative number is refused: a negative index would
    silently count from the right-hand end of the file.
    """
    items = value if isinstance(value, (list, tuple)) else [value]
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            return item
        if not 0 <= int(item) < n_cols:
            return item
    return None


@bp.route("/preprocess", methods=["POST"])
@replaces_table
@names_columns_of_the_page
def preprocess():
    """Preprocess data and return selected column names."""
    data = request.json
    if not data:
        return jsonify({"error": "No data provided"}), HTTP_BAD_REQUEST
    if "indicators" not in data or "predictors" not in data or "stratify" not in data:
        return jsonify({"error": "Missing required fields: indicators, predictors, stratify"}), HTTP_BAD_REQUEST

    store = get_session_storage()
    if "data" not in store:
        return jsonify({"error": "No data uploaded. Upload a file first."}), HTTP_BAD_REQUEST

    required_fields = ["indicators", "predictors", "stratify"]
    missing_fields = [f for f in required_fields if f not in data]
    if missing_fields:
        return jsonify({"error": f"Missing required fields: {', '.join(missing_fields)}"}), HTTP_BAD_REQUEST

    # The rule for cells such as "<0.5" is chosen on this page. The upload counted the
    # cells. The replacement is made here, from the cells of the file, so a second
    # request with another rule gives the result of that rule alone.
    detection_note = None
    pending = store.get(PENDING_KEY)
    if pending and pending.get("columns"):
        sent_rule = str(data.get("detectionLimitRule") or "").strip()
        if not sent_rule:
            names = ", ".join(str(c) for c in list(pending["columns"])[:10])
            return jsonify(
                {
                    "error": (
                        f"The file has values below a detection limit in these columns: {names}. "
                        "Select a rule for these values, then continue."
                    ),
                    "detection_limit_count": pending.get("count"),
                }
            ), HTTP_BAD_REQUEST
        try:
            replaced, summary = apply_pending_rule(store, sent_rule)
        except ValueError as e:
            return jsonify({"error": str(e)}), HTTP_BAD_REQUEST
        # Past-value columns are made again from the replaced cells, so a past value
        # is the value that its source column now has.
        earlier = store.get(PAST_VALUES_KEY)
        if earlier and isinstance(earlier.get("spec"), dict):
            try:
                replaced, past_summary = add_past_values(
                    remove_past_columns(replaced, earlier), PastValuesSpec.from_dict(earlier["spec"])
                )
            except (ValueError, TypeError) as e:
                return jsonify(
                    {
                        "error": (
                            f"The past-value columns cannot be made with this rule. {e} "
                            "Select another rule, or remove the past-value columns on Data Exploration."
                        )
                    }
                ), HTTP_BAD_REQUEST
            store[PAST_VALUES_KEY] = past_summary
        store["data"] = replaced
        store[TABLE_ID_KEY] = uuid.uuid4().hex
        store["detection_limits"] = summary
        detection_note = describe(summary)

    df = store["data"]
    n_cols = len(df.columns)
    for field in ("indicators", "predictors"):
        bad = _bad_column_indices(data[field], n_cols)
        if bad is not None:
            return jsonify(
                {
                    "error": (
                        f"{field} has a column selection DiGiTerra cannot use: {bad!r}. The file has {n_cols} "
                        f"columns (A to {_column_letter(n_cols - 1)}). Column letters are written like A-D or A-D,F,H."
                    )
                }
            ), HTTP_BAD_REQUEST
    try:
        selected_indicators = data["indicators"]
        selected_predictors = data["predictors"]
        stratify = data["stratify"]
        if isinstance(selected_predictors, (int, np.integer)):
            selected_predictors = [selected_predictors]
        if isinstance(selected_indicators, (int, np.integer)):
            selected_indicators = [selected_indicators]
        predictor_names = df.columns.take(selected_predictors).tolist()
        indicator_names = df.columns.take(selected_indicators).tolist()
    except (KeyError, IndexError, TypeError):
        try:
            predictor_names = df.columns[selected_predictors].tolist()
            indicator_names = df.columns[selected_indicators].tolist()
        except Exception as e2:
            logger.error("Error in preprocess: %s", e2, exc_info=True)
            n_cols = len(df.columns)
            return jsonify(
                {
                    "error": (
                        f"A selected column is outside the file, which has {n_cols} columns "
                        f"(A to {_column_letter(n_cols - 1)}). Column letters are written like A-D or A-D,F,H."
                    )
                }
            ), HTTP_BAD_REQUEST

    try:
        if isinstance(stratify, (int, np.integer)):
            stratify_name = df.columns.take([stratify]).tolist()[0]
        else:
            stratify_name = df.columns[stratify]
            if isinstance(stratify_name, pd.Index):
                stratify_name = stratify_name.tolist()[0] if len(stratify_name) > 0 else str(stratify_name)
            else:
                stratify_name = str(stratify_name)
    except (KeyError, IndexError, TypeError, ValueError):
        # A stratify value that names no column is a client error, not a server fault.
        return jsonify(
            {"error": f"Stratify selection {stratify!r} does not match a column in this file."}
        ), HTTP_BAD_REQUEST

    output_type = (data.get("outputType") or "").strip()
    # Clustering has no supervised target. Classification stratifies on the class
    # labels, which is what train_test_split's own stratify argument does, so naming
    # the target there is correct rather than a leak. The guard is for regression,
    # where the target is cut into bins and the bins would carry it into the split.
    # The client sends stratify as a bare index or a one-element list; both are checked.
    if output_type not in ("Cluster", "Classifier") and selected_predictors is not None:
        strat_list = stratify if isinstance(stratify, (list, tuple)) else [stratify]
        strat_idx = {int(s) for s in strat_list if isinstance(s, (int, np.integer))}
        pred_raw = selected_predictors if isinstance(selected_predictors, (list, tuple)) else [selected_predictors]
        pred_list = {int(p) for p in pred_raw if isinstance(p, (int, np.integer))}
        if strat_idx & pred_list:
            return jsonify(
                {
                    "error": "The stratify column is the target column, which leaks the target into the split. Select "
                    "a different column."
                }
            ), HTTP_BAD_REQUEST

    store["last_preprocess_request"] = {
        "indicators": selected_indicators,
        "predictors": selected_predictors,
        "stratify": stratify,
    }
    return jsonify(
        {
            "predictors": [str(p)[:COLUMN_NAME_DISPLAY_LENGTH] for p in predictor_names],
            "indicators": [str(i)[:COLUMN_NAME_DISPLAY_LENGTH] for i in indicator_names],
            "stratify": stratify_name[:COLUMN_NAME_DISPLAY_LENGTH] if stratify_name else "",
            "detection_limits_note": detection_note,
        }
    )

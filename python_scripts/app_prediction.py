"""Prediction (inference) handler for DiGiTerra.

Runs the trained model on uploaded data and builds the response for the inference results page.
Invoked by app.py predict route. Receives store, request, and helpers to avoid circular imports.
"""

import json
import logging
import os
import re
import secrets
import shutil
import threading
from pathlib import Path

import numpy as np
import pandas as pd

from core.constants import MAX_CELLS, MAX_FRAME_MB
from core.helpers import (
    ZEROS_IN_FRONT,
    FrameTooLarge,
    clean_upload_name,
    estimate_decoded_bytes,
    parser_error_sentence,
    take_sheet,
    text_file_rows,
    upload_disk_name,
)
from core.state import MemoryBudgetExceeded, get_session_id, reserve_transient
from core.worker import WorkerError, WorkerLimitUnavailable, read_table_isolated
from python_scripts.helpers import (
    _model_for_inference_attrs,
    prediction,
    preprocess_data,
    text_category_columns,
    true_false_category_columns,
)
from python_scripts.plotting.plot_feature_map import MAP_FILE, plot_feature_map
from python_scripts.plotting.plot_predictor_spread import SPREAD_FILE, plot_predictor_spread
from python_scripts.preprocessing.holdout_rows import file_row
from python_scripts.preprocessing.utilities import is_text_column, sort_class_labels_numeric_bins

logger = logging.getLogger(__name__)


_PREDICT_LOCKS: dict = {}
_PREDICT_LOCKS_GUARD = threading.Lock()
KEPT_PREDICTION_FILES = 5
PREDICTION_SOURCES_KEY = "prediction_sources"


def _joined_columns_hint(store, missing) -> str:
    """A sentence for missing columns that a join added to the table of the run, or an empty text."""
    try:
        joins = (store.get("data_fingerprint") or {}).get("joins") or []
        for record in reversed(joins):
            added = {str(c) for c in record.get("added_columns") or []}
            added |= {str(c) for c in (record.get("renamed_columns") or {}).values()}
            from_join = [str(c) for c in missing if str(c) in added]
            if from_join:
                second = (record.get("second_file") or {}).get("filename") or "the second file"
                one = len(from_join) == 1
                return (
                    f" The {'column' if one else 'columns'} {', '.join(from_join)} came from the join with {second}. "
                    "Joined Table CSV on Data Exploration has the columns of both files. A prediction file "
                    f"needs {'this column' if one else 'these columns'} for each of its rows."
                )
    except Exception:
        pass
    return ""


def _session_predict_lock(session_id) -> threading.Lock:
    with _PREDICT_LOCKS_GUARD:
        return _PREDICT_LOCKS.setdefault(str(session_id), threading.Lock())


def _own_predictions_file(user_vis_dir: Path) -> str:
    """Copy predictions.csv to a name of this request and return the name.

    predictions.csv is the file of the newest prediction of the session. A second
    request of the session replaces it, so the download link of a response names a
    copy that no later request writes. The oldest copies are deleted.
    """
    from python_scripts.helpers import last_predictions_file

    name = last_predictions_file()
    if not name or not (user_vis_dir / name).is_file():
        name = f"predictions_{secrets.token_hex(8)}.csv"
        shutil.copyfile(user_vis_dir / "predictions.csv", user_vis_dir / name)
    copies = sorted(user_vis_dir.glob("predictions_*.csv"), key=lambda path: path.stat().st_mtime)
    for old in copies[:-KEPT_PREDICTION_FILES]:
        if old.name != name:
            old.unlink(missing_ok=True)
    return name


def run_predict(store: dict, request, upload_folder: str, user_vis_dir: Path, *args, **kwargs):
    """Run one prediction of a session at a time.

    The prediction writes predictions.csv in the session folder and reads the file to
    build the response. Before 2026-12-22 two requests of one session at the same time
    could both answer with the rows of the request that wrote last.
    """
    with _session_predict_lock(getattr(store, "session_id", None) or get_session_id()):
        from python_scripts import helpers as _helpers

        _helpers._LAST_PREDICTIONS_FILE.set(None)
        result, status = _run_predict(store, request, upload_folder, user_vis_dir, *args, **kwargs)
        if status == 200 and isinstance(result, dict) and "results" in result:
            try:
                name = _own_predictions_file(Path(user_vis_dir))
                result["results_file"] = name
                result["results"] = result["results"].replace("predictions.csv", name)
                # The workbook of these rows states the file and the model on its first sheet.
                # The newest prediction is last, and as many entries stay as there are copies.
                sources = dict(store.get(PREDICTION_SOURCES_KEY) or {})
                sources.pop(name, None)
                sources[name] = {
                    "file": clean_upload_name(request.files["predictFile"].filename),
                    "model": store.get("model_name"),
                }
                store[PREDICTION_SOURCES_KEY] = dict(list(sources.items())[-KEPT_PREDICTION_FILES:])
            except OSError as e:
                logger.warning("No copy of the predictions file was written: %s", e)
        return result, status


def _run_predict(
    store: dict,
    request,
    upload_folder: str,
    user_vis_dir: Path,
    with_prefix_fn,
    allowed_file_fn,
    normalize_preprocess_mode_fn,
):
    """Run prediction on uploaded file and build response.

    Returns (response_dict, status_code). On error, response_dict has 'error' key.
    """
    if "predictFile" not in request.files:
        return ({"error": "The request has no file. Select a file and upload it again."}, 400)
    file = request.files["predictFile"]
    if file.filename == "":
        return ({"error": "No file is selected. Select a file and click Upload."}, 400)
    if not allowed_file_fn(file.filename):
        return (
            {"error": "DiGiTerra cannot read this file type. Use a .csv, .tsv, .txt, .xlsx, .xlsm, or .parquet file."},
            400,
        )
    safe_filename_str = clean_upload_name(file.filename)
    stored_filename = upload_disk_name(file.filename)
    filepath = os.path.join(upload_folder, stored_filename)
    # A cleaning program can remove the folder while the application is open.
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    file.save(filepath)
    # The total held by the server is checked before the parse, as for an upload.
    try:
        reserve_transient(get_session_id(), estimate_decoded_bytes(filepath))
    except MemoryBudgetExceeded as e:
        os.remove(filepath)
        return ({"error": str(e)}, 429)
    except Exception as e:  # unreadable container; the parser gives the specific message
        logger.debug("Decoded-size estimate unavailable for %s: %s", stored_filename, e)
    try:
        data = read_table_isolated(filepath, max_cells=MAX_CELLS, max_frame_mb=MAX_FRAME_MB)
        take_sheet(data)
        file_rows = text_file_rows(filepath, len(data))
    except FrameTooLarge as e:
        return ({"error": str(e)}, 400)
    except WorkerLimitUnavailable as e:
        logger.error("Isolated parse unavailable on this platform: %s", e)
        return (
            {
                "error": "DiGiTerra did not read the prediction file. This installation cannot apply "
                "a memory limit to the parse. Ask the operator to run the server profile on a "
                "platform whose kernel applies RLIMIT_AS. Linux and the BSDs apply it."
            },
            500,
        )
    except WorkerError as e:
        return ({"error": f"DiGiTerra cannot read the file within the limits for one upload. {e}"}, 400)
    except pd.errors.EmptyDataError:
        return ({"error": "The file is empty. Upload a file that contains data."}, 400)
    except pd.errors.ParserError as e:
        logger.error("Parsing error: %s", e)
        return ({"error": parser_error_sentence(e)}, 400)
    except Exception as e:
        logger.error("Error reading file: %s", e, exc_info=True)
        return ({"error": "DiGiTerra cannot read the file. Save the file again from a spreadsheet program."}, 400)
    finally:
        # Read once into memory; the copy on disk has no further use.
        try:
            os.remove(filepath)
        except OSError:
            logger.debug("Temporary prediction upload already removed or unavailable: %s", filepath)
    if data.empty:
        return ({"error": "The file has no data rows. Upload a file that contains data."}, 400)
    # The new rows get the detection-limit rule of the training file in every feature
    # column, so "<0.5" means the same number in both files. A feature column that had
    # no such cell in the training file follows the same rule. The rule comes from the
    # inference settings, which a bundle also stores.
    # Cells such as "#DIV/0!" or "--" in a column of numbers are read as blanks, as at upload.
    from python_scripts.preprocessing.missing_codes import (
        blank_missing_codes,
        blank_number_codes,
        describe_missing_codes,
    )
    from python_scripts.preprocessing.read_as_number import apply_recorded

    data = apply_recorded(data, (store.get("inference_config") or {}).get("read_as_number"))
    data, missing_codes = blank_missing_codes(data)
    # A number such as -999 is a blank here when the training run read it as one.
    data, number_code_cells = blank_number_codes(data, (store.get("inference_config") or {}).get("number_codes"))
    missing_codes_note = describe_missing_codes(missing_codes)
    training_limits = store.get("detection_limits") or {}
    limit_rule = (store.get("inference_config") or {}).get("detection_limit_rule") or training_limits.get("rule")
    detection_limits_note = None
    if limit_rule and limit_rule != "text":
        from python_scripts.preprocessing.detection_limits import apply_detection_limits, describe

        limit_columns = set(training_limits.get("columns") or {})
        limit_columns |= {str(c) for c in (store.get("inference_config") or {}).get("indicator_names") or []}
        data, new_limits = apply_detection_limits(data, limit_rule, columns=limit_columns)
        detection_limits_note = describe(new_limits)
    if data.columns.duplicated().any():
        logger.warning("Duplicate column names detected in prediction file. Renaming duplicates.")
        new_columns = []
        seen = {}
        for col in data.columns:
            if col in seen:
                seen[col] += 1
                new_columns.append(f"{col}.{seen[col]}")
            else:
                seen[col] = 0
                new_columns.append(col)
        data.columns = new_columns
    if "model" not in store or store["model"] is None:
        return ({"error": "DiGiTerra has no trained model. Train a model, then run the prediction again."}, 400)
    if "feature_order" not in store or not store["feature_order"]:
        return (
            {"error": "DiGiTerra has no recorded feature order. Train a model, then run the prediction again."},
            400,
        )
    # A cluster model without a prediction step cannot assign new rows. The message names the model.
    if store.get("model_type") == "cluster":
        from python_scripts.helpers import no_predict_step_message

        refusal = no_predict_step_message(store["model"])
        if refusal:
            return ({"error": refusal}, 400)
    # A model with past-value features: the file gets the same columns from its own
    # earlier rows, by the time column and the site column of the training table.
    past_values_note = None
    past_cfg = (store.get("inference_config") or {}).get("past_values") or None
    file_columns = data.columns.tolist()
    if past_cfg:
        from python_scripts.preprocessing.past_values import prepare_prediction_table

        try:
            data, past_values_note = prepare_prediction_table(data, past_cfg, list(store["feature_order"]))
        except ValueError as e:
            return ({"error": str(e)}, 400)
        except (KeyError, TypeError, AttributeError):
            # The record of a model file from another copy can state settings that are not past-value settings.
            return (
                {
                    "error": "The past-value settings in the record of this model cannot be read, and DiGiTerra "
                    "cannot make the past-value columns. Train the model again, or ask the sender for a new file."
                },
                400,
            )
    rows_to_score = len(data)
    df = prepare_new_rows(store, data, normalize_preprocess_mode_fn, file_columns)
    if len(df) == 0:
        return (
            {
                "error": "No rows of the prediction file can be scored. Each row has a blank in a feature of the "
                "model, and the settings of the training run remove such a row. "
                "Fill the blanks, then upload the file again."
            },
            400,
        )
    try:
        required_features = list(store["feature_order"])
        missing = sorted(set(required_features) - set(df.columns))
        if missing:
            return (
                {
                    "error": f"The prediction file has no column for these features. {missing}. "
                    "Add the columns, then upload the file again." + _joined_columns_hint(store, missing)
                },
                400,
            )
        # A model loaded from a file was trained on a table that this session does not
        # have, so the kinds of its columns come from the record in the file.
        loaded = store.get("imported_manifest") is not None
        problem = _feature_value_problem(
            df, required_features, None if loaded else store.get("data"), kinds=recorded_kinds(store)
        )
        if problem:
            return ({"error": problem}, 400)
        y_scaler = store.get("y_scaler", None)
        target_names = store.get("predictor_names", None)
        if target_names is not None and hasattr(target_names, "tolist"):
            target_names = target_names.tolist()
        from python_scripts.preprocessing.target_transform import reset_limited_count

        reset_limited_count()
        left_out_note = None
        if len(df) < rows_to_score:
            left_out_note = _name_the_scored_rows(store, df, rows_to_score, file_rows, bool(past_values_note))
        prediction(
            df,
            best_model=store["model"],
            training_features=required_features,
            X_scaler=store.get("X_scaler", None),
            y_scaler=y_scaler,
            feature_order=required_features,
            target_names=target_names,
            applicability=store.get("applicability"),
            conformal=store.get("conformal"),
            model_type=store.get("model_type"),
        )
        from python_scripts.helpers import get_last_capped_cells
        from python_scripts.models.regression_models.train_radius_neighbors_regressor import fallback_count
        from python_scripts.preprocessing.target_transform import limited_count

        # Notes on how the predictions of this request were made. Each is one sentence.
        prediction_notes = []
        if left_out_note:
            prediction_notes.append(left_out_note)
        if missing_codes_note:
            prediction_notes.append(missing_codes_note)
        if number_code_cells:
            cells = "1 cell" if number_code_cells == 1 else f"{number_code_cells:,} cells"
            prediction_notes.append(
                f"The training run read numbers such as -999 as blanks, and {cells} of this file got the same reading."
            )
        if limited_count():
            prediction_notes.append(
                f"The conversion from the logarithm limited {limited_count()} predicted values to 1e300 or 1e-300. "
                "Such a prediction is outside any measured range."
            )
        if fallback_count(store.get("model")):
            prediction_notes.append(
                f"{fallback_count(store.get('model'))} rows had no training row inside the radius. The prediction "
                "for such a row is the value of the nearest training row."
            )

        capped_cells = get_last_capped_cells()
        outlier_capping_note = (
            f"Outlier capping of the training run limited {capped_cells} feature "
            f"{'value' if capped_cells == 1 else 'values'} in the new rows to the bounds of the training rows."
            if capped_cells
            else None
        )
        from python_scripts.helpers import last_predictions_file

        # The file of this request. predictions.csv is not read, because another program
        # can have it open, and it then has the rows of an earlier request.
        pred_path = user_vis_dir / (last_predictions_file() or "predictions.csv")
        applicability_summary = None
        uncertainty_summary = None
        summary = []
        predictions_preview = {}
        pred_df = None
        pred_cols = []
        if pred_path.exists():
            try:
                pred_df = _read_predictions(pred_path, store)
                if "unseen_category_columns" in pred_df.columns:
                    unseen = pred_df["unseen_category_columns"].fillna("").astype(str)
                    count = int(unseen.str.len().gt(0).sum())
                    names = sorted({n for cell in unseen for n in cell.split(", ") if n})
                    if count:
                        unseen_note = (
                            f"{count} {'row has' if count == 1 else 'rows have'} a category that the training rows "
                            f"do not have, in: {', '.join(names)}. The model reads such a value as none of its "
                            "categories. The column unseen_category_columns of the file names the columns of each row."
                        )
                        prediction_notes.append(unseen_note)
                from python_scripts.what_if import outside_target_range, target_ranges

                for entry in outside_target_range(pred_df, target_ranges(store, user_vis_dir)):
                    prediction_notes.append(
                        f"{entry['rows']} of {len(pred_df)} predictions of {entry['name']} "
                        f"{'is' if entry['rows'] == 1 else 'are'} outside the range of "
                        f"the model development file ({entry['min']:.6g} to {entry['max']:.6g})."
                    )
                # How many of these predictions rest on data the model has seen.
                if "novel_row" in pred_df.columns:
                    out_of_range = pred_df.get("out_of_range_columns")
                    applicability_summary = {
                        "rows": int(len(pred_df)),
                        "novel": int(pred_df["novel_row"].fillna(False).astype(bool).sum()),
                        "out_of_range": (
                            int(out_of_range.fillna("").astype(str).str.len().gt(0).sum())
                            if out_of_range is not None
                            else 0
                        ),
                    }
                # An interval half-width, or the least confident class probability.
                lower = [c for c in pred_df.columns if c.startswith("lower_90")]
                upper = [c for c in pred_df.columns if c.startswith("upper_90")]
                if lower and upper:
                    widths = (pred_df[upper[0]] - pred_df[lower[0]]) / 2.0
                    uncertainty_summary = {
                        "kind": "interval",
                        "half_width": float(widths.dropna().iloc[0]) if widths.notna().any() else None,
                        "coverage": 90,
                        "units": str(store.get("inference_config", {}).get("units") or ""),
                    }
                    stored = store.get("conformal")
                    if getattr(stored, "scale", "linear") == "log10" and stored.half_width:
                        # The interval of a log model is a factor of the prediction, not a width.
                        uncertainty_summary["kind"] = "interval_factor"
                        uncertainty_summary["factor"] = float(10.0 ** next(iter(stored.half_width.values())))
                elif "max_probability" in pred_df.columns:
                    lowest = pd.to_numeric(pred_df["max_probability"], errors="coerce").dropna()
                    uncertainty_summary = {
                        "kind": "probability",
                        "lowest": float(lowest.min()) if not lowest.empty else None,
                    }
                pred_cols = [c for c in pred_df.columns if c.startswith("Predicted_")]
                for col in pred_cols:
                    s = pred_df[col]
                    # A cluster label is a category, so a clustering run is counted per
                    # cluster rather than summarized as a number.
                    # A class label is a category too, also when the labels are numbers.
                    is_cluster = store.get("model_type") in ("cluster", "classification")
                    if pd.api.types.is_numeric_dtype(s) and not is_cluster:
                        q = s.quantile([0.25, 0.5, 0.75]).tolist()
                        summary.append(
                            {
                                "column": col,
                                "n": int(s.count()),
                                "min": float(s.min()) if s.count() else None,
                                "max": float(s.max()) if s.count() else None,
                                "mean": float(s.mean()) if s.count() else None,
                                "std": float(s.std()) if s.count() and len(s) > 1 else None,
                                "25": float(q[0]) if len(q) > 0 else None,
                                "50": float(q[1]) if len(q) > 1 else None,
                                "75": float(q[2]) if len(q) > 2 else None,
                                "100": float(s.max()) if s.count() else None,
                            }
                        )
                        predictions_preview[col] = s.dropna().head(200).tolist()
                    else:
                        vc = s.value_counts()
                        summary.append(
                            {
                                "column": col,
                                "n": int(s.count()),
                                "value_counts": [{"value": str(k), "count": int(v)} for k, v in vc.items()],
                            }
                        )
                        predictions_preview[col] = s.dropna().head(200).tolist()
            except Exception as e:
                logger.warning("Could not build prediction summary: %s", e)
        # A check against measured values, when the file carries them. The person
        # decides: a file with the target column, or the target name followed by
        # _measured, _true or _actual, is scored; a file without one is scored
        # blind, and the reply names the column that would have made the check.
        check = _score_against_measured(
            pred_df, target_names, store.get("model_type", "regression"), class_names_of(store.get("model"))
        )
        training_visualization = store.get("training_visualization")
        if training_visualization and not (user_vis_dir / training_visualization).exists():
            training_visualization = None
        training_visualization_version = store.get("training_visualization_version")
        model_type = store.get("model_type", "regression")
        training_target_summary = None
        try:
            summary_path = user_vis_dir / "training_target_summary.json"
            if summary_path.exists():
                with open(summary_path) as f:
                    training_target_summary = json.load(f)
        except Exception as e:
            logger.debug("Could not read training target summary: %s", e)
        inference_visualization = None
        inference_visualization_version = None
        if (
            model_type == "regression"
            and pred_df is not None
            and pred_cols
            and (user_vis_dir / "training_plot_data.json").exists()
        ):
            try:
                with open(user_vis_dir / "training_plot_data.json") as f:
                    plot_data = json.load(f)
                first_col = pred_cols[0]
                rows = pred_df[pred_df[first_col].notna()]
                inference_pred = pd.to_numeric(rows[first_col], errors="coerce").values.ravel()
                measured = None
                if check and check.get("found") and check.get("column") in rows.columns:
                    measured = pd.to_numeric(rows[check["column"]], errors="coerce").values
                lower_cols = [c for c in rows.columns if c.startswith("lower_90")]
                upper_cols = [c for c in rows.columns if c.startswith("upper_90")]
                lower = pd.to_numeric(rows[lower_cols[0]], errors="coerce").values if lower_cols else None
                upper = pd.to_numeric(rows[upper_cols[0]], errors="coerce").values if upper_cols else None
                if len(inference_pred) > 0:
                    from python_scripts.plotting.visualize_predictions import plot_inference_pred_vs_actual

                    out_path = user_vis_dir / "inference_pred_vs_actual_1.png"
                    plot_inference_pred_vs_actual(
                        plot_data["y_train_actual"],
                        plot_data["y_train_pred"],
                        plot_data["y_test_actual"],
                        plot_data["y_test_pred"],
                        inference_pred,
                        plot_data["target_name"],
                        plot_data.get("units", ""),
                        plot_data.get("model_name", "Model"),
                        out_path,
                        inference_measured=measured,
                        inference_lower=lower,
                        inference_upper=upper,
                    )
                    inference_visualization = "inference_pred_vs_actual_1.png"
                    inference_visualization_version = str(int(__import__("time").time() * 1000))
            except Exception as e:
                logger.debug("Could not regenerate inference plot: %s", e)
        # The spread of every predictor in the training rows against the rows just
        # predicted, with the rows the novelty detector marked drawn as points.
        spread_visualization = None
        spread_visualization_version = None
        if pred_df is not None and (user_vis_dir / SPREAD_FILE).exists():
            try:
                novel = pred_df["novel_row"] if "novel_row" in pred_df.columns else None
                out_path = user_vis_dir / "predictor_spread.png"
                if plot_predictor_spread(user_vis_dir / SPREAD_FILE, pred_df, novel, out_path) is not None:
                    spread_visualization = "predictor_spread.png"
                    spread_visualization_version = str(int(__import__("time").time() * 1000))
            except Exception as e:
                logger.debug("Could not draw the predictor spread: %s", e)
        # The new rows on the first two principal components of the training features.
        map_visualization = None
        map_visualization_version = None
        if pred_df is not None and (user_vis_dir / MAP_FILE).exists():
            try:
                novel = pred_df["novel_row"] if "novel_row" in pred_df.columns else None
                out_path = user_vis_dir / "feature_map.png"
                if plot_feature_map(user_vis_dir / MAP_FILE, pred_df, novel, out_path) is not None:
                    map_visualization = "feature_map.png"
                    map_visualization_version = str(int(__import__("time").time() * 1000))
            except Exception as e:
                logger.debug("Could not draw the feature map: %s", e)
        # A model opened from a model file has no training rows in this session, so none
        # of the graphics above exist. These use the ranges of the run record and the new rows.
        file_model_graphics = []
        if pred_df is not None and store.get("imported_manifest") is not None:
            if not (map_visualization or spread_visualization or inference_visualization):
                from python_scripts.plotting.plot_file_model import draw_file_model_graphics

                version = str(int(__import__("time").time() * 1000))
                file_model_graphics = [
                    {**g, "version": version}
                    for g in draw_file_model_graphics(
                        user_vis_dir, store.get("imported_manifest"), pred_df, model_type, check
                    )
                ]
        filename = safe_filename_str[:31]
        if len(safe_filename_str) > 30:
            filename += "..."
        return (
            {
                "results": with_prefix_fn("/download/predictions.csv"),
                "file_model_graphics": file_model_graphics,
                "spread_visualization": spread_visualization,
                "spread_visualization_version": spread_visualization_version,
                "map_visualization": map_visualization,
                "map_visualization_version": map_visualization_version,
                "filename": filename,
                "summary": summary,
                "check": check,
                "applicability_summary": applicability_summary,
                "uncertainty_summary": uncertainty_summary,
                "detection_limits_note": detection_limits_note,
                "past_values_note": past_values_note,
                "outlier_capping_note": outlier_capping_note,
                "prediction_notes": prediction_notes,
                "predictions_preview": predictions_preview,
                "model_type": model_type,
                "training_visualization": training_visualization,
                "training_visualization_version": training_visualization_version,
                "training_target_summary": training_target_summary,
                "inference_visualization": inference_visualization,
                "inference_visualization_version": inference_visualization_version,
            },
            200,
        )
    except IndexError as e:
        # Categorical Naive Bayes with no scaling looks each value up as a category code.
        # A code above the codes of the training file has no place in the table of counts.
        model = store.get("model")
        inner = getattr(model, "estimator", model)
        if type(inner).__name__ == "CategoricalNB":
            return (
                {
                    "error": "The prediction file has a category code above the largest code of the training "
                    "file in a feature column. Categorical Naive Bayes with scaling set to None predicts only "
                    "for the codes that the training file has. Fix the value, or train the model with a scaler."
                },
                400,
            )
        logger.error("Error in prediction: %s", e, exc_info=True)
        return ({"error": "The prediction failed. The log has the detail."}, 500)
    except ValueError as e:
        # The estimator refuses blank or infinite input with a ValueError; that is the
        # file's fault, so it is a 400 that names the columns, not a server error.
        blank_msg = _blank_cells_message(df, list(store.get("feature_order") or []), number_code_cells)
        if blank_msg and "NaN" in str(e):
            return ({"error": blank_msg}, 400)
        if "infinity" in str(e) or "too large" in str(e):
            return (
                {
                    "error": "The prediction file has a value too large for the model (infinite or beyond float64). "
                    "Fix the cell, then upload the file again."
                },
                400,
            )
        if "could not convert string to float" in str(e):
            # A record from before 0.4 does not state which columns are numbers.
            cell = str(e).split("float:", 1)[-1].strip()[:40]
            return (
                {
                    "error": f"The prediction file has text where the model expects a number: {cell}. "
                    "Fix the cell, then upload the file again."
                },
                400,
            )
        logger.error("Error in predict: %s", e, exc_info=True)
        return ({"error": str(e) or "An error occurred during prediction."}, 500)
    except Exception as e:
        logger.error("Error in predict: %s", e, exc_info=True)
        err_msg = str(e) if e else "An error occurred during prediction."
        return ({"error": err_msg}, 500)


def _name_the_scored_rows(store: dict, df: pd.DataFrame, rows: int, file_rows, past_values: bool) -> str:
    """A sentence about the rows that the settings of the run leave out of the predictions.

    The rows that stay get a first column with their row in the file, so that the two files
    can be joined. The rows of a table with past values are not those of the file, so they get none.
    """
    config = store.get("inference_config") or {}
    blanks = str(config.get("drop_missing") or "none") != "none" and config.get("impute_strategy") in (None, "none")
    zeros = str(config.get("drop_zero") or "none") != "none" and config.get("zero_handle") in (None, "drop")
    reason = "a blank or a zero" if blanks and zeros else "a zero" if zeros else "a blank"
    left_out = rows - len(df)
    note = (
        f"{left_out:,} of {rows:,} rows {'has' if left_out == 1 else 'have'} no prediction, because the settings of "
        f"the training run leave out a row with {reason} in a feature."
    )
    if past_values or not df.index.is_unique:
        return note
    name = "file_row"
    while name in df.columns:
        name += "_"
    df.insert(0, name, [file_row(label, file_rows) for label in df.index])
    return note + f" The column {name} of the predictions has the row of each prediction in the uploaded file."


def prepare_new_rows(
    store: dict, data: pd.DataFrame, normalize_preprocess_mode_fn, file_columns: list | None = None
) -> pd.DataFrame:
    """Apply the blank and zero settings of the training run to new rows.

    The prediction of a file and the prediction of one typed row both read the rows
    through this step, so a setting of the run has one effect in both. file_columns
    has the columns of the file before past-value columns were added. The settings
    apply to the feature columns in that list and to the past-value feature columns.
    """
    if file_columns is None:
        file_columns = data.columns.tolist()
    data = numbers_where_the_model_expects_numbers(store, data)
    infer_cfg = store.get("inference_config", {})
    indicator_names = infer_cfg.get("indicator_names")
    drop_missing = normalize_preprocess_mode_fn(infer_cfg.get("drop_missing", "none"))
    impute_strategy = infer_cfg.get("impute_strategy", "none")
    drop_zero = normalize_preprocess_mode_fn(infer_cfg.get("drop_zero", "none"))
    zero_handle = infer_cfg.get("zero_handle")
    if zero_handle is None:
        zero_handle = "drop" if drop_zero != "none" else "none"
    elif isinstance(zero_handle, str) and zero_handle in {"0", "0.01"}:
        zero_handle = float(zero_handle)
    if drop_zero == "none":
        zero_handle = "none"
    if impute_strategy in {"0", "0.01"}:
        impute_strategy = float(impute_strategy)
    preprocess_indicator_cols = None
    data, set_aside = _without_measured_targets(store, data)
    file_columns = [c for c in file_columns if c not in set_aside]
    if indicator_names:
        # The past-value columns are features of the run, so the blank and zero settings
        # apply to them as they did in training, although the file does not have them.
        made = set((infer_cfg.get("past_values") or {}).get("new_columns") or [])
        preprocess_indicator_cols = [
            c for c in indicator_names if c in file_columns or (c in made and c in data.columns)
        ]
    if not preprocess_indicator_cols:
        preprocess_indicator_cols = list(file_columns)
    df = preprocess_data(
        data,
        target_cols=None,
        indicator_cols=preprocess_indicator_cols,
        drop_missing=drop_missing,
        impute_strategy=impute_strategy,
        drop_zero=drop_zero,
        zero_handle=zero_handle,
        fill_values=store.get("impute_fill_values") or None,
        zero_fill_values=store.get("zero_fill_values") or None,
        class_cols=infer_cfg.get("encoded_columns"),
    )
    for name, (position, values) in set_aside.items():
        df.insert(min(position, df.shape[1]), name, values.loc[df.index])
    return df


def _without_measured_targets(store: dict, data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The rows without the columns of measured target values, and those columns with their positions.

    The blank and zero settings with the scope "all columns" would fill a blank measurement
    with a value that is then scored as a measurement, or leave a row without a prediction
    because its target is not measured yet. The columns go back as the file has them.
    """
    targets = store.get("predictor_names")
    measured = set(_measured_names([] if targets is None else list(targets)))
    measured -= {str(c) for c in store.get("feature_order") or []}
    if data.columns.has_duplicates or not data.index.is_unique:
        return data, {}
    found = {c: (i, data[c]) for i, c in enumerate(data.columns) if c in measured}
    return (data.drop(columns=list(found)), found) if found else (data, {})


def _cell_as_text(value):
    """A number as the cell of a file shows it: 123 for 123 and for 123.0. A blank stays a blank."""
    if value is None or (isinstance(value, float) and value != value):
        return value
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return repr(number)


def recorded_kinds(store: dict) -> dict | None:
    """The column kinds of the record, with the kind category for encoded text and encoded True/False with blanks."""
    kinds = dict(store.get("input_kinds") or {})
    model = store.get("model")
    for name in text_category_columns(model) | true_false_category_columns(model):
        kinds[name] = "category"
    return kinds or None


def _text_in_the_model(name: str, table, text_levels: dict) -> bool:
    """True when the column of the model development table, or of the record of a model file, has text."""
    if table is not None and hasattr(table, "columns") and name in table.columns:
        column = table[name]
        if isinstance(column, pd.DataFrame) or not is_text_column(column):
            return False
        cells = column.dropna()
        return bool(len(cells)) and all(isinstance(c, str) for c in cells.iloc[:200])
    return bool(text_levels.get(name))


def _cell_as_true_false(value):
    """True or False for a cell that states one of them, as a word or as 1 and 0, or else the cell as it is."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return {"true": True, "false": False}.get(value.strip().lower(), value)
    if isinstance(value, (int, float, np.number)) and value in (0, 1):
        return bool(value)
    return value


def numbers_where_the_model_expects_numbers(store: dict, data: pd.DataFrame) -> pd.DataFrame:
    """Read a text column of new rows as numbers when the model had numbers in that column.

    The reader keeps a column with a cell such as 007 as text. A model of an earlier
    version, or a model whose development file had no such cell, has numbers in the
    column. The column is changed only when each of its cells is a number, so 007
    is 7 for that model. A column with other text stays, and the check of the
    values then names its cells.
    """
    features = [str(c) for c in store.get("feature_order") or []]
    loaded = store.get("imported_manifest") is not None
    table = None if loaded else store.get("data")
    kinds = recorded_kinds(store) or {}
    encoded_text = text_category_columns(store.get("model"))
    encoded_true_false = true_false_category_columns(store.get("model"))
    text_levels = {}
    if loaded:
        for record in (store.get("imported_manifest") or {}).get("inputs") or []:
            if isinstance(record, dict) and record.get("kind") == "category":
                levels = record.get("levels") or []
                text_levels[str(record.get("name"))] = bool(levels) and all(isinstance(v, str) for v in levels)
    out = data
    for name in features:
        if name not in data.columns or isinstance(data[name], pd.DataFrame):
            continue
        if name in encoded_true_false:
            if out is data:
                out = data.copy()
            out[name] = data[name].map(_cell_as_true_false).astype(object)
            continue
        if pd.api.types.is_numeric_dtype(data[name]):
            # The reverse case. The model has text in the column, such as the IDs 007 and 123, and
            # the new file has no cell with a zero in front, so its column is numbers. 123 is then
            # the text 123, as the cell of the file reads.
            if not pd.api.types.is_bool_dtype(data[name]) and (
                name in encoded_text or _text_in_the_model(name, table, text_levels)
            ):
                if out is data:
                    out = data.copy()
                out[name] = data[name].map(_cell_as_text).astype(object)
            continue
        numeric = name not in encoded_text and (
            kinds.get(name) == "number"
            or (
                table is not None
                and hasattr(table, "columns")
                and name in table.columns
                and pd.api.types.is_numeric_dtype(table[name])
            )
        )
        if not numeric:
            continue
        values = data[name]
        if isinstance(values, pd.DataFrame):
            continue
        coerced = pd.to_numeric(values, errors="coerce")
        if not (coerced.isna() & values.notna()).any():
            if out is data:
                out = data.copy()
            out[name] = coerced
    return out


def _feature_value_problem(df, required_features, training_frame, kinds: dict | None = None) -> str | None:
    """Describe values in the prediction file the model cannot take, or return None.

    A column that was numeric in the training file must be numeric here, and a
    blank reaches the model only when the model accepts blanks. Without this check
    the estimator's own message came back as a server error (probe of 2026-12-18).
    """
    numeric_in_training = set()
    if training_frame is not None and hasattr(training_frame, "columns"):
        numeric_in_training = {
            c
            for c in required_features
            if c in training_frame.columns and pd.api.types.is_numeric_dtype(training_frame[c])
        }
    if kinds:
        numeric_in_training |= {c for c in required_features if kinds.get(str(c)) == "number"}
    text_cells = []
    for col in required_features:
        if col not in numeric_in_training or col not in df.columns:
            continue
        values = df[col]
        if pd.api.types.is_numeric_dtype(values):
            continue
        coerced = pd.to_numeric(values, errors="coerce")
        bad = values[coerced.isna() & values.notna()]
        if len(bad):
            rows = ", ".join(str(int(i) + 2) for i in bad.index[:5])
            text_cells.append(f"'{col}' (file rows {rows}: {str(bad.iloc[0])[:20]!r})")
    if text_cells:
        return (
            "The prediction file has text where the model expects numbers: "
            + "; ".join(text_cells[:5])
            + ". Fix those cells, then upload the file again."
        )
    return None


def _blank_cells_message(df, required_features, code_cells: int = 0) -> str | None:
    """Name the feature columns that hold blanks, for a model that cannot take them.

    code_cells is the count of cells with a number such as -999 that were read as blanks.
    """
    blanks = [(c, int(df[c].isna().sum())) for c in required_features if c in df.columns and df[c].isna().any()]
    if not blanks:
        return None
    listed = "; ".join(f"'{c}' ({n} blank)" for c, n in blanks[:5])
    codes = ""
    if code_cells:
        cells = "1 cell has" if code_cells == 1 else f"{code_cells} cells have"
        codes = f"In the file, {cells} a number such as -999, which the training run read as a blank. "
    return (
        f"The prediction file has blank cells in {listed}, and this model cannot predict from a blank. {codes}"
        "Fill the cells, remove those rows, or train with a missing-value option, then run the prediction again."
    )


def _measured_names(targets: list) -> list[str]:
    """The names under which a prediction file can have the measured values of the targets."""
    return [name for t in targets or ["Target"] for name in (t, f"{t}_measured", f"{t}_true", f"{t}_actual")]


def _read_predictions(path, store: dict) -> pd.DataFrame:
    """The prediction file as a table. The classes of a classification run stay text.

    Read as numbers, the classes 001 and 010 become 1 and 10, and a column with a blank gives 1.0.
    """
    table = pd.read_csv(path)
    if store.get("model_type") != "classification":
        return table
    targets = store.get("predictor_names")
    measured = set(_measured_names([] if targets is None else [str(t) for t in targets]))
    classes = [i for i, c in enumerate(table.columns) if c.startswith("Predicted_") or c in measured]
    if classes:
        text = pd.read_csv(path, usecols=classes, dtype=str)
        for place, position in enumerate(classes):
            table.isetitem(position, text.iloc[:, place].astype(object))
    return table


def class_names_of(model) -> list[str]:
    """The names that the run gave to the classes, or an empty list for a model without such a record."""
    names = getattr(_model_for_inference_attrs(model), "_digiterra_int_to_label", None) if model is not None else None
    return [str(name) for name in names.values()] if isinstance(names, dict) else []


def _as_the_model_names_it(text: str, names: list[str]) -> str:
    """The class name of the model for a measured cell, or the cell as it is.

    A column with a blank reads the class 1 as 1.0, in the training file or in the new file.
    A name with a zero in front, such as 001, is a text and is equal to the text 001 only.
    """
    if text in names or re.match(ZEROS_IN_FRONT, text):
        return text
    try:
        number = float(text)
    except ValueError:
        return text
    for name in names:
        try:
            if not re.match(ZEROS_IN_FRONT, name) and float(name) == number:
                return name
        except ValueError:
            continue
    return text


def _score_against_measured(pred_df, target_names, model_type, class_names=()):
    """Score Predicted_* columns against a measured column in the scored file, if any.

    Returns a dict for the page: found=False with the column names that would be
    read, or found=True with the metrics. Regression: R2, RMSE, MAE and the count.
    Classification: accuracy, macro F1, and a confusion table over the union of
    labels. Rows with a blank on either side are left out and counted.
    """
    names = list(target_names) if target_names else []
    candidates = _measured_names(names)
    if pred_df is None:
        return {"found": False, "accepted": candidates}
    pred_cols = [c for c in pred_df.columns if c.startswith("Predicted_")]
    if len(pred_cols) != 1:
        return {"found": False, "accepted": candidates}
    truth_col = next((c for c in candidates if c in pred_df.columns), None)
    if truth_col is None:
        return {"found": False, "accepted": candidates}
    y_true = pred_df[truth_col]
    y_pred = pred_df[pred_cols[0]]
    keep = y_true.notna() & y_pred.notna()
    n_dropped = int((~keep).sum())
    y_true, y_pred = y_true[keep], y_pred[keep]
    out = {"found": True, "column": truth_col, "n": int(len(y_true)), "dropped": n_dropped}
    if int(len(y_true)) < 2:
        out["error"] = "Fewer than two rows carry both a prediction and a measured value."
        return out
    if model_type == "regression" and pd.api.types.is_numeric_dtype(y_pred):
        yt = pd.to_numeric(y_true, errors="coerce")
        ok = yt.notna()
        # A measured cell that is not a number, such as "<0.5", has no value to score.
        # The row is left out, counted with the blank rows, and counted on its own.
        not_numeric = int((~ok).sum())
        if not_numeric:
            out["dropped"] = n_dropped + not_numeric
            out["not_numeric"] = not_numeric
        yt, yp = yt[ok].astype(float), y_pred[ok].astype(float)
        if len(yt) < 2:
            out["n"] = int(len(yt))
            out["error"] = "Fewer than two rows carry both a prediction and a measured number."
            return out
        resid = yt - yp
        ss_tot = float(((yt - yt.mean()) ** 2).sum())
        out.update(
            {
                "kind": "regression",
                "n": int(len(yt)),
                "r2": float(1.0 - float((resid**2).sum()) / ss_tot) if ss_tot > 0 else None,
                "rmse": float((resid**2).mean() ** 0.5),
                "mae": float(resid.abs().mean()),
                "bias": float(resid.mean() * -1.0),
            }
        )
        return out
    yt = y_true.astype(str).str.strip()
    yp = y_pred.astype(str).str.strip()
    names = list(dict.fromkeys([*class_names, *yp]))
    yt = yt.map({cell: _as_the_model_names_it(cell, names) for cell in yt.unique()})
    labels = sort_class_labels_numeric_bins(sorted(set(yt) | set(yp)))
    matrix = [[int(((yt == a) & (yp == b)).sum()) for b in labels] for a in labels]
    per_class_f1 = []
    for i, _ in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(labels))) - tp
        fn = sum(matrix[i]) - tp
        per_class_f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    out.update(
        {
            "kind": "classification",
            "accuracy": float((yt == yp).mean()),
            "macro_f1": float(sum(per_class_f1) / len(per_class_f1)) if per_class_f1 else None,
            "labels": labels,
            "confusion": matrix,
        }
    )
    return out

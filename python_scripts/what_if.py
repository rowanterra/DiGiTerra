"""Prediction for one typed row (What If on the Inference page).

The page lists the feature columns of the session's model. The user sets a value
for each column with a slider or a number field, and the page shows the prediction
of the model for that row. The row goes through the steps that a row of a prediction
file goes through (blank and zero settings, encoding, scaling, capping, the
conversion of a scaled or log target), so the two predictions are equal.

Nothing is written to the session folder.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from python_scripts.preprocessing.holdout_rows import table_file_rows

logger = logging.getLogger(__name__)

# The slider of a number column reaches this share of the range past each end, so
# a value outside the range of the model development file can be set and is marked.
SLIDER_MARGIN = 0.10
SLIDER_STEPS = 200
CURVE_POINTS = 41
MAX_TEXT_VALUE = 200
MAX_COLUMNS = 2000
# A float64 above this value overflows in a scaler or in the conversion of a log target.
MAX_ABS_VALUE = 1e300
MAX_CURVE_CLASSES = 8


class WhatIfError(ValueError):
    """A request that the page reports to the user as a sentence."""


class ModelChanged(WhatIfError):
    """The page shows the fields of a model that the session no longer has."""


def _manifest(store: dict, vis_dir: Path | None) -> dict | None:
    """The run record of the session's model: of a loaded file, or of the last run."""
    loaded = store.get("imported_manifest")
    if isinstance(loaded, dict):
        return loaded
    if vis_dir is None:
        return None
    from python_scripts.reporting.bundle import MANIFEST_NAME

    try:
        with open(Path(vis_dir) / MANIFEST_NAME, encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, ValueError):
        return None
    if not store.get("run_id") or record.get("run_id") != store.get("run_id"):
        return None
    return record


def target_ranges(store: dict, vis_dir: Path | None) -> dict:
    """{target: (smallest, largest)} of a regression model, from the run record.

    The range is of the measured target in the model development file. A record
    without the range of a target has no entry for it.
    """
    if (store.get("model_type") or "regression") != "regression":
        return {}
    out = {}
    for record in (_manifest(store, vis_dir) or {}).get("outputs") or []:
        if not isinstance(record, dict) or record.get("kind") != "number":
            continue
        low, high = _finite(record.get("min")), _finite(record.get("max"))
        if low is not None and high is not None:
            out[str(record.get("name"))] = (low, high)
    return out


def outside_target_range(pred: pd.DataFrame, ranges: dict) -> list[dict]:
    """The targets with predictions outside their range: name, min, max and the count of such rows."""
    out = []
    columns = [c for c in pred.columns if str(c).startswith("Predicted_")]
    for column in columns:
        name = str(column)[len("Predicted_") :]
        if name not in ranges:
            continue
        low, high = ranges[name]
        values = pd.to_numeric(pred[column], errors="coerce")
        count = int(((values < low) | (values > high)).sum())
        if count:
            out.append({"name": name, "min": low, "max": high, "rows": count})
    return out


def _own_table(store: dict):
    """The table of the session, or None for a model that came from a file."""
    if store.get("imported_manifest") is not None:
        return None
    frame = store.get("data")
    return frame if hasattr(frame, "columns") else None


def _training_table(store: dict, manifest: dict | None = None):
    """The table of the run, or None when the session does not have that table.

    A table that was uploaded, joined or changed after the run is not the model
    development file, and its medians and rows say nothing about the model. The
    table counts as the table of the run when the file hash of the run record is
    the hash of the session's file, the table has every feature column, and each
    number column has the range that the run record states.
    """
    frame = _own_table(store)
    if frame is None:
        return None
    if manifest is None:
        return None
    names = [str(n) for n in store.get("feature_order") or []]
    if any(n not in frame.columns for n in names):
        return None
    recorded = (manifest.get("data") or {}).get("sha256")
    current = (store.get("data_fingerprint") or {}).get("sha256")
    if recorded and current and recorded != current:
        return None
    from python_scripts.reporting.bundle import _column_record, _recorded_inputs

    for record in _recorded_inputs(manifest):
        name = str(record.get("name"))
        if record.get("kind") != "number" or name not in frame.columns:
            continue
        try:
            now = _column_record(name, frame[name])
        except Exception:
            return None
        if now.get("kind") != "number" or not (
            math.isclose(now["min"], record["min"], rel_tol=1e-9, abs_tol=1e-12)
            and math.isclose(now["max"], record["max"], rel_tol=1e-9, abs_tol=1e-12)
        ):
            return None
    return frame


def _recorded_columns(store: dict, manifest: dict | None) -> list[dict]:
    """One record per feature column, in the feature order of the model."""
    from python_scripts.reporting.bundle import _recorded_inputs

    names = [str(n) for n in store.get("feature_order") or []]
    records = {}
    if manifest:
        records = {str(r.get("name")): r for r in _recorded_inputs(manifest)}
    return [records.get(n) or {"name": n, "kind": "unknown"} for n in names]


def _finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _number_field(record: dict, column) -> dict:
    """Slider limits, step and start value of a number column."""
    low, high = _finite(record.get("min")), _finite(record.get("max"))
    field = {"name": str(record.get("name")), "kind": "number", "min": low, "max": high}
    if low is None or high is None:
        field.update({"slider_min": None, "slider_max": None, "step": None, "start": 0.0, "integer": False})
        return field
    span = high - low
    margin = span * SLIDER_MARGIN if span > 0 else max(abs(low) * SLIDER_MARGIN, 1.0)
    start = (low + high) / 2.0
    integer = False
    if column is not None:
        numbers = pd.to_numeric(column, errors="coerce")
        numbers = numbers[np.isfinite(numbers.astype(float))]
        if len(numbers):
            start = float(numbers.median())
            integer = bool((numbers == numbers.round()).all())
    step = 1.0 if integer and span >= 1 else (span / SLIDER_STEPS if span > 0 else margin / SLIDER_STEPS)
    if integer:
        margin = float(max(1, math.ceil(margin)))
        start = float(round(start))
    field.update(
        {
            "slider_min": low - margin,
            "slider_max": high + margin,
            "step": step,
            "start": start,
            "integer": integer,
        }
    )
    return field


def _level_text(value) -> str:
    """A category as the list shows it: 2 for the code 2.0."""
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and number == int(number):
            return str(int(number))
    return str(value)


def _encoded_field(name: str, levels: list, column) -> dict:
    """The field of a column that the run encoded as categories: the categories of the training rows."""
    booleans = any(isinstance(v, (bool, np.bool_)) for v in levels)
    numeric = all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in levels)
    texts = [_level_text(v) for v in levels]
    start = texts[0] if texts else ""
    if column is not None:
        counts = column.dropna().map(_level_text).value_counts()
        frequent = [t for t in counts.index if t in texts]
        if frequent:
            start = frequent[0]
    return {
        "name": name,
        "kind": "category",
        "levels": texts,
        "level_count": len(texts),
        "start": start,
        "numeric_levels": numeric,
        "boolean_levels": booleans,
        "encoded": True,
    }


def _category_field(record: dict, column) -> dict:
    levels = [str(v) for v in record.get("levels") or []]
    start = levels[0] if levels else ""
    if column is not None:
        counts = column.dropna().astype(str).value_counts()
        if len(counts):
            start = str(counts.index[0])
            if start not in levels:
                levels.append(start)
    return {
        "name": str(record.get("name")),
        "kind": "category",
        "levels": levels,
        "level_count": int(record.get("level_count") or len(levels)),
        "start": start,
    }


def unavailable_reason(store: dict) -> str | None:
    """Why the session's model takes no typed row, or None."""
    if store.get("model") is None or not store.get("feature_order"):
        return "This session has no model. Train a model on the Modeling page, or open a model file."
    if len(store["feature_order"]) > MAX_COLUMNS:
        return f"The model has more than {MAX_COLUMNS} feature columns. Predict from a file."
    if store.get("model_type") == "cluster":
        from python_scripts.helpers import no_predict_step_message

        return no_predict_step_message(store["model"])
    return None


def model_token(store: dict) -> str:
    """A short text that changes when the session gets another model or other feature columns."""
    targets = store.get("predictor_names")
    if hasattr(targets, "tolist"):
        targets = targets.tolist()
    parts = [store.get("run_id"), store.get("model_name"), store.get("model_type"), store.get("feature_order"), targets]
    return hashlib.sha256(json.dumps(parts, default=str).encode("utf-8")).hexdigest()[:16]


def describe(store: dict, vis_dir: Path | None, file_row: int | None = None) -> dict:
    """The fields of the page: each feature column with its limits and start value.

    The start value of a number column is the median of the column in the table of
    the run. A model from a file has no table, and the start value is the middle of
    the range in the run record. With file_row, the start values are the values of
    that row of the table. The row number is the row in a spreadsheet program, where
    the header is row 1.
    """
    reason = unavailable_reason(store)
    if reason:
        return {"available": False, "reason": reason}
    manifest = _manifest(store, vis_dir)
    table = _training_table(store, manifest)
    try:
        from python_scripts.helpers import encoded_categories

        encoded = encoded_categories(store["model"])
    except Exception as e:
        logger.info("Categories of the encoder not read: %s", e)
        encoded = {}
    fields = []
    for record in _recorded_columns(store, manifest):
        name = str(record.get("name"))
        column = table[name] if table is not None and name in table.columns else None
        kind = record.get("kind")
        if name in encoded and len(encoded[name]):
            fields.append(_encoded_field(name, encoded[name], column))
        elif kind == "number":
            fields.append(_number_field(record, column))
        elif kind == "category":
            fields.append(_category_field(record, column))
        else:
            fields.append({"name": name, "kind": "unknown", "start": ""})
    targets = store.get("predictor_names")
    if hasattr(targets, "tolist"):
        targets = targets.tolist()
    out = {
        "available": True,
        "token": model_token(store),
        "model": store.get("model_name"),
        "problem_type": store.get("model_type") or "regression",
        "targets": [str(t) for t in targets or []],
        "units": str((store.get("inference_config") or {}).get("units") or ""),
        "inputs": fields,
        "start_from": _start_from(store, table),
        "table_rows": int(len(table)) if table is not None else 0,
        "first_file_row": 2,
        "last_file_row": int(len(table)) + 1 if table is not None else None,
    }
    listed = table_file_rows(store, len(table)) if table is not None else None
    if listed:
        out["first_file_row"], out["last_file_row"] = int(min(listed)), int(max(listed))
    if file_row is not None:
        changed = out["start_from"] == "middle_table_changed"
        out["row"] = _row_values(table, fields, targets, file_row, changed, listed)
    return out


def _start_from(store: dict, table) -> str:
    """median: the table of the run. middle: a model from a file. middle_table_changed: another table."""
    if table is not None:
        return "median"
    return "middle" if _own_table(store) is None else "middle_table_changed"


def _row_values(table, fields: list[dict], targets, file_row: int, changed: bool = False, listed=None) -> dict:
    """The feature values of one row of the table of the run, and its measured target.

    ``listed`` is the file row of each table row after a join or for a file with blank
    lines. A file row that a join copied is in several table rows, and the first is used.
    """
    if table is None and changed:
        raise WhatIfError(
            "The table of this session has changed since the run and has no rows of the model "
            "development file. Run the model again to start from a file row."
        )
    if table is None:
        raise WhatIfError("The model came from a file, and the file has no rows of the model development data.")
    if listed:
        if int(file_row) not in listed:
            raise WhatIfError(
                f"The table has no file row {file_row}, because its file rows are between "
                f"{min(listed)} and {max(listed)}. A join or a blank line of the file left out some rows."
            )
        position = listed.index(int(file_row))
    else:
        position = int(file_row) - 2
    if position < 0 or position >= len(table):
        raise WhatIfError(f"The table has file rows 2 to {len(table) + 1}, and row {file_row} is not in the table.")
    row = table.iloc[position]
    values, blank = {}, []
    for field in fields:
        name = field["name"]
        cell = row.get(name) if name in table.columns else None
        if field["kind"] == "number":
            number = _finite(pd.to_numeric(pd.Series([cell]), errors="coerce").iloc[0])
            if number is None:
                blank.append(name)
                number = field["start"]
            values[name] = number
        else:
            if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
                blank.append(name)
                values[name] = field.get("start", "")
            else:
                values[name] = _level_text(cell) if field.get("encoded") else str(cell)
    measured = []
    for target in targets or []:
        if target in table.columns:
            cell = row.get(target)
            number = _finite(cell)
            measured.append({"name": str(target), "value": number if number is not None else _text_or_none(cell)})
    return {"file_row": int(file_row), "values": values, "blank_columns": blank, "measured": measured}


def _text_or_none(cell):
    if cell is None or (not isinstance(cell, str) and pd.isna(cell)):
        return None
    return str(cell)


def _typed_number(value) -> float | None:
    """The typed value as a float, with inf for a number past the float range, or None for no number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str):  # the text "inf" is not a number of the user
        return _finite(value)
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf
    except (TypeError, ValueError):
        return None


def _typed_row(fields: list[dict], values: dict) -> dict:
    """Check the typed values and return {column: value} with numbers as floats."""
    if not isinstance(values, dict):
        raise WhatIfError("The request has no values.")
    row = {}
    for field in fields:
        name = field["name"]
        if name not in values or values[name] is None or values[name] == "":
            raise WhatIfError(f"The column '{name}' has no value. Type a value.")
        value = values[name]
        if field["kind"] == "number":
            number = _typed_number(value)
            if number is None or math.isnan(number):
                raise WhatIfError(f"The value of the column '{name}' is not a number.")
            if abs(number) > MAX_ABS_VALUE:
                raise WhatIfError(f"The value of the column '{name}' is too large for the model.")
            row[name] = number
        else:
            text = str(value)
            if len(text) > MAX_TEXT_VALUE:
                raise WhatIfError(f"The value of the column '{name}' has more than {MAX_TEXT_VALUE} characters.")
            # A column of an older record has no stated kind. A number is sent as a number.
            # A column of number codes that the run encoded as categories gets its number.
            number = _finite(text) if field["kind"] == "unknown" or field.get("numeric_levels") else None
            row[name] = number if number is not None else text
            # The encoder of a True/False column compares with True and False, not with their names.
            if field.get("boolean_levels") and text in ("True", "False"):
                row[name] = text == "True"
    return row


def _outside(fields: list[dict], row: dict) -> list[str]:
    """Columns whose value is outside the range, or the categories, of the model development file."""
    out = []
    for field in fields:
        value = row.get(field["name"])
        if field["kind"] == "number":
            low, high = field.get("min"), field.get("max")
            if low is not None and high is not None and (value < low or value > high):
                out.append(field["name"])
        elif field["kind"] == "category":
            levels = field.get("levels") or []
            listed_all = field.get("level_count", len(levels)) <= len(levels)
            if listed_all and _level_text(value) not in levels:
                out.append(field["name"])
    return out


def _predict_frame(store: dict, frame: pd.DataFrame) -> pd.DataFrame:
    """Predict rows as a prediction file is predicted, and return the frame with the prediction columns."""
    from core.helpers import normalize_predict_preprocess_mode
    from python_scripts.app_prediction import _feature_value_problem, prepare_new_rows, recorded_kinds
    from python_scripts.helpers import prediction
    from python_scripts.preprocessing.target_transform import reset_limited_count

    rows = len(frame)
    df = prepare_new_rows(store, frame, normalize_predict_preprocess_mode)
    if len(df) < rows:
        raise WhatIfError(
            "The settings of the training run remove this row, because the run removed rows with 0 or "
            "a blank in a feature column. Type another value."
        )
    features = list(store["feature_order"])
    loaded = store.get("imported_manifest") is not None
    problem = _feature_value_problem(df, features, None if loaded else store.get("data"), kinds=recorded_kinds(store))
    if problem:
        raise WhatIfError(problem.replace("The prediction file has", "The row has").split(" Fix the")[0])
    targets = store.get("predictor_names")
    if hasattr(targets, "tolist"):
        targets = targets.tolist()
    reset_limited_count()
    return prediction(
        df,
        best_model=store["model"],
        training_features=features,
        X_scaler=store.get("X_scaler"),
        y_scaler=store.get("y_scaler"),
        feature_order=features,
        target_names=targets,
        applicability=store.get("applicability"),
        conformal=store.get("conformal"),
        model_type=store.get("model_type"),
        save=False,
    )


def _number_or_none(value):
    number = _finite(value)
    return number


def _outputs(pred: pd.DataFrame, problem_type: str) -> list[dict]:
    """One entry per prediction column, with a list of values (one per row)."""
    columns = [c for c in pred.columns if str(c).startswith("Predicted_")]
    lower = [c for c in pred.columns if str(c).startswith("lower_90")]
    outputs = []
    for column in columns:
        name = column[len("Predicted_") :]
        entry = {"name": name, "column": column}
        series = pred[column]
        if problem_type == "regression":
            entry["values"] = [_number_or_none(v) for v in series]
            suffix = "" if len(columns) == 1 else f"_{name}"
            if f"lower_90{suffix}" in lower:
                entry["lower"] = [_number_or_none(v) for v in pred[f"lower_90{suffix}"]]
                entry["upper"] = [_number_or_none(v) for v in pred[f"upper_90{suffix}"]]
        else:
            entry["values"] = [str(v) for v in series]
        outputs.append(entry)
    if problem_type != "regression":
        prefix = "probability_"
        probability = [c for c in pred.columns if str(c).startswith(prefix)]
        if probability and outputs:
            outputs[0]["probabilities"] = [
                {"label": c[len(prefix) :], "values": [_number_or_none(v) for v in pred[c]]} for c in probability
            ]
    return outputs


def _first_row(outputs: list[dict]) -> list[dict]:
    """The outputs of a one-row prediction, with single values in place of lists."""
    out = []
    for entry in outputs:
        item = {"name": entry["name"], "column": entry["column"], "value": entry["values"][0]}
        if "lower" in entry:
            item["lower"], item["upper"] = entry["lower"][0], entry["upper"][0]
        if "probabilities" in entry:
            item["probabilities"] = [{"label": p["label"], "value": p["values"][0]} for p in entry["probabilities"]]
        out.append(item)
    return out


def _curve(store: dict, fields: list[dict], row: dict, column: str, problem_type: str) -> dict | None:
    """The prediction across the slider range of one number column, the other columns unchanged."""
    field = next((f for f in fields if f["name"] == column), None)
    if field is None or field["kind"] != "number" or field.get("slider_min") is None:
        raise WhatIfError(f"The model has no number column '{column[:80]}' with a range, so no curve is plotted.")
    low, high = field["slider_min"], field["slider_max"]
    xs = np.linspace(low, high, CURVE_POINTS)
    if field.get("integer"):
        xs = np.unique(np.round(xs))
    frame = pd.DataFrame([row] * len(xs))
    frame[column] = xs
    pred = _predict_frame(store, frame)
    outputs = _outputs(pred, problem_type)
    for entry in outputs:
        probabilities = entry.get("probabilities")
        if probabilities and len(probabilities) > MAX_CURVE_CLASSES:
            ranked = sorted(probabilities, key=lambda p: -max((v or 0.0) for v in p["values"]))
            keep = {p["label"] for p in ranked[:MAX_CURVE_CLASSES]}
            entry["probabilities"] = [p for p in probabilities if p["label"] in keep]
            entry["classes_left_out"] = len(probabilities) - MAX_CURVE_CLASSES
    return {
        "column": column,
        "x": [float(x) for x in xs],
        "range": [field["min"], field["max"]],
        "outputs": outputs,
    }


def predict_row(
    store: dict, vis_dir: Path | None, values: dict, curve_column: str | None = None, token: str | None = None
) -> dict:
    """Predict the typed row. With curve_column, also predict across the range of that column.

    ``token`` is the token of the fields that the page shows. A page that shows the fields of
    an earlier model gets ModelChanged, and reads the fields again.
    """
    reason = unavailable_reason(store)
    if reason:
        raise WhatIfError(reason)
    if token is not None and str(token) != model_token(store):
        raise ModelChanged("The model of this session has changed, and the page shows the columns of the new model.")
    fields = describe(store, vis_dir)["inputs"]
    row = _typed_row(fields, values)
    problem_type = store.get("model_type") or "regression"
    try:
        pred = _predict_frame(store, pd.DataFrame([row]))
    except WhatIfError:
        raise
    except (ValueError, IndexError, KeyError) as e:
        logger.info("Typed row not predicted: %s", e)
        raise WhatIfError(_model_refusal(e, fields, row)) from e

    from python_scripts.helpers import get_last_capped_cells
    from python_scripts.models.regression_models.train_radius_neighbors_regressor import fallback_count
    from python_scripts.preprocessing.target_transform import limited_count

    notes = []
    if limited_count():
        notes.append(
            "The conversion from the logarithm limited the prediction to 1e300 or 1e-300. "
            "Such a prediction is outside any measured range."
        )
    if fallback_count(store.get("model")):
        notes.append(
            "No training row is inside the radius of this row, "
            "so the prediction is the value of the nearest training row."
        )
    capped = []
    if get_last_capped_cells() and "capped_columns" in pred.columns:
        capped = [c for c in str(pred["capped_columns"].iloc[0]).split(", ") if c]
    unseen = []
    if "unseen_category_columns" in pred.columns:
        unseen = [c for c in str(pred["unseen_category_columns"].iloc[0]).split(", ") if c]
    out = {
        "outputs": _first_row(_outputs(pred, problem_type)),
        "outside": [c for c in _outside(fields, row) if c not in unseen],
        "unseen_categories": unseen,
        "outside_target": outside_target_range(pred, target_ranges(store, vis_dir)),
        "novel_row": bool(pred["novel_row"].iloc[0]) if "novel_row" in pred.columns else None,
        "capped_columns": capped,
        "notes": notes,
        "problem_type": problem_type,
    }
    if curve_column:
        try:
            out["curve"] = _curve(store, fields, row, str(curve_column), problem_type)
        except WhatIfError:
            raise
        except Exception as e:  # the prediction of the row stands without the curve
            logger.info("No curve for %s: %s", curve_column, e)
            out["curve"] = None
    return out


def _model_refusal(error: Exception, fields: list[dict], row: dict) -> str:
    """A sentence for a row that the encoder or the model refused."""
    text = str(error)
    if "unknown categor" in text.lower() or "previously unseen" in text.lower():
        return "The model has no category with this name in a feature column. Choose a category of the list."
    if isinstance(error, IndexError):
        return (
            "A value is a category code above the largest code of the training file. "
            "The model predicts only for the codes of the training file."
        )
    if "could not convert string to float" in text:
        return "The row has text where the model expects a number."
    if "infinity" in text or "too large" in text:
        return "A value is too large for the model."
    return "The model did not predict this row. " + text[:200]

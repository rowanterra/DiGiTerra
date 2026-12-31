"""Python code for the steps of one run, written from the settings of the run.

The Results page shows this code in a region that the user opens. The code reads the
file, removes rows with a blank, splits, scales, fits and scores with pandas and
scikit-learn, and gives the scores of the run when it reads the same file.

A run gets code only when every setting of the run is in the list that
tests/test_run_code.py compares with the application. For any other run the function
returns the settings that have no code, and the page shows those in place of code.
"""

from __future__ import annotations

import hashlib
import inspect
import os
import re
from typing import Any

import numpy as np
import pandas as pd

from python_scripts.preprocessing.splitting import can_stratify
from python_scripts.preprocessing.utilities import scaler_step_for_model, sort_class_labels_numeric_bins

SOURCE_URLS = {
    "regression": "https://github.com/rowanterra/DiGiTerra/blob/main/python_scripts/preprocessing/run_regression_pipeline.py",
    "classification": "https://github.com/rowanterra/DiGiTerra/blob/main/python_scripts/preprocessing/run_classification_pipeline.py",
    "cluster": "https://github.com/rowanterra/DiGiTerra/blob/main/python_scripts/preprocessing/run_clustering_pipeline.py",
}

# Scaler setting of a run -> (class in sklearn.preprocessing, words for the comment).
SCALERS = {
    "standard": "StandardScaler",
    "minmax": "MinMaxScaler",
    "robust": "RobustScaler",
}

# Registry names whose code tests/test_run_code.py compares with the application.
# A model that is not in this set gets no code.
TESTED_MODELS: frozenset[str] = frozenset(
    {
        "ARDRegression",
        "AdaBoost",
        "AdaBoost_classifier",
        "Bagging",
        "Bagging_classifier",
        "BayesianRidge",
        "BernoulliNB_classifier",
        "CategoricalNB_classifier",
        "ComplementNB_classifier",
        "DecisionTree",
        "DecisionTree_classifier",
        "ElasticNet",
        "ElasticNetCV",
        "ExtraTrees",
        "ExtraTrees_classifier",
        "GaussianNB_classifier",
        "GradientBoosting_classifier",
        "HistGradientBoosting",
        "HistGradientBoosting_classifier",
        "Huber",
        "K-Nearest",
        "KNeighbors_classifier",
        "LARS",
        "LARSCV",
        "LDA_classifier",
        "Lasso",
        "LassoCV",
        "LassoLars",
        "Linear",
        "LinearSVC_classifier",
        "LinearSVR",
        "Logistic_classifier",
        "MLP",
        "MLP_classifier",
        "MultinomialNB_classifier",
        "NuSVC_classifier",
        "NuSVR",
        "OMP",
        "PassiveAggressive",
        "PassiveAggressive_classifier",
        "Perceptron",
        "QDA_classifier",
        "Quantile",
        "RANSAC",
        "RF",
        "RF_classifier",
        "Ridge",
        "RidgeCV",
        "Ridge_classifier",
        "SGD",
        "SGD_classifier",
        "SVC_classifier",
        "SVM",
        "TheilSen",
        "gradient_boosting",
    }
)

INCLUDED = "Read the file, remove rows with a blank, split, scale, fit, score."
NOT_INCLUDED = (
    "Data warnings, plots, SHAP values, prediction intervals, score ranges, scores by group column, "
    "the learning curve, the model file."
)

_SIMPLE = (bool, int, float, str, type(None))


def _plain(value: Any) -> Any:
    """A numpy scalar as the Python value of the same kind."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def _is_simple(value: Any) -> bool:
    value = _plain(value)
    if isinstance(value, _SIMPLE):
        return not (isinstance(value, float) and not np.isfinite(value))
    if isinstance(value, (tuple, list)):
        return all(_is_simple(v) for v in value)
    return False


def _literal(value: Any) -> str:
    value = _plain(value)
    if isinstance(value, tuple):
        inner = ", ".join(_literal(v) for v in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    if isinstance(value, list):
        return "[" + ", ".join(_literal(v) for v in value) + "]"
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return repr(value)


def _same(a: Any, b: Any) -> bool:
    a, b = _plain(a), _plain(b)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


def _estimator_call(model) -> tuple[str | None, str | None, str | None]:
    """Return (import line, constructor call, reason). The reason is set when the model has no short form."""
    cls = type(model)
    module = cls.__module__
    if not module.startswith("sklearn."):
        return None, None, f"The model object ({cls.__name__}) is not a scikit-learn class."
    public = ".".join(module.split(".")[:2])
    params = model.get_params(deep=False)
    defaults = {name: p.default for name, p in inspect.signature(cls.__init__).parameters.items() if name != "self"}
    parts = []
    for name in defaults:
        if name not in params:
            continue
        value = params[name]
        if defaults[name] is not inspect.Parameter.empty and _same(value, defaults[name]):
            continue
        if not _is_simple(value):
            return None, None, f"The model setting '{name}' is an object that has no short form."
        parts.append(f"{name}={_literal(value)}")
    return f"from {public} import {cls.__name__}", f"{cls.__name__}({', '.join(parts)})", None


def _name_list(names: list[str], variable: str, width: int = 100) -> list[str]:
    """One assignment of a list of column names, wrapped at ``width`` characters."""
    items = [_literal(str(n)) for n in names]
    one = f"{variable} = [{', '.join(items)}]"
    if len(one) <= width:
        return [one]
    lines, row = [f"{variable} = ["], "   "
    for item in items:
        if len(row) + len(item) + 2 > width and row.strip():
            lines.append(row.rstrip())
            row = "   "
        row += f" {item},"
    lines.append(row.rstrip())
    lines.append("]")
    return lines


def table_marker(store: dict) -> dict | None:
    """What identifies the table of the session: the file, a hash of the cells, the past-value columns.

    A run keeps the marker of its table (``store["run_table"]``). The code of a run reads the
    uploaded file, so the code belongs to the run only while the marker of the session is the
    marker of the run.
    """
    data = store.get("data")
    if data is None:
        return None
    digest = hashlib.sha256()
    digest.update(repr([str(c) for c in data.columns]).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(data, index=True).to_numpy().tobytes())
    fingerprint = store.get("data_fingerprint") or {}
    past = store.get("past_values") or {}
    return {
        "filename": str(fingerprint.get("filename") or ""),
        "file_sha256": fingerprint.get("sha256"),
        "table": digest.hexdigest(),
        "past_value_columns": [str(c) for c in past.get("new_columns") or []],
    }


def _table_reasons(store: dict) -> list[str]:
    """Reasons that come from the table of the session and not from a setting of the run."""
    if store.get("imported_manifest"):
        return ["The model in use was opened from a file, and the session has no run of that model."]
    marker = store.get("run_table")
    if not marker:
        return ["The session has no record of the table of the run."]
    out = []
    now = table_marker(store)
    if now is None or now["table"] != marker.get("table") or now["filename"] != marker.get("filename"):
        out.append("The table changed after the run: a new file, a join, or a change of the columns.")
    if marker.get("past_value_columns") or (now or {}).get("past_value_columns"):
        out.append(
            "The table has past-value columns, which DiGiTerra makes from earlier rows and the file does not have."
        )
    return out


def _reasons(store: dict, request: dict, problem_type: str, model_name: str, result: dict | None) -> list[str]:
    """Settings of the run that have no tested code, in plain words. An empty list means code can be shown."""
    out: list[str] = []
    if problem_type == "cluster":
        out.append("The code export does not include clustering.")
        return out
    if str(request.get("modelingMode", "simple")) == "automl" and not str(request.get("models") or "").strip():
        out.append("The run compared candidate models and trained the best one.")
    if str(request.get("hyperparameterSearch", "none") or "none") != "none":
        out.append(f"The run used hyperparameter search ({request.get('hyperparameterSearch')}).")
    if str(request.get("featureSelectionMethod", "none") or "none") != "none":
        from python_scripts.reporting.run_history import selection_text

        names = store.get("predictor_names")
        targets = [] if names is None else [str(t) for t in names]
        out.append(f"The run used feature selection ({selection_text(request, problem_type, targets)}).")
    if str(request.get("outlierMethod", "none") or "none") != "none":
        out.append(f"The run used outlier handling ({request.get('outlierMethod')}).")
    if str(request.get("splitMethod") or "random").strip().lower() != "random":
        out.append("The test set is grouped or time-ordered.")
    if request.get("stratifyBool"):
        bins = request.get("quantileBinDict") or {}
        if problem_type != "classification":
            out.append("The test set of a regression run is stratified.")
        elif bins.get("quantile") not in (0, "0", None, "") or bins.get("bin") not in (0, "0", None, ""):
            out.append("The test set is stratified by bins or quantiles of a column.")
    if str(request.get("imputeStrategy", "none")) != "none":
        out.append("The run filled blank cells.")
    if str(request.get("dropZero", "none")) != "none":
        out.append("The run removed or replaced zeros.")
    if str(request.get("targetTransform") or "none").strip().lower() not in ("none", ""):
        out.append("The target has a log transform.")
    if store.get("read_as_number"):
        out.append("A text column was set to the type Number on Upload and View File.")
    if store.get("missing_codes"):
        out.append("The file has cells with a missing-value code, which DiGiTerra read as blanks.")
    if (store.get("inference_config") or {}).get("number_codes"):
        out.append("The run read numbers such as -999 as blanks.")
    limits = store.get("detection_limits") or {}
    if limits.get("columns") or store.get("detection_limits_pending"):
        out.append("The file has values below a detection limit.")
    if (store.get("data_fingerprint") or {}).get("joins"):
        out.append("The table is a join of two files.")
    filename = str((store.get("data_fingerprint") or {}).get("filename") or "")
    if os.path.splitext(filename)[1].lower() != ".csv":
        out.append("The file is not a .csv file.")
    scaler = str(store.get("feature_scaler") or "none").lower()
    if scaler != "none" and scaler not in SCALERS:
        out.append(f"The run used the {scaler} scaler.")
    targets = list(store.get("predictor_names") or [])
    if len(targets) != 1:
        out.append("The run has more than one target column.")
    repairs = ((result or {}).get("data_checks") or {}).get("repairs") or []
    if repairs:
        out.append("DiGiTerra changed values during the run, and the data warnings list the changes.")
    if model_name not in TESTED_MODELS:
        out.append(f"Code for the model {model_name} is not yet compared with DiGiTerra.")
    return out


def build_run_code(store: dict, result: dict | None = None) -> dict:
    """Return the code of the last finished run of a session, or the settings that have no code.

    ``store`` is the session store after a run. The dict has ``available``, ``code``
    (None when not available), ``reasons``, ``included``, ``not_included`` and ``source_url``.
    """
    request = dict(store.get("last_training_request") or {})
    problem_type = str(store.get("model_type") or "")
    model_name = str(store.get("model_name") or "")
    model = store.get("model")
    base = {
        "available": False,
        "code": None,
        "reasons": [],
        "included": INCLUDED,
        "not_included": NOT_INCLUDED,
        "source_url": SOURCE_URLS.get(problem_type, "https://github.com/rowanterra/DiGiTerra"),
    }
    if not request or model is None or store.get("data") is None:
        base["reasons"] = ["The session has no finished run."]
        return base
    reasons = _table_reasons(store) + _reasons(store, request, problem_type, model_name, result)
    import_line = call = None
    if not reasons:
        import_line, call, why = _estimator_call(model)
        if why:
            reasons.append(why)
    if reasons:
        base["reasons"] = reasons
        return base

    config = store.get("inference_config") or {}
    df = store["data"]
    features = [str(c) for c in config.get("indicator_names") or []]
    target = str(list(store.get("predictor_names"))[0])
    encoded = []
    if request.get("useTransformer") == "Yes":
        cols = request.get("transformerCols") or []
        cols = [cols] if isinstance(cols, (int, np.integer)) else list(cols)
        encoded = [str(c) for c in df.columns.take(cols)]
    numeric = [c for c in df[features].select_dtypes(include=np.number).columns if c not in encoded]
    used = numeric + encoded
    if not used:
        base["reasons"] = ["The run has no feature column that the model reads."]
        return base
    left_out = [c for c in features if c not in used]
    scaler = str(store.get("feature_scaler") or "none").lower()
    seed = int(store.get("seed"))
    test_size = float(request.get("testSize") or 0.2)
    fingerprint = store.get("data_fingerprint") or {}
    filename = str(store.get("original_file_name") or fingerprint.get("filename") or "data.csv")
    cleaning = str(request.get("dropMissing", "none"))
    drop_all = cleaning == "all"
    # The cleaning setting for features also removes a row with a blank in a text column that the model does not read.
    drop_left_out = bool(left_out) and cleaning in ("indicator", "indicatorAndTarget")
    is_classification = problem_type == "classification"

    # The class labels in the order that the run gave them to the model.
    label_map = None
    if is_classification:
        cleaned = df.dropna() if drop_all else df.dropna(subset=left_out) if drop_left_out else df
        rows = cleaned[used + [target]].dropna()
        labels = rows[target]
        order = sort_class_labels_numeric_bins(list({str(v) for v in labels}))
        natural = [str(v) for v in np.unique(labels.to_numpy())]
        if order != natural:
            label_map = order

    # The column that the run stratified by. The pipeline stratifies only by a column that the
    # model reads or by the target, and only when can_stratify allows it.
    stratify = None
    stratify_note = None
    if is_classification and request.get("stratifyBool"):
        raw = request.get("stratifyColumn")
        name = str(df.columns[int(raw)]) if isinstance(raw, (int, np.integer)) else str(raw or "")
        if name in rows.columns and can_stratify(rows[name], test_size):
            stratify = name
        elif name:
            stratify_note = (
                f"# The run did not stratify by {name}. The split stratifies by a column that the model"
                " reads, or by the target, when each value has 2 rows or more and both sets have a row for each value."
            )

    sk_imports = {import_line}
    if is_classification:
        sk_imports.add("from sklearn.metrics import accuracy_score, f1_score")
    else:
        sk_imports.add("from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score")
    sk_imports.add("from sklearn.model_selection import train_test_split")
    if scaler in SCALERS:
        sk_imports.add(f"from sklearn.preprocessing import {SCALERS[scaler]}")
    if encoded:
        sk_imports.add("from sklearn.compose import ColumnTransformer")
        sk_imports.add("from sklearn.preprocessing import OneHotEncoder")
    merged: dict[str, set[str]] = {}
    for line in sk_imports:
        module, names = re.match(r"from (\S+) import (.+)", line).groups()
        merged.setdefault(module, set()).update(n.strip() for n in names.split(","))

    import sklearn

    # DiGiTerra keeps a column with a cell such as 007 as text, and pandas alone reads the number 7.
    from core.helpers import zeros_in_front_columns

    text_columns = zeros_in_front_columns(df)
    text_argument = f", dtype={{{', '.join(f'{_literal(c)}: str' for c in text_columns)}}}" if text_columns else ""
    lines = [
        f"# {type(model).__name__} {'classification' if is_classification else 'regression'} on {filename} "
        f"(scikit-learn {sklearn.__version__})",
        "import numpy as np",
        "import pandas as pd",
    ]
    for module in sorted(merged):
        lines.append(f"from {module} import {', '.join(sorted(merged[module]))}")
    lines += [
        "",
        "# 1. Read the file and name the columns",
        f'data = pd.read_csv({_literal(filename)}, encoding="utf-8-sig"{text_argument})',
    ]
    if encoded:
        lines += _name_list(numeric, "number_columns")
        lines += _name_list(encoded, "category_columns")
        lines.append("feature_columns = number_columns + category_columns")
    else:
        lines += _name_list(used, "feature_columns")
    lines.append(f"target_column = {_literal(target)}")
    if left_out:
        lines.append("# Selected columns that contain text and are not encoded are not read by the model:")
        lines.append(f"# {', '.join(left_out)}")

    lines += ["", "# 2. Remove rows that have a blank in a selected column"]
    if drop_all:
        lines.append("data = data.dropna()  # the cleaning setting removes a row with a blank in any column")
    elif drop_left_out:
        lines.append("# The cleaning setting removes a row with a blank in any feature, also one that is not read")
        lines += _name_list(left_out, "columns_not_read")
        lines.append("data = data.dropna(subset=columns_not_read)")
    lines.append("data = data[feature_columns + [target_column]].dropna()")
    lines.append("X = data[feature_columns]")
    if label_map is not None:
        lines.append("# The classes as numbers, in this order")
        lines += _name_list(label_map, "class_order")
        lines.append("y = data[target_column].astype(str).map({label: i for i, label in enumerate(class_order)})")
    else:
        lines.append("y = data[target_column]")

    percent = f"{test_size * 100:g}"
    split_args = f"rows, test_size={test_size!r}, random_state={seed}"
    if stratify:
        split_args += f", stratify=data[{_literal(stratify)}]"
    split_lines = [f"train_rows, test_rows = train_test_split({split_args})"]
    if len(split_lines[0]) > 100:
        split_lines = ["train_rows, test_rows = train_test_split(", f"    {split_args}", ")"]
    lines += [
        "",
        f"# 3. Hold out {percent}% of the rows as the test set (seed {seed})"
        + (f", with the same share of each value of {stratify}" if stratify else ""),
        *([stratify_note] if stratify_note else []),
        "rows = np.arange(len(data))",
        *split_lines,
        "X_train, X_test = X.iloc[train_rows], X.iloc[test_rows]",
        "y_train, y_test = y.iloc[train_rows], y.iloc[test_rows]",
    ]

    step = 4
    train_name, test_name = "X_train", "X_test"
    if encoded:
        lines += [
            "",
            f"# {step}. Turn each category column into 0/1 columns, with the categories of the training rows",
            "encoder = ColumnTransformer(",
            "    [",
            *(['        ("num", "passthrough", number_columns),'] if numeric else []),
            '        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), category_columns),',
            "    ],",
            "    sparse_threshold=0.3,",
            ")",
            "X_train_encoded = encoder.fit_transform(X_train)",
            "X_test_encoded = encoder.transform(X_test)",
        ]
        train_name, test_name = "X_train_encoded", "X_test_encoded"
        step += 1
    if scaler in SCALERS:
        # Categorical Naive Bayes has counts for the codes 0 and 1, so the values keep to 0 and 1.
        clip = "clip=True" if scaler_step_for_model(model_name, scaler) == "minmax_clip" else ""
        lines += [
            "",
            f"# {step}. Scale the feature columns with values from the training rows only",
            f"scaler = {SCALERS[scaler]}({clip})",
            f"X_train_scaled = scaler.fit_transform({train_name})",
            f"X_test_scaled = scaler.transform({test_name})",
        ]
        train_name, test_name = "X_train_scaled", "X_test_scaled"
        step += 1

    if is_classification:
        lines += [
            "",
            f"# {step}. Fit the model",
            f"model = {call}",
            f"model.fit({train_name}, y_train)",
            "",
            f"# {step + 1}. Score the model on the test set",
            f"predicted = model.predict({test_name})",
            'print("Test accuracy", accuracy_score(y_test, predicted))',
            'print("Test F1 macro", f1_score(y_test, predicted, average="macro"))',
        ]
    elif scaler in SCALERS:
        lines += [
            "",
            f"# {step}. Scale the target column the same way, then fit the model",
            f"target_scaler = {SCALERS[scaler]}()",
            "y_train_scaled = target_scaler.fit_transform(y_train.to_frame()).ravel()",
            f"model = {call}",
            f"model.fit({train_name}, y_train_scaled)",
            "",
            f"# {step + 1}. Predict the test set in the units of the target, then score",
            f"predicted = target_scaler.inverse_transform(model.predict({test_name}).reshape(-1, 1)).ravel()",
        ]
    else:
        lines += [
            "",
            f"# {step}. Fit the model",
            f"model = {call}",
            f"model.fit({train_name}, y_train)",
            "",
            f"# {step + 1}. Score the model on the test set",
            f"predicted = model.predict({test_name})",
        ]
    if not is_classification:
        lines += [
            'print("Test R2  ", r2_score(y_test, predicted))',
            'print("Test RMSE", np.sqrt(mean_squared_error(y_test, predicted)))',
            'print("Test MAE ", mean_absolute_error(y_test, predicted))',
        ]
    base["available"] = True
    base["code"] = "\n".join(lines) + "\n"
    return base

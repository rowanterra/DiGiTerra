from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, QuantileTransformer, RobustScaler, StandardScaler

logger = logging.getLogger(__name__)

# -------------------------
# Utilities
# -------------------------


def sort_class_labels_numeric_bins(labels: Sequence[Any]) -> list[Any]:
    """
    Sort class labels so numeric bins appear in numeric order (<50, 50-150, 150-500, >500).
    Labels that look like ranges or thresholds are ordered by their lower bound. When no number is
    detected in a label (plain categories), those labels are sorted alphabetically and appear after
    any numeric-style labels.
    """
    if labels is None or len(labels) == 0:
        return list(labels) if labels is not None else []
    labels = list(labels)
    inf = float("inf")
    neg_inf = float("-inf")

    def sort_key(lab):
        s = str(lab).strip()
        # Plain number
        try:
            n = float(s.replace(",", ""))
            return (n, n, "")
        except ValueError:
            pass
        # > N or >N
        m = re.match(r"^>\s*([-\d.eE+]+)\s*$", s)
        if m:
            try:
                n = float(m.group(1))
                return (n, inf, "")
            except ValueError:
                pass
        # < N or <N
        m = re.match(r"^<\s*([-\d.eE+]+)\s*$", s)
        if m:
            try:
                n = float(m.group(1))
                return (neg_inf, n, "")
            except ValueError:
                pass
        # N-M or N - M (range)
        m = re.match(r"^([-\d.eE+]+)\s*[-–]\s*([-\d.eE+]+)\s*$", s)
        if m:
            try:
                a, b = float(m.group(1)), float(m.group(2))
                return (a, b, "")
            except ValueError:
                pass
        # No number detected: sort after numeric-style labels, then alphabetically by label
        return (inf, inf, s)

    return sorted(labels, key=sort_key)


def choose_columns_from_df(
    df: pd.DataFrame, target_col: str | None, max_ohe_cardinality: int = 50
) -> tuple[list[str], list[str], list[str]]:
    """
    If predictors are not specified, infer numeric vs categorical. Text cols left empty by default.
    Returns (numeric_predictors, categorical_predictors, text_cols).
    """
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    obj_cols = df.select_dtypes(exclude=np.number).columns.tolist()
    numeric_predictors = [c for c in num_cols if c != target_col]
    categorical_predictors = [
        c for c in obj_cols if c != target_col and df[c].nunique(dropna=True) <= max_ohe_cardinality
    ]
    text_cols: list[str] = []
    return numeric_predictors, categorical_predictors, text_cols


def resolve_predictors(df: pd.DataFrame, numeric_predictors, categorical_predictors, target_col) -> tuple[list, list]:
    """
    Use user-specified predictor lists when provided; otherwise infer only the missing parts.
    Returns (numeric_predictors, categorical_predictors, text_cols).
    """

    need_infer_num = numeric_predictors is None
    need_infer_cat = categorical_predictors is None
    # need_infer_txt = text_cols is None

    inf_num, inf_cat, inf_txt = ([], [], [])
    if need_infer_num or need_infer_cat:  # or need_infer_txt:
        inf_num, inf_cat, inf_txt = choose_columns_from_df(df, target_col)

    nump = numeric_predictors if not need_infer_num else inf_num
    catp = categorical_predictors if not need_infer_cat else inf_cat
    # textp = text_cols if not need_infer_txt else inf_txt
    return nump, catp  # , textp


def _get_scaler(kind: str):
    kind = (kind or "none").lower()
    if kind.startswith("log:"):
        # A target kind only: log10, then the named scaler on the log values.
        from python_scripts.preprocessing.target_transform import LogTarget

        return LogTarget(_get_scaler(kind[len("log:") :]))
    if kind == "standard":
        return StandardScaler()
    if kind == "robust":
        return RobustScaler()
    if kind == "quantile":
        return QuantileTransformer()
    if kind == "minmax":
        return MinMaxScaler()
    if kind == "minmax_clip":
        # For CategoricalNB. A value outside the training range would be a category that the
        # model has no count for, so such a value takes the nearest training bound.
        return MinMaxScaler(clip=True)
    if kind == "none":
        return None
    raise ValueError("Unknown scaler kind")


def _group_by_map(series: pd.Series, mapping: dict[str, str], regex: bool = True) -> pd.Series:
    def _map_one(s: str):
        if pd.isna(s):
            return s
        for pat, label in mapping.items():
            if re.search(pat, s) if regex else pat == s:
                return label
        return s

    return series.astype(str).apply(_map_one)


def apply_group_map(Xdf: pd.DataFrame, group_maps: dict[str, dict[str, str]] | None = None) -> pd.DataFrame:
    """Relabel categorical values by the regex maps in group_maps.

    Module level, with the maps passed as kw_args, so a fitted preprocessor can be
    pickled; a closure over group_maps cannot.
    """
    Xdf = Xdf.copy()
    if group_maps:
        for col, m in group_maps.items():
            if col in Xdf.columns:
                Xdf[col] = _group_by_map(Xdf[col], m, regex=True)
    return Xdf


def make_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str] | None = None,
    *,
    cat_mode: str = "onehot",
    group_maps: dict[str, dict[str, str]] | None = None,
) -> Pipeline:
    transformers = []
    if numeric_cols:
        transformers.append(("num", "passthrough", numeric_cols))
    if categorical_cols:
        if cat_mode == "onehot":
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols))
        elif cat_mode == "passthrough":
            transformers.append(("cat", "passthrough", categorical_cols))
        else:
            raise ValueError("cat_mode must be 'onehot' or 'passthrough'")

    if not transformers:
        raise ValueError("No columns were provided to the preprocessor. The feature list is empty.")

    coltx = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)
    group_step = FunctionTransformer(apply_group_map, kw_args={"group_maps": group_maps})
    return Pipeline(steps=[("group_map", group_step), ("columns", coltx)])


def get_feature_names(preprocessor: Pipeline, input_df: pd.DataFrame) -> list[str]:
    names: list[str] = []
    coltx = preprocessor.named_steps["columns"]
    for name, trans, cols in coltx.transformers_:
        if name == "remainder" and trans == "drop":
            continue
        if hasattr(trans, "get_feature_names_out"):
            base = cols if isinstance(cols, list) else [cols]
            try:
                fn = trans.get_feature_names_out(base).tolist()
            except Exception:
                fn = trans.get_feature_names_out().tolist()
            names.extend(fn)
        else:
            if isinstance(cols, list):
                names.extend(cols)
            elif isinstance(cols, str):
                names.append(cols)
    return _distinct_names(names)


def _distinct_names(names: list) -> list:
    """The names with a mark on each repeated one.

    The category A of the column site gets the name site_A, and the file can have a
    column of that name. The numeric columns are first in the list, so they keep their names.
    """
    taken = set(names)
    seen: set = set()
    out = []
    for name in names:
        if name in seen:
            number, base = 1, f"{name} (category)"
            name = base
            while name in taken:
                number += 1
                name = f"{base} {number}"
            taken.add(name)
        seen.add(name)
        out.append(name)
    return out


def is_text_column(column) -> bool:
    """True for a column that can hold text: the type object, and the text type of pandas 3."""
    return column.dtype == object or pd.api.types.is_string_dtype(column.dtype)


def number_column_that_takes(column: pd.Series, value) -> pd.Series:
    """The column as decimals when value has a fraction and the column has whole numbers.

    pandas 3 refuses 0.01 in a column of whole numbers, and pandas 2 changed the type itself.
    """
    if pd.api.types.is_integer_dtype(column.dtype) and float(value) % 1 != 0:
        return column.astype(float)
    return column


def class_target(y):
    """Class labels that scikit-learn accepts in folds: labels of one kind.

    A column of True and False with one blank cell has labels of the kind object, and a
    column such as 0.5 and 1.5 has fractions. scikit-learn refuses both as classes, and
    the run itself fits on class numbers. Such labels become class numbers here, in the
    order of the run. Other labels stay as they are.
    """
    series = pd.Series(y)
    kind = series.dtype
    if pd.api.types.is_object_dtype(kind) or pd.api.types.is_string_dtype(kind):
        plain = all(isinstance(v, str) for v in series)
    elif pd.api.types.is_float_dtype(kind):
        plain = bool((series % 1 == 0).all())
    else:
        plain = True
    if plain:
        return y
    text = series.map(str)
    number = {label: i for i, label in enumerate(sort_class_labels_numeric_bins(sorted(set(text))))}
    return text.map(number)


# Rowan 10/13
def read_bin_thresholds(text) -> list[float]:
    """The bin thresholds typed on the page, such as "0,0.5,10,inf", as rising numbers."""
    parts = [part.strip() for part in str(text).split(",") if part.strip()]
    try:
        bins = [float(part) for part in parts]
    except ValueError:
        raise ValueError("The bin thresholds must be numbers with commas between them, such as 0,0.5,10,inf.") from None
    if len(bins) < 2 or any(not low < high for low, high in zip(bins, bins[1:], strict=False)):
        raise ValueError("The bin thresholds need at least two different numbers, from low to high, such as 0,50,inf.")
    return bins


def make_strat_labels_robust(
    ddf: pd.DataFrame,
    target_col: str,
    problem_type: str,
    test_size: float = 0.2,
    max_bins: int | Sequence[float] = 5,
    min_bins: int = 2,
) -> tuple[pd.DataFrame, bool, dict]:
    """
    Creates quantile stratification column for train/test splitting. Returns (df_with_stratify_col,
    use_stratified_split, counts).
    Regression: quantile bins with decreasing bin count until valid; falls back to no stratify.
    Classification: uses label strings if each class has >=2 samples and at least one test sample.
    """
    pt = problem_type.strip().lower()
    y = ddf[target_col]
    counts = {}

    if pt == "regression":
        if isinstance(max_bins, (list, tuple, np.ndarray, pd.Series, pd.Index)):
            bins = list(max_bins)
            if len(bins) < 2:
                return ddf.assign(BIN_LABEL=None), False, {}
            try:
                lab = pd.cut(y, bins=bins, labels=False, include_lowest=True)
            except ValueError:
                return ddf.assign(BIN_LABEL=None), False, {}
            vc = lab.value_counts()
            ok = (vc >= 2).all() and ((vc * test_size) >= 1).all()
            if ok and lab.notna().all():
                counts = vc.sort_index().to_dict()
                return ddf.assign(BIN_LABEL=lab), True, counts
            return ddf.assign(BIN_LABEL=None), False, {}
        for q in range(max_bins, min_bins - 1, -1):
            try:
                lab = pd.qcut(y, q=q, labels=False, duplicates="drop")
            except ValueError:
                ranks = y.rank(method="average") / (len(y) + 1e-9)
                lab = pd.qcut(ranks, q=q, labels=False)
            vc = lab.value_counts()
            ok = (vc >= 2).all() and ((vc * test_size) >= 1).all()
            if ok and lab.notna().all():
                counts = vc.sort_index().to_dict()
                return ddf.assign(QUANTILE_STRATIFY=lab), True, counts
        return ddf.assign(QUANTILE_STRATIFY=None), False, {}

    elif pt == "classification":
        if isinstance(max_bins, (list, tuple, np.ndarray, pd.Series, pd.Index)):
            bins = list(max_bins)
            if len(bins) < 2:
                return ddf.assign(BIN_LABEL=None), False, {}
            try:
                lab = pd.cut(y, bins=bins, labels=False, include_lowest=True)
            except ValueError:
                return ddf.assign(BIN_LABEL=None), False, {}
            vc = lab.value_counts()
            ok = (vc >= 2).all() and ((vc * test_size) >= 1).all()
            if ok and lab.notna().all():
                counts = vc.sort_index().to_dict()
                return ddf.assign(BIN_LABEL=lab), True, counts
            return ddf.assign(BIN_LABEL=None), False, {}
        lab = y.astype(str)
        vc = lab.value_counts()
        ok = (vc >= 2).all() and ((vc * test_size) >= 1).all()
        if ok:
            counts = vc.sort_index().to_dict()
            return ddf.assign(QUANTILE_STRATIFY=lab), True, counts
        else:
            return ddf.assign(QUANTILE_STRATIFY=None), False, {}

    else:
        raise ValueError("problem_type must be 'regression' or 'classification' or 'cluster'")


def _scale_pairs(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.DataFrame | None,
    y_test: pd.DataFrame | None,
    scale_X: str,
    scale_y: str,
):
    X_scaler = _get_scaler(scale_X)
    y_scaler = _get_scaler(scale_y) if y_train is not None else None

    if X_train.shape[1] == 0:
        raise ValueError("X_train has 0 columns before scaling. The transformer removed every column.")

    if X_scaler:
        X_train_s = pd.DataFrame(X_scaler.fit_transform(X_train), index=X_train.index, columns=X_train.columns)
        if X_test is not None and len(X_test) > 0:
            X_test_s = pd.DataFrame(X_scaler.transform(X_test), index=X_test.index, columns=X_test.columns)
        else:
            # Create empty DataFrame with same structure as X_train_s
            X_test_s = pd.DataFrame(columns=X_train.columns, dtype=X_train.dtypes)
    else:
        X_train_s = X_train.copy()
        X_test_s = (
            X_test.copy()
            if X_test is not None and len(X_test) > 0
            else pd.DataFrame(columns=X_train.columns, dtype=X_train.dtypes)
        )

    if y_train is not None:
        if y_scaler:
            y_train_s = pd.DataFrame(y_scaler.fit_transform(y_train), columns=y_train.columns, index=y_train.index)
            y_test_s = (
                pd.DataFrame(y_scaler.transform(y_test), columns=y_test.columns, index=y_test.index)
                if y_test is not None
                else None
            )
        else:
            y_train_s, y_test_s = y_train.copy(), (y_test.copy() if y_test is not None else None)
    else:
        y_train_s = y_test_s = None

    return X_train_s, X_test_s, y_train_s, y_test_s, X_scaler, y_scaler


def regression_report(y_true, y_pred, target_names=None, sigfig=3) -> pd.DataFrame:
    """
    Compute regression metrics through calculate_all_metrics.
    """
    from python_scripts.preprocessing.calculate_all_metrics import calculate_regression_metrics

    return calculate_regression_metrics(y_true, y_pred, target_names=target_names, sigfig=sigfig)


def visualize_regression(
    y_train: pd.DataFrame, y_train_pred: pd.DataFrame, y_test: pd.DataFrame, y_test_pred: pd.DataFrame, units: str = ""
):
    # Imported here: a model file names a function of this module, and reading the
    # file does not need the plotting library.
    import matplotlib.pyplot as plt

    tname = y_test.columns[0] if isinstance(y_test, pd.DataFrame) else "y"
    yt = y_test[tname] if isinstance(y_test, pd.DataFrame) else pd.Series(np.ravel(y_test), name="y")
    yp = y_test_pred[tname] if isinstance(y_test_pred, pd.DataFrame) else pd.Series(np.ravel(y_test_pred), name="ŷ")

    # Pred vs Actual
    plt.figure(figsize=(6, 6))
    plt.scatter(yt, yp, alpha=0.6, edgecolors="k")
    lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
    plt.plot([lo, hi], [lo, hi], linestyle="--")
    plt.xlabel(f"Actual {units}".strip())
    plt.ylabel(f"Predicted {units}".strip())
    plt.title(f"Predicted vs Actual: {tname}")
    plt.tight_layout()
    plt.show()

    # Residuals
    res = yt.values - yp.values
    plt.figure(figsize=(6, 4))
    plt.hist(res, bins=30, edgecolor="black")
    plt.axvline(0, linestyle="--")
    plt.xlabel("Residual (y − ŷ)")
    plt.ylabel("Count")
    plt.title(f"Residuals: {tname}")
    plt.tight_layout()
    plt.show()


def _ensure_numeric_series(s: pd.Series) -> pd.Series:
    if not np.issubdtype(s.dtype, np.number):
        return pd.to_numeric(s, errors="coerce")
    return s


# Models that take no negative feature value. A standard or robust scaler gives negative
# values, so a run of such a model uses the MinMax scaler.
NON_NEGATIVE_MODELS = ("MultinomialNB_classifier", "ComplementNB_classifier", "CategoricalNB_classifier")


def scaler_for_model(model_name: str, kind: str) -> str:
    """Return the feature scaler that a run of ``model_name`` uses for the requested ``kind``.

    The run record, workbook and model card state this name. Before 2026-12-22 the
    trainers changed the scaler and the records stated the requested one.
    """
    if model_name in NON_NEGATIVE_MODELS and kind in ("standard", "robust"):
        return "minmax"
    return kind


def scaler_step_for_model(model_name: str, kind: str) -> str:
    """Return the kind of scaler that is fitted for a run that states ``kind``.

    Categorical Naive Bayes has a count for the codes 0 and 1 only, so its MinMax scaler
    limits a new value to the training range. The quantile scaler has values in 0 to 1 and
    that limit by itself, so it stays. Before 0.4.0 a run with the quantile scaler used
    MinMax and the records stated quantile.
    """
    kind = scaler_for_model(model_name, kind)
    if model_name == "CategoricalNB_classifier" and kind == "minmax":
        return "minmax_clip"
    return kind

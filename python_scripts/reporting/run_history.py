"""The runs of one session, for a comparison of the models that were tried.

Each finished run adds one entry with the model, the main settings, and the scores.
The entries are in the session under ``run_history``, in the result of each run, and
in ``run_history.csv`` in the session folder. A new upload keeps the entries, and each
entry names its file. Restart starts a new session, which has no entries.
"""

from __future__ import annotations

import datetime as _dt

import pandas as pd

HISTORY_KEY = "run_history"
HISTORY_FILE = "run_history.csv"
# The oldest entries leave the list after this many runs.
MAX_RUNS = 200

# The scores of an entry, by task: the key of the result, and the column name.
_SCORES = {
    "regression": (
        ("valscore", "R² (test)"),
        ("valrmse", "RMSE (test)"),
        ("valmae", "MAE (test)"),
        ("trainscore", "R² (training)"),
    ),
    "classification": (
        ("accuracy", "Accuracy (test)"),
        ("f1score", "F1 weighted (test)"),
        ("macro_f1score", "F1 macro (test)"),
    ),
    "cluster": (
        ("test_silhouette", "Silhouette (test)"),
        ("test_davies_bouldin", "Davies-Bouldin (test)"),
        ("test_calinski_harabasz", "Calinski-Harabasz (test)"),
        ("best_k", "Clusters"),
    ),
}
_MODE_LABELS = {"simple": "Simple", "advanced": "Advanced", "automl": "AutoML"}


def model_label(name: str) -> str:
    from python_scripts.model_registry import page_name

    return page_name(name)


def random_split_text(stratify=None) -> str:
    """The sentence for a random split, with the column that it was stratified by."""
    return f"Random split, stratified by {stratify}." if stratify else "Random split."


def _text(value) -> str:
    return "" if value is None else str(value)


def selection_text(request: dict, problem_type: str, targets) -> str:
    """The feature selection method, with the targets that it read when the run has several."""
    from python_scripts.preprocessing.feature_selection import describe_selection_targets

    method = _setting(request.get("featureSelectionMethod"))
    if not method or problem_type != "regression":
        return method
    read = describe_selection_targets(str(request.get("featureSelectionTargets") or "all"), targets)
    return f"{method}, {read[0].lower()}{read[1:]}" if read else method


def _setting(value, off=("", "none", "None", None)) -> str:
    return "" if value in off else str(value)


def build_entry(
    *,
    number: int,
    model_name: str,
    problem_type: str,
    request: dict,
    result: dict,
    filename: str | None,
    features: list,
    targets: list,
    seed,
    scaler: str,
    test_size: float,
    train_rows: int | None,
    test_rows: int | None,
    digits: int = 3,
    joins: list | None = None,
    stratify: str | None = None,
) -> dict:
    """One entry of the list, with text values that the page and the CSV file show as written."""
    scores = [
        {"label": label, "value": _text(result.get(key))}
        for key, label in _SCORES.get(problem_type, ())
        if result.get(key) is not None
    ]
    score_range = ""
    ranges = result.get("score_ranges") or {}
    first = (ranges.get("scores") or [None])[0]
    if first and first.get("low") is not None and first.get("high") is not None:
        score_range = f"{first['low']:.{digits}f} to {first['high']:.{digits}f}"
    checks = result.get("data_checks") or {}
    search = _setting(request.get("hyperparameterSearch"))
    cross_validation = _setting(request.get("crossValidationType"))
    if cross_validation:
        cross_validation = f"{cross_validation}, {request.get('crossValidationFolds') or 5} folds"
        if result.get("cross_validation_error"):
            cross_validation += ", no scores"
    return {
        "run": int(number),
        "time": _dt.datetime.now().astimezone().replace(microsecond=0).isoformat(sep=" "),
        "file": _text(filename),
        "joined_files": [_text((join.get("second_file") or {}).get("filename")) for join in joins or []],
        "task": problem_type,
        "model": model_label(model_name),
        "model_name": str(model_name),
        "mode": _MODE_LABELS.get(str(request.get("modelingMode") or "simple"), str(request.get("modelingMode"))),
        "targets": [str(t) for t in targets],
        "features": [str(f) for f in features],
        "scores": scores,
        "score_range": score_range,
        "train_rows": int(train_rows) if train_rows else None,
        "test_rows": int(test_rows) if test_rows else None,
        "seed": seed,
        "test_size": float(test_size),
        "scaler": _text(scaler),
        "split": _text(result.get("split_note")) or random_split_text(stratify),
        "target_transform": _setting(result.get("target_transform")),
        "feature_selection": selection_text(request, problem_type, targets),
        "outliers": _setting(request.get("outlierMethod")),
        "hyperparameter_search": search,
        "cross_validation": cross_validation,
        "warnings": len(checks.get("warnings") or []),
        "trained_past_blocking_check": bool(checks.get("forced")),
    }


def add_entry(history, entry: dict) -> list:
    """The list with ``entry`` at the end, and at most MAX_RUNS entries."""
    entries = [e for e in (history or []) if isinstance(e, dict)]
    entries.append(entry)
    return entries[-MAX_RUNS:]


# The page shows the newest entries. The CSV file has every entry.
PAGE_RUNS = 50


def page_entries(history) -> list:
    """The newest entries for the page, with the count of the features in place of their names."""
    out = []
    for entry in (history or [])[-PAGE_RUNS:]:
        short = {k: v for k, v in entry.items() if k != "features"}
        short["feature_count"] = len(entry.get("features") or [])
        out.append(short)
    return out


def next_number(history) -> int:
    numbers = [int(e.get("run", 0)) for e in (history or []) if isinstance(e, dict)]
    return (max(numbers) if numbers else 0) + 1


def history_frame(history) -> pd.DataFrame:
    """One line for each run, with one column for each score name that a run of the list has."""
    lines = []
    for entry in history or []:
        line = {
            "Run": entry.get("run"),
            "Time": entry.get("time"),
            "File": entry.get("file"),
            "Joined files": ", ".join(entry.get("joined_files") or []),
            "Task": entry.get("task"),
            "Model": entry.get("model"),
            "Mode": entry.get("mode"),
            "Targets": ", ".join(entry.get("targets") or []),
            "Feature count": len(entry.get("features") or []),
            "Features": ", ".join(entry.get("features") or []),
        }
        for score in entry.get("scores") or []:
            line[score["label"]] = score["value"]
        line["Range of the first score"] = entry.get("score_range")
        line.update(
            {
                "Training rows": entry.get("train_rows"),
                "Test rows": entry.get("test_rows"),
                "Seed": entry.get("seed"),
                "Test size": entry.get("test_size"),
                "Feature scaler": entry.get("scaler"),
                "Split": entry.get("split"),
                "Target transform": entry.get("target_transform"),
                "Feature selection": entry.get("feature_selection"),
                "Outlier handling": entry.get("outliers"),
                "Hyperparameter search": entry.get("hyperparameter_search"),
                "Cross-validation": entry.get("cross_validation"),
                "Data warnings": entry.get("warnings"),
                "Trained past a blocking data check": "yes" if entry.get("trained_past_blocking_check") else "no",
            }
        )
        lines.append(line)
    frame = pd.DataFrame(lines)
    if frame.empty:
        return frame
    # The score columns of every task come after the feature columns, in the order of first use.
    fixed_end = [
        "Range of the first score",
        "Training rows",
        "Test rows",
        "Seed",
        "Test size",
        "Feature scaler",
        "Split",
        "Target transform",
        "Feature selection",
        "Outlier handling",
        "Hyperparameter search",
        "Cross-validation",
        "Data warnings",
        "Trained past a blocking data check",
    ]
    start = [c for c in frame.columns if c not in fixed_end]
    return frame[start + fixed_end]


def write_history_file(history, path) -> None:
    from python_scripts.helpers import text_cells_as_text

    # Excel on Windows reads "R²" in a CSV file as "RÂ²" unless the file starts with this mark.
    text_cells_as_text(history_frame(history)).to_csv(path, index=False, encoding="utf-8-sig")

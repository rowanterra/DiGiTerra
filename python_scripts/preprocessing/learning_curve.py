"""Learning curve of a run: the cross-validated score at each number of training rows.

The curve uses only the training rows of the run.
Each point fits the pipeline of the run (text columns, fill, scaler, model, target
transform) on a random subset of the training part of each fold, and scores the
rows of the fold that were left out. A grouped run keeps each group in one fold.

The curve is a figure for one question: does the score still rise with more rows.
Feature selection and outlier handling of the run are not repeated inside the folds.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CURVE_FILE = "learning_curve.png"
FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)
FOLDS = 5
MIN_TRAINING_ROWS = 30
MIN_GROUPS = 3
SCORE = {"regression": ("r2", "R²"), "classification": ("accuracy", "accuracy")}

RISING = (
    "and the curve still rises at the largest size, so more samples of the same kind would probably raise the score."
)
NO_GAIN = "and the curve shows no clear gain from more rows of the same kind."

TIME_REASON = (
    "No learning curve is plotted for a time-ordered split, "
    "because random subsets of the training rows would mix earlier and later rows."
)


def wanted(value) -> bool:
    """True when the request asks for the curve; the page sends true, a file of settings may send text."""
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1", "on"}
    return bool(value)


def _fitted_settings(model):
    """The model with the settings a hyperparameter search chose, so the curve does not repeat the search."""
    return getattr(model, "best_estimator_", model)


def _folds(problem_type, y, groups, seed):
    """(splitter, fold count, reason). reason is text when the rows do not allow folds."""
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

    if groups is not None:
        count = len(pd.unique(groups))
        if count < MIN_GROUPS:
            return None, 0, f"The training rows have {count} groups, and the curve needs {MIN_GROUPS} or more."
        folds = min(FOLDS, count)
        return GroupKFold(n_splits=folds), folds, None
    if problem_type == "classification":
        smallest = int(pd.Series(np.asarray(y).ravel()).value_counts().min())
        if smallest < 2:
            return None, 0, "One class has a single training row, and each fold needs a row of every class."
        folds = min(FOLDS, smallest)
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed), folds, None
    return KFold(n_splits=FOLDS, shuffle=True, random_state=seed), FOLDS, None


def learning_curve_values(
    df: pd.DataFrame,
    train_labels,
    indicator_names,
    predictor_names,
    model,
    scaler: str,
    useTransformer: str,
    transformer_cols,
    seed: int,
    problem_type: str,
    y_scaler_type: str = "none",
    fill_plan=None,
    split_plan=None,
    on_step=None,
) -> dict:
    """The values of the curve, or a ``reason`` when the curve is not drawn.

    train_labels: index labels of the training rows of the run in ``df``.
    on_step(done, total): called before each size, for the progress line and a stop request.
    Returns score, score_label, folds, unit, points [{rows, validation, low, high, spread,
    training, fold_values}], skipped (sizes at which a fold did not fit) and reason.
    """
    from sklearn.model_selection import learning_curve
    from sklearn.utils import check_random_state

    from python_scripts.helpers import columns_of_the_model, cross_validation_pipeline
    from python_scripts.preprocessing.hyperparameter_search import chooses_settings_on_folds, cross_validate_groups
    from python_scripts.preprocessing.split_fill import unfilled_columns, with_target_zeros_replaced
    from python_scripts.preprocessing.utilities import class_target

    scoring, score_label = SCORE[problem_type]
    out = {"score": scoring, "score_label": score_label, "points": [], "folds": 0, "skipped": 0, "reason": None}
    method = getattr(split_plan, "method", "random") if split_plan is not None else "random"
    column = getattr(split_plan, "column", None) if method != "random" else None
    if method == "time":
        out["reason"] = TIME_REASON
        return out
    if problem_type == "classification" and len(predictor_names) != 1:
        out["reason"] = "The curve needs one target column for a classification run."
        return out

    keep = list(dict.fromkeys(list(indicator_names) + list(predictor_names) + ([column] if column else [])))
    frame = df.loc[df.index.isin(pd.Index(train_labels)), keep].copy()
    frame = frame.dropna(subset=list(predictor_names))
    numeric, encoded = columns_of_the_model(frame[list(indicator_names)], useTransformer, transformer_cols)
    frame = frame.dropna(subset=unfilled_columns(fill_plan, numeric + encoded))
    frame = with_target_zeros_replaced(fill_plan, frame, predictor_names)
    out["training_rows"] = int(len(frame))
    if len(frame) < MIN_TRAINING_ROWS:
        out["reason"] = (
            f"The run has {len(frame)} training rows without blanks, and the curve needs {MIN_TRAINING_ROWS} or more."
        )
        return out

    X_raw = frame[list(indicator_names)]
    y_raw = frame[list(predictor_names)]
    y_values = y_raw.iloc[:, 0] if y_raw.shape[1] == 1 else y_raw
    if problem_type == "classification":
        y_values = class_target(y_values)
    groups = frame[column].astype(str).values if method == "group" and column else None
    splitter, folds, reason = _folds(problem_type, y_values, groups, seed)
    if reason:
        out["reason"] = reason
        return out
    out["folds"] = folds
    out["unit"] = "groups" if groups is not None else "rows"
    out["group_column"] = str(column) if groups is not None else None

    pipeline = cross_validation_pipeline(
        X_raw,
        _fitted_settings(model),
        scaler,
        useTransformer,
        transformer_cols,
        problem_type,
        y_scaler_type,
        fill_plan,
    )
    inner_folds = groups is not None and chooses_settings_on_folds(pipeline)
    if inner_folds:
        # The same order of rows as learning_curve draws from the seed.
        order = check_random_state(seed)
        outer = [(order.permutation(train), test) for train, test in splitter.split(X_raw, y_values, groups)]
    for step, fraction in enumerate(FRACTIONS):
        if on_step is not None:
            on_step(step, len(FRACTIONS))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # The same seed at each size gives the same order of rows, so a larger
            # subset contains the smaller one.
            if inner_folds:
                size = int(fraction * len(outer[0][0]))
                scores = cross_validate_groups(
                    pipeline,
                    X_raw,
                    y_values,
                    groups,
                    [(train[:size], test) for train, test in outer],
                    scoring,
                    seed=seed,
                    return_train_score=True,
                    error_score=np.nan,
                )
                sizes, train_scores, valid_scores = [size], [scores["train_score"]], [scores["test_score"]]
            else:
                sizes, train_scores, valid_scores = learning_curve(
                    pipeline,
                    X_raw,
                    y_values,
                    groups=groups,
                    cv=splitter,
                    train_sizes=[fraction],
                    scoring=scoring,
                    shuffle=True,
                    random_state=seed,
                    error_score=np.nan,
                    n_jobs=1,
                )
        valid = np.asarray(valid_scores[0], dtype=float)
        train = np.asarray(train_scores[0], dtype=float)
        if not np.all(np.isfinite(valid)):
            # A subset without a row of each class, or one too small for the model.
            out["skipped"] += 1
            continue
        out["points"].append(
            {
                "rows": int(sizes[0]),
                "validation": float(valid.mean()),
                "low": float(valid.min()),
                "high": float(valid.max()),
                "spread": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
                "training": float(np.nanmean(train)),
                "fold_values": [float(v) for v in valid],
            }
        )
    if len(out["points"]) < 2:
        out["points"] = []
        out["reason"] = "The model did not fit on the smaller subsets of the training rows, so no curve is plotted."
    return out


def curve_text(curve: dict, digits: int = 3) -> str:
    """Plain sentences for the curve: the last two sizes, the fold range, and what the change shows."""
    if not curve:
        return ""
    if curve.get("reason"):
        return curve["reason"]
    points = curve.get("points") or []
    if len(points) < 2:
        return ""
    # The folds leave out the same rows at each size, so the values of one fold can be compared.
    last, before = points[-1], points[max(0, len(points) - 3)]
    label = curve["score_label"]
    folds = curve["folds"]
    changes = np.asarray(last["fold_values"]) - np.asarray(before["fold_values"])
    rose = int((changes > 0).sum())
    last_step = last["validation"] - points[-2]["validation"]

    def r(v):
        return f"{v:.{digits}f}"

    text = (
        f"With {last['rows']} training rows the cross-validated {label} is {r(last['validation'])} "
        f"({folds} folds, {r(last['low'])} to {r(last['high'])}), and with {before['rows']} rows "
        f"{r(before['validation'])}. The score rose in {rose} of {folds} folds, "
    )
    if folds < FOLDS:
        text += f"but with fewer than {FOLDS} folds the curve does not show whether more rows would raise the score."
    elif rose == folds and last_step > 0:
        text += RISING
    else:
        text += NO_GAIN
    return text


def plot_curve(curve: dict, out_path: Path, model_label: str = "") -> Path:
    """Plot the validation and training score at each number of training rows, with the range of the folds."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from python_scripts.plotting.graphics_pdf import add_run_page
    from python_scripts.plotting.plot_style import drawing

    points = curve["points"]
    rows = [p["rows"] for p in points]
    with drawing():
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.fill_between(
            rows, [p["low"] for p in points], [p["high"] for p in points], color="#9aa7a3", alpha=0.35, linewidth=0
        )
        ax.plot(
            rows, [p["validation"] for p in points], color="black", marker="o", markersize=5, linewidth=1.3,
            label=f"Validation rows (mean of {curve['folds']} folds, band: lowest to highest fold)",
        )  # fmt: skip
        ax.plot(
            rows, [p["training"] for p in points], color="black", marker="s", markersize=4, markerfacecolor="white",
            linewidth=1.0, linestyle="--", label="Training rows",
        )  # fmt: skip
        ax.set_xlabel("Number of training rows", fontsize=9)
        ax.set_ylabel(f"Cross-validated {curve['score_label']}", fontsize=9)
        ax.set_xticks(rows)
        ax.tick_params(labelsize=8)
        ax.grid(False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        title = "Learning curve from the training rows of the run"
        ax.set_title(f"{title}: {model_label}" if model_label else title, fontsize=9, loc="left")
        ax.legend(fontsize=7.5, frameon=False, loc="best")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, facecolor="white")
        add_run_page(fig)
        plt.close(fig)
    return out_path


def curve_sheet(curve: dict, digits: int = 3) -> dict[str, pd.DataFrame]:
    """The sheet of the workbook for the curve, by sheet name."""
    if not curve:
        return {}
    if curve.get("reason"):
        return {"Learning Curve": pd.DataFrame({"Training rows": ["not plotted"], "Note": [curve["reason"]]})}
    label = curve["score_label"]
    frame = pd.DataFrame(
        [
            {
                "Training rows": p["rows"],
                f"Validation {label} (mean of folds)": round(p["validation"], digits),
                "Lowest fold": round(p["low"], digits),
                "Highest fold": round(p["high"], digits),
                "Standard deviation of folds": round(p["spread"], digits),
                f"Training {label}": round(p["training"], digits),
            }
            for p in curve["points"]
        ]
    )
    return {"Learning Curve": frame}

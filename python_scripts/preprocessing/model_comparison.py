"""Compare candidate models by cross-validation before one is chosen.

The AutoML page offered "Let AutoML choose", and the page then quietly sent a
random forest. This module is what makes the choice: every candidate is scored
by the same folds, repeated over several seeds, and the candidate with the best
mean score is trained. The fold scores are drawn as one box per candidate, in
the style of the seed sweep of the computational prospecting paper (Terra et
al., 2026, Supplementary Table), so a winner separated from the field by less
than the fold-to-fold spread is shown as such rather than announced alone.

The candidates are trained with an empty form, so each takes its scikit-learn
defaults through the same trainer the run uses; the winner is then trained by
the ordinary route, with whatever the form carries.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from python_scripts.preprocessing.split_fill import fold_fill_steps, unfilled_columns, with_target_zeros_replaced
from python_scripts.preprocessing.utilities import class_target

logger = logging.getLogger(__name__)

# The shortlist scored when no model is chosen. Every entry is in MODEL_REGISTRY
# and trains from an empty form.
CANDIDATES = {
    "regression": [
        "Linear",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "K-Nearest",
        "SVM",
        "RF",
        "ExtraTrees",
        "gradient_boosting",
    ],
    "classification": [
        "Logistic_classifier",
        "KNeighbors_classifier",
        "SVC_classifier",
        "RF_classifier",
        "ExtraTrees_classifier",
        "GradientBoosting_classifier",
        "GaussianNB_classifier",
    ],
}
SCORING = {"regression": "r2", "classification": "accuracy"}
SCORE_LABEL = {"regression": "R²", "classification": "accuracy"}
# Names shown on the page for the registry names above.
LABELS = {
    "Linear": "Linear regression",
    "Ridge": "Ridge",
    "Lasso": "Lasso",
    "ElasticNet": "Elastic net",
    "K-Nearest": "k-nearest neighbors",
    "SVM": "Support vector machine",
    "RF": "Random forest",
    "ExtraTrees": "Extra trees",
    "gradient_boosting": "Gradient boosting",
    "Logistic_classifier": "Logistic regression",
    "KNeighbors_classifier": "k-nearest neighbors",
    "SVC_classifier": "Support vector machine",
    "RF_classifier": "Random forest",
    "ExtraTrees_classifier": "Extra trees",
    "GradientBoosting_classifier": "Gradient boosting",
    "GaussianNB_classifier": "Gaussian naive Bayes",
}


def label(name):
    return LABELS.get(name, str(name).replace("_classifier", "").replace("_", " "))


DEFAULT_SEEDS = 3
DEFAULT_FOLDS = 5
LARGE_FRAME_ROWS = 5000  # above this, one seed keeps the comparison to minutes
COMPARISON_PNG = "model_comparison.png"
COMPARISON_CSV = "model_comparison.csv"


# Registry name to the scikit-learn class the trainer of that name builds, with
# the defaults an empty form gives it. Only the candidates above are listed.
_CLASSES = {
    "Linear": ("sklearn.linear_model", "LinearRegression", {}),
    "Ridge": ("sklearn.linear_model", "Ridge", {}),
    "Lasso": ("sklearn.linear_model", "Lasso", {}),
    "ElasticNet": ("sklearn.linear_model", "ElasticNet", {}),
    "K-Nearest": ("sklearn.neighbors", "KNeighborsRegressor", {}),
    "SVM": ("sklearn.svm", "SVR", {}),
    "RF": ("sklearn.ensemble", "RandomForestRegressor", {"n_estimators": 100, "random_state": "seed"}),
    "ExtraTrees": ("sklearn.ensemble", "ExtraTreesRegressor", {"n_estimators": 100, "random_state": "seed"}),
    "gradient_boosting": ("sklearn.ensemble", "GradientBoostingRegressor", {"random_state": "seed"}),
    "Logistic_classifier": ("sklearn.linear_model", "LogisticRegression", {"max_iter": 1000, "random_state": "seed"}),
    "KNeighbors_classifier": ("sklearn.neighbors", "KNeighborsClassifier", {}),
    "SVC_classifier": ("sklearn.svm", "SVC", {"random_state": "seed"}),
    "RF_classifier": ("sklearn.ensemble", "RandomForestClassifier", {"n_estimators": 100, "random_state": "seed"}),
    "ExtraTrees_classifier": (
        "sklearn.ensemble",
        "ExtraTreesClassifier",
        {"n_estimators": 100, "random_state": "seed"},
    ),
    "GradientBoosting_classifier": ("sklearn.ensemble", "GradientBoostingClassifier", {"random_state": "seed"}),
    "GaussianNB_classifier": ("sklearn.naive_bayes", "GaussianNB", {}),
}


def _estimator_for(name: str, seed: int, task: str):
    """A fresh estimator for a registry name, with the defaults an empty form gives it."""
    module, cls, kwargs = _CLASSES[name]
    est_cls = getattr(__import__(module, fromlist=[cls]), cls)
    return est_cls(**{k: (seed if v == "seed" else v) for k, v in kwargs.items()})


def compare_candidates(
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    scaler,
    candidates: list[str] | None = None,
    seeds: int = DEFAULT_SEEDS,
    folds: int = DEFAULT_FOLDS,
    seed: int = 42,
    fill_plan=None,
    out_dir: Path | None = None,
    progress=None,
    target_transformer=None,
    groups=None,
    time_order=None,
    categorical_cols=None,
) -> dict:
    """Score every candidate on the same folds; return the pick and the record.

    X is the raw predictor frame after one-hot encoding is not needed (numeric
    columns only; text columns are dropped here, as the comparison is a ranking,
    not the run). Returns {"chosen": name, "scores": {name: [fold scores]},
    "summary": [{model, mean, std, n}], "png": path, "csv": path, "note": str}.
    """
    names = list(candidates or CANDIDATES.get(task, []))
    # Columns that the run encodes as categories are encoded here as well, so the
    # candidates are ranked on the features of the run. Other text columns are left out.
    encoded = [c for c in (categorical_cols or []) if c in X.columns]
    numeric = X.select_dtypes(include=np.number)
    numeric_names = [c for c in numeric.columns if c not in encoded]
    if encoded:
        numeric = X[numeric_names + encoded]
    if numeric.shape[1] == 0 or len(names) == 0:
        return {"chosen": None, "scores": {}, "summary": [], "note": "No numeric features to compare on."}
    if len(numeric) > LARGE_FRAME_ROWS:
        seeds = 1
    y_values = y.iloc[:, 0] if isinstance(y, pd.DataFrame) else y
    keep = y_values.notna()
    numeric, y_values = numeric[keep], y_values[keep]
    keep = numeric[unfilled_columns(fill_plan, numeric_names)].notna().all(axis=1)
    numeric, y_values = numeric[keep], y_values[keep]
    y_values = with_target_zeros_replaced(fill_plan, y_values.to_frame(), [y_values.name]).iloc[:, 0]
    if task == "classification":
        y_values = class_target(y_values)

    # A time-ordered run ranks the candidates on folds whose training rows are
    # earlier than the scored rows. The folds have no random part, so one round is run.
    ordered = False
    if time_order is not None:
        order = pd.Series(time_order).reindex(numeric.index)
        if order.notna().all():
            from python_scripts.preprocessing.splitting import _order_keys

            positions = np.argsort(_order_keys(order, str(order.name)), kind="mergesort")
            numeric, y_values = numeric.iloc[positions], y_values.iloc[positions]
            ordered = True
            seeds = 1

    fold_groups, n_groups = None, 0
    if groups is not None:
        aligned = pd.Series(groups).reindex(numeric.index).astype(str)
        n_groups = int(aligned.nunique())
        if n_groups >= 2:
            fold_groups = aligned.to_numpy()

    scores: dict[str, list[float]] = {}
    done = 0
    total = len(names) * seeds
    for name in names:
        try:
            est = _estimator_for(name, seed, task)
        except Exception as e:
            logger.info("Candidate %s skipped: %s", name, e)
            continue
        steps = fold_fill_steps(fill_plan, numeric.columns)
        if encoded:
            from sklearn.compose import ColumnTransformer
            from sklearn.preprocessing import OneHotEncoder

            steps.append(
                (
                    "encode",
                    ColumnTransformer(
                        [
                            ("numeric", "passthrough", numeric_names),
                            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), encoded),
                        ]
                    ),
                )
            )
        if scaler is not None:
            steps.append(("scaler", clone(scaler)))
        if target_transformer is not None and task == "regression":
            # The candidates are ranked on the target the run will fit, such as its logarithm.
            from sklearn.compose import TransformedTargetRegressor

            est = TransformedTargetRegressor(regressor=est, transformer=clone(target_transformer), check_inverse=False)
        steps.append(("model", est))
        pipe = Pipeline(steps)
        per_fold: list[float] = []
        for s in range(seeds):
            rs = int(seed) + s
            if ordered:
                from sklearn.model_selection import TimeSeriesSplit

                cv = TimeSeriesSplit(n_splits=folds)
            elif fold_groups is not None:
                # A grouped run ranks the candidates on grouped folds, so no group is on both sides.
                from sklearn.model_selection import GroupKFold

                cv = GroupKFold(n_splits=min(folds, n_groups), shuffle=True, random_state=rs)
            else:
                cv = (
                    StratifiedKFold(n_splits=folds, shuffle=True, random_state=rs)
                    if task == "classification"
                    else KFold(n_splits=folds, shuffle=True, random_state=rs)
                )
            try:
                res = cross_val_score(
                    pipe, numeric, y_values, cv=cv, groups=fold_groups, scoring=SCORING[task], error_score=np.nan
                )
                per_fold.extend(float(v) for v in res)
            except Exception as e:
                logger.info("Candidate %s failed on seed %s: %s", name, rs, e)
            done += 1
            if progress is not None:
                progress(int(100 * done / total), f"Comparing {name} ({done} of {total} rounds)")
        finite = [v for v in per_fold if np.isfinite(v)]
        if finite:
            scores[name] = finite

    if not scores:
        return {"chosen": None, "scores": {}, "summary": [], "note": "No candidate could be scored."}
    summary = sorted(
        (
            {"model": n, "mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}
            for n, v in scores.items()
        ),
        key=lambda r: r["mean"],
        reverse=True,
    )
    chosen = summary[0]["model"]
    runner_up = summary[1] if len(summary) > 1 else None
    margin = (summary[0]["mean"] - runner_up["mean"]) if runner_up else None
    spread = summary[0]["std"]
    metric = SCORE_LABEL[task]
    if runner_up is None:
        note = f"{label(chosen)} was the only candidate scored."
    elif margin is not None and margin < spread:
        note = (
            f"{label(chosen)} scored best (mean {metric} {summary[0]['mean']:.3f}). The lead over "
            f"{label(runner_up['model'])} ({runner_up['mean']:.3f}) is smaller than the fold-to-fold spread "
            f"({spread:.3f}), and the two models are not separable on this data."
        )
    else:
        note = (
            f"{label(chosen)} scored best (mean {metric} {summary[0]['mean']:.3f}). The second-best model, "
            f"{label(runner_up['model'])}, scored {runner_up['mean']:.3f}."
        )
    for row in summary:
        row["label"] = label(row["model"])
    record = {
        "chosen": chosen,
        "chosen_label": label(chosen),
        "scores": scores,
        "summary": summary,
        "note": note,
        "seeds": seeds,
        "folds": folds,
    }
    if out_dir is not None:
        try:
            from python_scripts.plotting.plot_style import graphic

            figure = Path(out_dir) / COMPARISON_PNG
            with graphic("Candidate model comparison", figure):
                plot_comparison(scores, summary, task, seeds, folds, figure)
            record["png"] = str(figure)
            rows = [{"model": n, "fold": i + 1, SCORING[task]: v} for n, vs in scores.items() for i, v in enumerate(vs)]
            from python_scripts.helpers import text_cells_as_text

            text_cells_as_text(pd.DataFrame(rows)).to_csv(Path(out_dir) / COMPARISON_CSV, index=False)
            record["csv"] = str(Path(out_dir) / COMPARISON_CSV)
        except Exception as e:
            logger.warning("Model comparison figure not written: %s", e)
    return record


def plot_comparison(scores: dict, summary: list[dict], task: str, seeds: int, folds: int, out_path: Path) -> Path:
    """One box per candidate of its fold scores, best at the top, journal style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from python_scripts.plotting.graphics_pdf import add_run_page
    from python_scripts.plotting.plot_style import drawing

    order = [r["model"] for r in summary][::-1]  # best at the top of a horizontal plot
    data = [scores[n] for n in order]
    with drawing():
        fig, ax = plt.subplots(figsize=(6.5, max(2.4, 0.42 * len(order) + 1.2)))
        box = ax.boxplot(
            data,
            orientation="horizontal",
            widths=0.6,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.2},
            whiskerprops={"color": "black", "linewidth": 0.9},
            capprops={"color": "black", "linewidth": 0.9},
            boxprops={"linewidth": 0.9, "edgecolor": "black", "facecolor": "white"},
        )
        box["boxes"][-1].set_facecolor("#9aa7a3")  # the chosen model, filled
        rng = np.random.default_rng(0)
        for i, vals in enumerate(data, start=1):
            ax.scatter(
                vals,
                i + rng.uniform(-0.15, 0.15, len(vals)),
                s=9,
                facecolors="none",
                edgecolors="black",
                linewidths=0.6,
                zorder=3,
            )
        ax.set_yticks(range(1, len(order) + 1))
        ax.set_yticklabels([label(n) for n in order], fontsize=8)
        ax.set_xlabel(
            f"Cross-validated {SCORE_LABEL[task]} ({folds} folds, {seeds} seed{'s' if seeds != 1 else ''})", fontsize=9
        )
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(False)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_title("Candidate models on the same folds; the filled box is the model chosen", fontsize=9, loc="left")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, facecolor="white")
        add_run_page(fig)
        plt.close(fig)
    return out_path

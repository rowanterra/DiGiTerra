"""Baseline predictors scored on the same validation split as the model.

A regression baseline predicts the training mean of each target for every
validation row. A classification baseline predicts the most common training
class. A model that does not score higher than these has learned nothing beyond the
target distribution, and the report says so next to the score. The report states that
the model scores higher only when the difference is more than chance gives on the test
rows. Classification uses an exact binomial test of the accuracy. Regression uses a
one-sided paired t test of the squared errors of the model and of the training mean.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
from scipy.stats import binomtest, pearsonr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_squared_error, r2_score

# The report states that the model scores higher than the baseline when chance gives the
# difference on the test rows with a probability below this value.
BEATS_BASELINE_ALPHA = 0.05


def _as_2d(values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    return arr.reshape(-1, 1) if arr.ndim == 1 else arr


SMALL_TEST_SET_ROWS = 10


def _relation_p_value(yte: np.ndarray, y_pred) -> float | None:
    """One-sided p value that the predictions rise with the measured values on the test rows.

    The test is the Pearson correlation of each target with its predictions, with the
    alternative that the correlation is above 0. With several targets, the smallest p value
    is multiplied by the number of targets (Bonferroni). That holds for targets that move
    together, as measurements of one sample do. Fisher's method, used before, takes the
    targets as independent and gave 15 percent of the models on noise a gain with 4 related
    targets (2026-12-27). A target with one measured value has nothing to predict and is
    left out. None when there are fewer than 3 test rows, or no target is left.

    A paired t test of the squared errors was used first (2026-12-22). With 8 test rows
    and a strong relation (median R2 of 0.68) that test called 54 percent of the models
    chance, because a few large errors set the spread of the differences. The correlation
    test accepted 93 percent or more of such models and about 4 percent of models on noise.
    """
    pred = _as_2d(y_pred)
    if pred.shape != yte.shape or yte.shape[0] < 3:
        return None
    values = []
    for column in range(yte.shape[1]):
        measured, predicted = yte[:, column], pred[:, column]
        keep = np.isfinite(measured) & np.isfinite(predicted)
        measured, predicted = measured[keep], predicted[keep]
        if measured.size < 3 or np.ptp(measured) == 0:
            continue
        # One predicted value for every row states nothing about the target.
        flat = np.ptp(predicted) == 0
        values.append(1.0 if flat else float(pearsonr(measured, predicted, alternative="greater").pvalue))
    if not values:
        return None
    return min(1.0, min(values) * len(values))


def regression_baseline(y_train, y_test, model_r2: float | None, y_pred=None) -> dict:
    """Score a predict-the-training-mean baseline on the validation rows.

    With ``y_pred``, the model scores higher than the baseline only when its R² is above
    the baseline and above 0 and the one-sided correlation test of the test rows gives p below 0.05.
    On random targets a model has an R² above 0 in a share of the runs by chance, and
    R² above 0 alone reported a gain in 6 of 20 such runs (2026-12-22).
    """
    ytr = _as_2d(y_train)
    yte = _as_2d(y_test)
    means = np.nanmean(ytr, axis=0)
    pred = np.tile(means, (yte.shape[0], 1))
    r2 = float(r2_score(yte, pred)) if yte.shape[0] > 1 else float("nan")
    rmse = float(np.sqrt(mean_squared_error(yte, pred)))
    beats = None
    verdict = None
    p_value = None
    n_test = int(yte.shape[0])
    if model_r2 is not None and np.isfinite(model_r2) and np.isfinite(r2):
        # The training mean scores at or below 0 on the test rows. A model at or below 0
        # is no better than the mean of the test rows, so a higher negative score is not a gain.
        beats = bool(model_r2 > max(r2, 0.0))
        if not beats and model_r2 > r2:
            verdict = (
                "The model scores above the baseline and at or below 0. "
                "The score does not show that the model predicts better than a mean."
            )
        elif beats and y_pred is not None:
            p_value = _relation_p_value(yte, y_pred)
            if p_value is None or p_value >= BEATS_BASELINE_ALPHA:
                beats = False
                rows = "1 test row" if n_test == 1 else f"{n_test:,} test rows"
                if n_test < SMALL_TEST_SET_ROWS:
                    verdict = (
                        f"The test set of {rows} is too small to tell whether the model scores higher "
                        "than the baseline."
                    )
                else:
                    verdict = (
                        f"The model scores higher than the baseline by no more than chance gives on {rows}, "
                        "and the difference could be chance."
                    )
    return {
        "verdict": verdict,
        "p_value": round(p_value, 4) if p_value is not None else None,
        "test_rows": n_test,
        "kind": "regression",
        "description": "Predicting the training mean",
        "metric": "R²",
        "baseline_value": round(r2, 4) if np.isfinite(r2) else None,
        "model_value": round(float(model_r2), 4) if model_r2 is not None and np.isfinite(model_r2) else None,
        # The page rounds these once. Rounding the 4-decimal values again gave 0.934 beside 0.933 of the table.
        "baseline_exact": float(r2) if np.isfinite(r2) else None,
        "model_exact": float(model_r2) if model_r2 is not None and np.isfinite(model_r2) else None,
        "baseline_rmse": round(rmse, 6),
        "training_mean": [float(m) for m in means],
        "model_beats_baseline": beats,
    }


def classification_baseline(y_train, y_test, model_accuracy: float | None) -> dict:
    """Score a predict-the-most-common-class baseline on the validation rows."""
    ytr = [str(v) for v in np.ravel(np.asarray(y_train))]
    yte = np.array([str(v) for v in np.ravel(np.asarray(y_test))])
    majority, count = Counter(ytr).most_common(1)[0]
    pred = np.full(yte.shape, majority)
    acc = float(accuracy_score(yte, pred))
    bal = float(balanced_accuracy_score(yte, pred)) if len(set(yte)) > 1 else acc
    beats = None
    verdict = None
    chance = None
    p_value = None
    reference = None
    n_test = int(len(yte))
    if model_accuracy is not None and np.isfinite(model_accuracy):
        # The most common training class can be a rare class of the test rows, and the
        # baseline is then below the accuracy of a random guess. The model is compared
        # with the higher of the two, and the difference has to be more than chance
        # gives on this number of test rows (exact one-sided binomial test, 0.05).
        # The test rows are seldom balanced. A model with no information that predicts one
        # class scores the share of that class, and the largest class share of the test
        # rows is the highest such score. With 3 shuffled classes and 30 test rows this
        # share was 0.40 or more, and a comparison with 1/3 reported a gain in 4 of 9 runs.
        classes = len(set(ytr) | set(yte.tolist()))
        chance = 1.0 / classes if classes else None
        largest_share = max(Counter(yte.tolist()).values()) / n_test if n_test else 0.0
        reference = max(acc, chance or 0.0, largest_share)
        beats = False
        if model_accuracy > reference and n_test:
            correct = int(round(float(model_accuracy) * n_test))
            p_value = float(binomtest(correct, n_test, min(reference, 1.0), alternative="greater").pvalue)
            beats = bool(p_value < BEATS_BASELINE_ALPHA)
        if not beats and model_accuracy > acc:
            rows = "1 test row" if n_test == 1 else f"{n_test:,} test rows"
            verdict = (
                f"The model scores higher than the baseline by no more than chance gives on {rows}, "
                "and the difference could be chance."
            )
    return {
        "verdict": verdict,
        "chance_value": round(chance, 4) if chance is not None else None,
        "reference_value": round(reference, 4) if reference is not None else None,
        "p_value": round(p_value, 4) if p_value is not None else None,
        "test_rows": n_test,
        "kind": "classification",
        "description": f"Predicting the most common training class ({majority}, {count} of {len(ytr)} training rows)",
        "metric": "accuracy",
        "baseline_value": round(acc, 4),
        "model_value": round(float(model_accuracy), 4) if model_accuracy is not None else None,
        "baseline_exact": acc,
        "model_exact": float(model_accuracy) if model_accuracy is not None and np.isfinite(model_accuracy) else None,
        "baseline_balanced_accuracy": round(bal, 4),
        "majority_class": majority,
        "classes_not_in_test": sorted(set(ytr) - set(yte.tolist())),
        "model_beats_baseline": beats,
    }


def baseline_for_frame(y_train: pd.DataFrame | pd.Series, y_test, kind: str, model_value: float | None) -> dict:
    if kind == "classification":
        return classification_baseline(y_train, y_test, model_value)
    return regression_baseline(y_train, y_test, model_value)

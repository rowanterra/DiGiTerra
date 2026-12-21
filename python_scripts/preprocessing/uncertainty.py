"""How much to trust one prediction, rather than the model as a whole.

A regression result reports one number per row and says nothing about how far that
number might be from the truth. Split conformal gives an interval: the absolute
residuals on the validation rows are measured, their (1 - alpha) quantile is kept,
and every later prediction carries that half-width. The interval covers the truth
for at least 1 - alpha of new rows, provided those rows are exchangeable with the
validation rows. Group dependence and temporal drift can invalidate that
assumption. The novelty score in applicability.py detects some unusual feature
rows, and the score does not establish exchangeability or coverage.

A classifier that reports probabilities needs none of this: the probability is the
per-row statement, and it is written out beside the prediction. A classifier without
predict_proba gets nothing, and the model card says why.

The quantile is measured in target units, after the y_scaler inverse, because that
is what a reader of the interval is looking at.

A model fitted to the logarithm of the target is the exception. Its residuals grow
with the prediction, and a constant half-width in target units puts the lower bound
of a small prediction below 0. For such a model the quantile is measured on the
base 10 logarithm, and the interval is the prediction divided and multiplied by
10 to that quantile. The coverage statement is the same.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# One interval in ten is allowed to miss. Anything tighter needs more validation
# rows than a run of this size usually has.
ALPHA = 0.1


@dataclass
class Conformal:
    """The half-width of the interval, one per target, and where it came from."""

    half_width: dict[str, float] = field(default_factory=dict)
    alpha: float = ALPHA
    n_validation: int = 0
    target_names: list[str] = field(default_factory=list)
    # "linear": half_width is in target units. "log10": half_width is in log10 units,
    # and the interval is the prediction divided and multiplied by 10 ** half_width.
    scale: str = "linear"


def interval_bounds(conformal, values, width):
    """Lower and upper bound of each prediction for one target."""
    if getattr(conformal, "scale", "linear") == "log10":
        factor = 10.0 ** float(width)
        return values / factor, values * factor
    return values - width, values + width


_ACTIVE: ContextVar = ContextVar("digiterra_conformal", default=None)
# The count of test rows of the last run that had too few rows for an interval, or None.
_SHORTFALL: ContextVar = ContextVar("digiterra_conformal_shortfall", default=None)


def min_validation_rows(alpha: float = ALPHA) -> int:
    """The fewest residuals that support a (1 - alpha) interval: 9 for alpha 0.1.

    With n residuals the widest interval the method can state is the largest
    residual, and its coverage is n / (n + 1). That value reaches 1 - alpha at
    n = 1 / alpha - 1.
    """
    return int(np.ceil(1.0 / alpha - 1.0 - 1e-9))


def get_conformal_shortfall() -> int | None:
    """Test-row count of the last fit that was below min_validation_rows, else None."""
    return _SHORTFALL.get()


def set_conformal(value: Conformal | None) -> None:
    _ACTIVE.set(value)


def get_conformal() -> Conformal | None:
    return _ACTIVE.get()


def fit_conformal(y_true, y_pred, alpha: float = ALPHA, scale: str = "linear") -> Conformal | None:
    """The (1 - alpha) quantile of the absolute residuals, per target.

    Both arguments are in target units. With scale "log10" the residuals are taken
    between the base 10 logarithms, for a model fitted to the logarithm of the target.
    Returns None rather than raising, since a run must not fail because an interval
    could not be measured.
    """
    _SHORTFALL.set(None)
    try:
        truth = y_true if isinstance(y_true, pd.DataFrame) else pd.DataFrame(y_true)
        pred = y_pred if isinstance(y_pred, pd.DataFrame) else pd.DataFrame(y_pred)
        if truth.empty or truth.shape != pred.shape:
            return None
        names = [str(c) for c in truth.columns]
        widths = {}
        for i, name in enumerate(names):
            truth_i = np.asarray(truth.iloc[:, i], dtype=float)
            pred_i = np.asarray(pred.iloc[:, i], dtype=float)
            if scale == "log10":
                with np.errstate(divide="ignore", invalid="ignore"):
                    truth_i, pred_i = np.log10(truth_i), np.log10(pred_i)
            residual = np.abs(truth_i - pred_i)
            residual = residual[np.isfinite(residual)]
            if residual.size == 0:
                continue
            if residual.size < min_validation_rows(alpha):
                # Too few rows for the stated coverage. No interval is reported.
                _SHORTFALL.set(int(residual.size))
                continue
            # The finite-sample correction: the rank that holds the guarantee for n
            # validation rows rather than the plain quantile of the sample.
            n = residual.size
            level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
            widths[name] = float(np.quantile(residual, level))
        if not widths:
            return None
        return Conformal(
            half_width=widths, alpha=float(alpha), n_validation=int(truth.shape[0]), target_names=names, scale=scale
        )
    except Exception as e:
        logger.warning("Conformal interval not measured: %s", e)
        return None


def record_conformal(y_true, y_pred, alpha: float = ALPHA, scale: str = "linear") -> None:
    set_conformal(fit_conformal(y_true, y_pred, alpha, scale))

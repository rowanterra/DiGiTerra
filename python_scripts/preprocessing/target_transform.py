"""A logarithm of the target, applied before the target scaler and undone after it.

Concentrations and other positive measurements are often spread over several
orders of magnitude. A model fitted to the raw values is then fitted to the few
largest rows. Fitting log10 of the target gives every order of magnitude the
same weight.

LogTarget has the interface of a scaler (fit, transform, inverse_transform), so
the pipelines use it wherever they use the target scaler. The model is fitted in
log units, and each prediction is converted back. Predictions, intervals, and
reported error metrics are in the units of the data. Explanation plots (partial
dependence, SHAP) state their output scale.

The request names the transform in the scaler kind: "log:standard" is log10
followed by the standard scaler, and "log:none" is log10 alone.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone

LOG_PREFIX = "log:"
TARGET_TRANSFORMS = ("none", "log")
# 10 to a power beyond this is not a finite float.
_MAX_EXPONENT = 300.0
logger = logging.getLogger(__name__)
# Count of values that the back-transform limited since the last reset.
_LIMITED: ContextVar = ContextVar("digiterra_log_limited", default=0)


def reset_limited_count() -> None:
    _LIMITED.set(0)


def limited_count() -> int:
    """Count of back-transformed values limited to 10 to the power of plus or minus 300."""
    return _LIMITED.get()


def target_scaler_kind(scaler_kind: str | None, target_transform: str | None) -> str:
    """The scaler kind the pipelines receive for the target."""
    kind = (scaler_kind or "none").lower()
    return f"{LOG_PREFIX}{kind}" if (target_transform or "none").lower() == "log" else kind


def shap_output_scale(y_scaler_kind: str | None) -> str:
    """Words for the axis of a SHAP plot: the scale of the model output for this target kind."""
    kind = (y_scaler_kind or "none").lower()
    if kind.startswith(LOG_PREFIX):
        inner = kind[len(LOG_PREFIX) :]
        return "log10 of the target" if inner == "none" else f"log10 of the target, {inner} scaled"
    return "units of the target" if kind == "none" else f"{kind} scaled target"


def parse_target_transform(raw) -> str:
    """The transform a request asks for. A blank value means none."""
    value = str(raw or "none").strip().lower()
    if value not in TARGET_TRANSFORMS:
        raise ValueError(f"targetTransform must be one of: {', '.join(TARGET_TRANSFORMS)}. The request sent {raw!r}.")
    return value


def check_positive_target(frame, names) -> None:
    """Stop before the split when a log transform is asked for a target at or below 0."""
    for name in names:
        values = np.asarray(frame[name], dtype=float)
        bad = int(np.sum(values[np.isfinite(values)] <= 0))
        if bad:
            raise ValueError(
                f"The log transform needs a target above 0 in every row. "
                f"The target '{name}' has {bad} {'row' if bad == 1 else 'rows'} at or below 0. "
                "Set Target transform to None, or remove these rows, then train again."
            )


class LogTarget(BaseEstimator, TransformerMixin):
    """log10 of the target, then an optional scaler fitted on the log values."""

    def __init__(self, scaler=None):
        self.scaler = scaler

    @staticmethod
    def _as_2d(y) -> np.ndarray:
        values = np.asarray(y, dtype=float)
        return values.reshape(-1, 1) if values.ndim == 1 else values

    def _log(self, y) -> np.ndarray:
        values = self._as_2d(y)
        if np.any(values[np.isfinite(values)] <= 0):
            raise ValueError("The log transform needs a target above 0 in every row.")
        return np.log10(values)

    def fit(self, y, _unused=None):
        logged = self._log(y)
        self.n_features_in_ = logged.shape[1]
        self.scaler_ = clone(self.scaler).fit(logged) if self.scaler is not None else None
        return self

    def transform(self, y):
        logged = self._log(y)
        return self.scaler_.transform(logged) if self.scaler_ is not None else logged

    def inverse_transform(self, y):
        values = self._as_2d(y)
        logged = self.scaler_.inverse_transform(values) if self.scaler_ is not None else values
        beyond = int((np.abs(logged) > _MAX_EXPONENT).sum())
        if beyond:
            # The limit prevents an overflow. The count is recorded, so a limited value is not silent.
            _LIMITED.set(_LIMITED.get() + beyond)
            logger.warning(
                "The back-transform limited %d value(s) to 10 to the power of plus or minus %d.", beyond, _MAX_EXPONENT
            )
        return np.power(10.0, np.clip(logged, -_MAX_EXPONENT, _MAX_EXPONENT))


__all__ = [
    "LOG_PREFIX",
    "TARGET_TRANSFORMS",
    "LogTarget",
    "check_positive_target",
    "limited_count",
    "parse_target_transform",
    "reset_limited_count",
    "shap_output_scale",
    "target_scaler_kind",
]

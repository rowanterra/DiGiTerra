"""Statistical fills fitted on the training split only.

Mean and median imputation, and mean or median replacement of zeros, are
statistics of the data. Computing them over the whole file before the
train/test split lets test rows inform the training values, which inflates
test metrics. preprocess_data therefore records which columns need a
statistical fill and defers the fill; each pipeline fits the plan on its
training rows after the split, applies the same values to the test rows, and
the fitted values are stored so inference reuses them.

The plan travels to the pipeline through a context variable rather than a
parameter because the 67 train_* wrappers pass a fixed argument list.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from python_scripts.preprocessing.utilities import number_column_that_takes

_ACTIVE: ContextVar = ContextVar("digiterra_fill_plan", default=None)


@dataclass
class FillPlan:
    """Which columns get which statistical fill, and the values once fitted."""

    nan_strategy: str | None = None  # 'mean', 'median' or 'mode'
    nan_columns: list[str] = field(default_factory=list)
    zero_strategy: str | None = None  # 'mean' or 'median' of the non-zero values
    zero_columns: list[str] = field(default_factory=list)
    nan_fills: dict[str, float] = field(default_factory=dict)
    zero_fills: dict[str, float] = field(default_factory=dict)
    fitted: bool = False

    @property
    def columns(self) -> set[str]:
        return set(self.nan_columns) | set(self.zero_columns)

    def is_empty(self) -> bool:
        return not self.nan_columns and not self.zero_columns

    def fit(self, train_rows: pd.DataFrame) -> FillPlan:
        """Compute every fill value from train_rows and nothing else."""
        self.nan_fills.clear()
        self.zero_fills.clear()
        for col in self.nan_columns:
            if col not in train_rows.columns:
                continue
            s = pd.to_numeric(train_rows[col], errors="coerce")
            if self.nan_strategy == "mean":
                v = s.mean()
            elif self.nan_strategy == "mode":
                modes = s.dropna().mode()
                v = modes.iloc[0] if len(modes) else float("nan")
            else:
                v = s.median()
            if pd.notna(v):
                self.nan_fills[col] = float(v)
        for col in self.zero_columns:
            if col not in train_rows.columns:
                continue
            s = pd.to_numeric(train_rows[col], errors="coerce")
            non_zero = s[(s != 0) & s.notna()]
            v = non_zero.mean() if self.zero_strategy == "mean" else non_zero.median()
            self.zero_fills[col] = float(v) if pd.notna(v) else 0.0
        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted values. A column absent from the frame is skipped."""
        if not self.fitted:
            raise RuntimeError("FillPlan.transform called before fit")
        out = frame.copy()
        for col, v in self.zero_fills.items():
            if col in out.columns:
                mask = out[col] == 0
                if mask.any():
                    out[col] = number_column_that_takes(out[col], v)
                    out.loc[mask, col] = v
        for col, v in self.nan_fills.items():
            if col in out.columns:
                out[col] = out[col].fillna(v)
        return out

    def fit_transform_by_index(self, frame: pd.DataFrame, train_index) -> pd.DataFrame:
        """Fit on the rows in train_index, then fill every row of frame."""
        self.fit(frame.loc[train_index])
        return self.transform(frame)

    def dropna_subset(self, use_cols: list[str]) -> list[str]:
        """Columns whose NaN still drops the row: everything the plan will not fill."""
        return [c for c in use_cols if c not in set(self.nan_columns)]


class FoldFill(TransformerMixin, BaseEstimator):
    """A pipeline step that fits a FillPlan on the rows of one fold.

    Cross-validation, the learning curve and the comparison of models clone this step
    for each fold, so a fold gets the fill of blanks and of zeros that the run has.
    """

    def __init__(self, nan_strategy=None, nan_columns=(), zero_strategy=None, zero_columns=()):
        self.nan_strategy = nan_strategy
        self.nan_columns = nan_columns
        self.zero_strategy = zero_strategy
        self.zero_columns = zero_columns

    def fit(self, X: pd.DataFrame, y=None) -> FoldFill:
        self.plan_ = FillPlan(
            nan_strategy=self.nan_strategy,
            nan_columns=list(self.nan_columns),
            zero_strategy=self.zero_strategy,
            zero_columns=list(self.zero_columns),
        ).fit(X)
        # A column with no value in the training rows of the fold tells the model nothing. Its
        # blanks get 0, so the fit of the fold does not stop.
        for col in self.nan_columns:
            self.plan_.nan_fills.setdefault(col, 0.0)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self.plan_.transform(X)


def fold_fill_steps(plan: FillPlan | None, columns) -> list:
    """The first step of a pipeline that is fitted in folds, or no step without a fill of a feature."""
    if plan is None:
        return []
    names = set(columns)
    blanks = tuple(c for c in plan.nan_columns if c in names)
    zeros = tuple(c for c in plan.zero_columns if c in names)
    if not blanks and not zeros:
        return []
    return [("fill", FoldFill(plan.nan_strategy, blanks, plan.zero_strategy, zeros))]


def unfilled_columns(plan: FillPlan | None, columns) -> list:
    """The columns whose blank removes the row, as in the run."""
    return list(columns) if plan is None else plan.dropna_subset(list(columns))


def with_target_zeros_replaced(plan: FillPlan | None, frame: pd.DataFrame, targets) -> pd.DataFrame:
    """Replace the zeros of the target columns with the values of the run, when its zero setting has the targets.

    A pipeline step does not see the target, so the values fitted on the training rows
    of the run are used. Before the run has fitted them, they come from the rows of frame.
    """
    if plan is None:
        return frame
    names = [c for c in targets if c in plan.zero_columns and c in frame.columns]
    if not names:
        return frame
    values = plan
    if not plan.fitted:
        values = FillPlan(zero_strategy=plan.zero_strategy, zero_columns=names).fit(frame)
    out = frame.copy()
    for name in names:
        if name in values.zero_fills:
            out[name] = out[name].mask(out[name] == 0, values.zero_fills[name])
    return out


def set_fill_plan(plan: FillPlan | None):
    """Make plan the active plan for the current thread of execution."""
    return _ACTIVE.set(plan)


def reset_fill_plan(token) -> None:
    try:
        _ACTIVE.reset(token)
    except (ValueError, RuntimeError):
        _ACTIVE.set(None)


def get_fill_plan() -> FillPlan | None:
    plan = _ACTIVE.get()
    return None if plan is None or plan.is_empty() else plan


def _to_records(plan: FillPlan | None) -> dict:
    """Serializable form for session storage and the response."""
    if plan is None:
        return {"nan_fills": {}, "zero_fills": {}}
    return {
        "nan_fills": {k: float(v) for k, v in plan.nan_fills.items()},
        "zero_fills": {k: float(v) for k, v in plan.zero_fills.items()},
        "nan_strategy": plan.nan_strategy,
        "zero_strategy": plan.zero_strategy,
        "fitted_on": "training split",
    }


def apply_fill_plan_to_split(ddf: pd.DataFrame, train_index) -> tuple[pd.DataFrame, FillPlan | None]:
    """Fit the active plan on the training rows of ddf and fill every row.

    Returns the filled frame and the plan, or the frame unchanged and None when
    no statistical fill was requested.
    """
    plan = get_fill_plan()
    if plan is None:
        return ddf, None
    filled = plan.fit_transform_by_index(ddf, train_index)
    return filled, plan


__all__ = [
    "FillPlan",
    "FoldFill",
    "apply_fill_plan_to_split",
    "fold_fill_steps",
    "get_fill_plan",
    "reset_fill_plan",
    "set_fill_plan",
    "unfilled_columns",
    "with_target_zeros_replaced",
]

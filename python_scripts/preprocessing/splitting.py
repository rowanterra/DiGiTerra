"""Train/test splits that respect time order or row groups.

A random split leaks when the rows are ordered in time or when several rows
come from the same site, well, or sample. A time-ordered holdout keeps the
latest rows for the test set. A grouped holdout keeps every row of a group in
one half. The random method is the sklearn train_test_split call the pipelines
made before this module existed, so the default behavior is unchanged.

The plan travels to the pipeline through a context variable, for the same
reason as the fill plan in split_fill.py: the train_* wrappers pass a fixed
argument list.
"""

from __future__ import annotations

import math
import warnings
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

_ACTIVE: ContextVar = ContextVar("digiterra_split_plan", default=None)

SPLIT_METHODS = ("random", "time", "group")
# Count of grouped draws that split_indices compares by the share of rows in the test set.
GROUP_DRAWS = 25
# Draws at each other count of test groups, and how far the count goes from the requested share.
GROUP_DRAWS_PER_COUNT = 5
GROUP_COUNT_WINDOW = 10


@dataclass
class SplitPlan:
    """Which split method the pipeline uses, and the column the method reads.

    note is filled by split_indices and is meant for the result dict, so the
    user sees which rows formed the test set.
    """

    method: str = "random"
    column: str | None = None
    note: str = ""
    # Group label of each training row, in training order. Filled by a grouped split
    # and read by the hyperparameter search, which builds grouped folds from it.
    train_groups: np.ndarray | None = field(default=None, repr=False, compare=False)
    # True for a call that only reads the split. split_indices then raises SplitProbe
    # with the two indices, and the pipeline does not continue.
    probe: bool = field(default=False, repr=False, compare=False)
    # For a forecast of more than one time step. A training row is left out when its
    # time is later than the start of the test rows minus gap (seconds for dates, else
    # the unit of the column). gap_text names the forecast distance in the note.
    gap: float = 0.0
    gap_text: str = ""
    # The order of day and month of the split column ("day_first", "month_first"), read
    # from every row of the table, so a run that drops rows keeps the order of the file.
    date_order: str | None = None
    # The note of that reading: empty unless no cell of the column settles the order.
    date_note: str = ""
    # The numbers such as -999 of the split column that the run read as blanks, in one sentence.
    blank_note: str = ""

    def __post_init__(self):
        self.method = (self.method or "random").strip().lower()
        if self.method not in SPLIT_METHODS:
            raise ValueError(f"Unknown split method {self.method!r}. Expected one of {', '.join(SPLIT_METHODS)}.")
        if self.method != "random" and not self.column:
            raise ValueError(f"The {self.method} split method requires a column.")

    def is_random(self) -> bool:
        return self.method == "random"


def set_split_plan(plan: SplitPlan | None):
    """Make plan the active plan for the current thread of execution."""
    return _ACTIVE.set(plan)


def reset_split_plan(token) -> None:
    try:
        _ACTIVE.reset(token)
    except (ValueError, RuntimeError):
        _ACTIVE.set(None)


def get_split_plan() -> SplitPlan | None:
    return _ACTIVE.get()


def can_stratify(values: pd.Series, test_size) -> bool:
    """Whether a random split can keep the mix of a column.

    Each group needs two rows, and the training rows and the test rows each need one row for every group.
    """
    counts = values.value_counts(dropna=True)
    if len(counts) < 2 or counts.min() < 2:
        return False
    n_test = _test_count(len(values), test_size)
    return len(counts) <= min(n_test, len(values) - n_test)


def _test_count(n: int, test_size) -> int:
    """Rows in the test set: ceil(test_size * n) for a fraction, the value itself for a count."""
    test_size = float(test_size)
    if test_size >= 1:
        count = int(test_size)
    else:
        count = math.ceil(test_size * n)
    if count < 1 or count >= n:
        raise ValueError(f"test_size {test_size} leaves no rows for one of the two halves (n={n}).")
    return count


def _order_keys(values: pd.Series, column: str, order: str | None = None) -> np.ndarray:
    """Sortable keys for a time split: datetimes when the column parses as dates, numbers otherwise."""
    plan = _ACTIVE.get()
    if order is None and plan is not None and plan.column == column:
        order = plan.date_order
    present = values.notna()
    if not present.any():
        raise ValueError(f"Split column '{column}' has no values.")
    with warnings.catch_warnings():
        # Mixed formats are parsed one element at a time; the format warning is not useful here.
        warnings.simplefilter("ignore", UserWarning)
        if pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values):
            # One order of day and month for the whole column (dates.read_dates).
            from python_scripts.preprocessing.dates import read_dates

            as_time = read_dates(values, column, order)[0].dt.tz_convert(None)
        else:
            as_time = pd.to_datetime(values, errors="coerce")
    if not (as_time.isna() & present).any():
        return as_time.to_numpy()
    as_num = pd.to_numeric(values, errors="coerce")
    if not (as_num.isna() & present).any():
        return as_num.to_numpy(dtype=float)
    from python_scripts.preprocessing.dates import FORMS

    sample = values[present & as_time.isna() & as_num.isna()].iloc[0]
    raise ValueError(
        f"The split column '{column}' has values such as '{sample}', which DiGiTerra does not read as a date "
        f"or as a number. Write the dates as {FORMS}."
    )


def keep_train_groups(mask) -> None:
    """Keep the group label of each training row that mask keeps.

    A pipeline calls this after a step removes training rows, such as outlier
    removal, so the hyperparameter search still has one label per training row.
    """
    plan = get_split_plan()
    if plan is None or plan.train_groups is None:
        return
    keep = np.asarray(mask, dtype=bool)
    if len(keep) == len(plan.train_groups):
        plan.train_groups = np.asarray(plan.train_groups)[keep]


class SplitProbe(BaseException):
    """The train and test index of a run whose plan has probe set.

    The class derives from BaseException, so an "except Exception" clause between
    the pipeline and the caller does not catch it.
    """

    def __init__(self, train_index, test_index):
        super().__init__("split probe")
        self.train_index = train_index
        self.test_index = test_index


def split_indices(
    ddf: pd.DataFrame,
    test_size,
    seed,
    strat=None,
    plan: SplitPlan | None = None,
    source: pd.DataFrame | None = None,
    feature_columns=None,
):
    """Return (train_index, test_index) over ddf.index for the plan's method.

    A plan with probe set raises SplitProbe with the two indices instead. The model
    comparison reads the training rows of a run this way before the run starts.
    """
    train_index, test_index = _split_indices(ddf, test_size, seed, strat, plan, source, feature_columns)
    if plan is not None and plan.probe:
        raise SplitProbe(train_index, test_index)
    return train_index, test_index


def _split_indices(ddf, test_size, seed, strat=None, plan=None, source=None, feature_columns=None):
    """Return (train_index, test_index) over ddf.index for the plan's method.

    ddf is the frame the pipeline models (rows already filtered). source is the
    frame the split column is read from when the column is not in ddf; the
    frame is aligned on ddf.index. feature_columns is used only to word the
    note when the split column is also a feature. The note is written to
    plan.note. strat is used by the random method alone.
    """
    if plan is None:
        plan = SplitPlan()
    n = len(ddf)
    index = ddf.index

    if plan.is_random():
        positions = np.arange(n)
        train_pos, test_pos = train_test_split(positions, test_size=test_size, stratify=strat, random_state=seed)
        plan.note = ""
        return index[train_pos], index[test_pos]

    column = plan.column
    if column in ddf.columns:
        values = ddf[column]
    elif source is not None and column in source.columns:
        values = source[column].reindex(index)
    else:
        raise ValueError(f"Split column '{column}' is not in the data.")
    if values.isna().any():
        codes = f" {plan.blank_note} The run read these cells as blanks." if plan.blank_note else ""
        raise ValueError(f"Split column '{column}' has missing values in {int(values.isna().sum())} rows.{codes}")

    n_test = _test_count(n, test_size)
    feature_note = ""
    if feature_columns is not None and column in list(feature_columns):
        feature_note = (
            f" The column '{column}' is also a feature column, and the model uses the split column as a feature."
        )
    strat_note = " Stratification does not apply to this method and was not used." if strat is not None else ""

    if plan.method == "time":
        keys = _order_keys(values, column, plan.date_order)
        order = np.argsort(keys, kind="mergesort")
        train_pos, test_pos = order[:-n_test], order[-n_test:]
        pct = round(100 * n_test / n)
        gap_note = ""
        if plan.gap and plan.gap > 0:
            # A forecast reads values from one or more steps before its
            # time. A training row closer than that to the first test row has a target
            # that was not yet measured when the first test forecast was made.
            from python_scripts.preprocessing.past_values import time_keys

            seconds, _kind = time_keys(values, column, plan.date_order)
            keep = seconds[train_pos] < seconds[test_pos].min() - float(plan.gap)
            left_out = int((~keep).sum())
            if left_out and keep.any():
                train_pos = train_pos[keep]
                gap_note = (
                    f" {left_out:,} training {'row' if left_out == 1 else 'rows'} just before the test rows "
                    f"{'was' if left_out == 1 else 'were'} left out, because the model "
                    f"forecasts {plan.gap_text or 'more than one step'} ahead and the first test forecast "
                    f"was made before {'this row was' if left_out == 1 else 'these rows were'} measured."
                )
        from python_scripts.preprocessing.dates import number_dates, read_dates

        date_note = number_dates(values, column)
        if pd.api.types.is_object_dtype(values) or pd.api.types.is_string_dtype(values):
            if pd.to_numeric(values, errors="coerce").isna().any():
                date_note = read_dates(values, column, plan.date_order)[1] or plan.date_note
        plan.note = (
            f"Time-ordered holdout on column '{column}': the latest {pct}% of rows "
            f"({n_test} of {n}) are the test set.{strat_note}{feature_note}{gap_note}{date_note}"
        )
        return index[train_pos], index[test_pos]

    # test_size is a share of rows, and GroupShuffleSplit reads it as a share of groups.
    # With groups of unequal size one draw can be far from the requested share of rows.
    # The split is the draw nearest the requested share of rows, from GROUP_DRAWS draws
    # at the requested share of groups and GROUP_DRAWS_PER_COUNT draws at each nearby
    # count of test groups. The first draw is kept on a tie, so groups of equal size
    # give the first draw at the requested share.
    groups = values.astype(str).to_numpy()
    n_distinct = len(np.unique(groups))
    splitters = [GroupShuffleSplit(n_splits=GROUP_DRAWS, test_size=float(test_size), random_state=seed)]
    nominal = int(np.ceil(float(test_size) * n_distinct))
    for count in range(max(1, nominal - GROUP_COUNT_WINDOW), min(n_distinct - 1, nominal + GROUP_COUNT_WINDOW) + 1):
        splitters.append(GroupShuffleSplit(n_splits=GROUP_DRAWS_PER_COUNT, test_size=count, random_state=seed))
    train_pos, test_pos, best_gap = None, None, None
    for splitter in splitters:
        for candidate_train, candidate_test in splitter.split(np.zeros(n), groups=groups):
            gap = abs(len(candidate_test) / n - float(test_size))
            if best_gap is None or gap < best_gap - 1e-12:
                train_pos, test_pos, best_gap = candidate_train, candidate_test, gap
    n_groups = len(np.unique(groups))
    n_test_groups = len(np.unique(groups[test_pos]))
    plan.note = (
        f"Grouped holdout on column '{column}': {n_test_groups} of {n_groups} groups "
        f"({len(test_pos)} of {n} rows) are the test set, and no group is in both sets.{strat_note}{feature_note}"
    )
    plan.train_groups = groups[train_pos]
    return index[train_pos], index[test_pos]


__all__ = [
    "SPLIT_METHODS",
    "SplitPlan",
    "SplitProbe",
    "get_split_plan",
    "keep_train_groups",
    "reset_split_plan",
    "set_split_plan",
    "split_indices",
]

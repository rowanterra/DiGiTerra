"""The test rows of a run: the measured value and the prediction of each row.

The pipelines score a model on the test rows and return the scores. This module keeps
the rows themselves for the length of one run, so that the run can state four more
results from them:

- a range for each test score, from resampling the test rows (``score_ranges``),
- the test rows with the largest errors (``largest_errors``),
- the test scores of each value of one column, such as a site (``scores_by_group``),
- a file with one line for each test row (``write_holdout_file``).

A pipeline calls ``record_holdout_rows`` beside its own scoring. The training function
reads the record once with ``get_holdout_rows`` and clears it. The record is held in a
context variable, as the interval record of ``uncertainty.py`` is, so two runs in two
threads do not read each other's rows.

The row labels are the labels of the uploaded table, which count from 0. A file with
one header line has its first data row in row 2 of a spreadsheet program, so the file
row of a label is the label plus 2.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# The number of resamples of the test rows, and the share of resampled scores that the
# range holds. 2,000 resamples give stable 2.5 and 97.5 percent points.
N_RESAMPLES = 2000
RANGE_LEVEL = 0.95
# The fewest test rows, or groups of a grouped split, for which a range is stated.
MIN_ROWS_FOR_RANGE = 10
MIN_GROUPS_FOR_RANGE = 5
# A resample in which a score has no value (one measured value only) is left out. A
# range is stated when at least this share of the resamples gave a value.
MIN_VALID_SHARE = 0.9
# The fewest test rows of one group for which the scores of the group are stated.
MIN_ROWS_PER_GROUP = 3
# The most groups in the table of scores by group.
MAX_GROUPS = 50
# The header line of a file is row 1, and the labels count from 0.
FILE_ROW_OFFSET = 2
# Session key of the file row of each table row. Absent when row n of the table is file row n + 2.
FILE_ROWS_KEY = "file_rows"


@dataclass
class HoldoutRows:
    """Measured and predicted values of the test rows, with the labels of the uploaded table."""

    kind: str  # "regression" or "classification"
    measured: pd.DataFrame
    predicted: pd.DataFrame

    @property
    def n(self) -> int:
        return int(len(self.measured))

    @property
    def targets(self) -> list[str]:
        return [str(c) for c in self.measured.columns]


_ACTIVE: ContextVar = ContextVar("digiterra_holdout_rows", default=None)


def set_holdout_rows(value: HoldoutRows | None) -> None:
    _ACTIVE.set(value)


def get_holdout_rows() -> HoldoutRows | None:
    return _ACTIVE.get()


def record_holdout_rows(kind: str, y_true, y_pred, index=None, target_names=None) -> None:
    """Keep the test rows of the run. A failure leaves no record and does not stop the run."""
    try:
        set_holdout_rows(build_holdout_rows(kind, y_true, y_pred, index=index, target_names=target_names))
    except Exception as e:  # the scores of the run do not depend on this record
        logger.warning("Test rows not recorded: %s", e)
        set_holdout_rows(None)


def build_holdout_rows(kind: str, y_true, y_pred, index=None, target_names=None) -> HoldoutRows:
    if kind not in ("regression", "classification"):
        raise ValueError(f"kind must be regression or classification, not {kind!r}")
    if index is None:
        index = y_true.index if isinstance(y_true, (pd.DataFrame, pd.Series)) else None
    truth = _as_frame(y_true, index, target_names)
    pred = _as_frame(y_pred, truth.index, list(truth.columns))
    if truth.shape != pred.shape:
        raise ValueError(f"measured values have shape {truth.shape} and predictions {pred.shape}")
    if kind == "regression":
        truth = truth.apply(pd.to_numeric, errors="coerce").astype(float)
        pred = pred.apply(pd.to_numeric, errors="coerce").astype(float)
    return HoldoutRows(kind=kind, measured=truth, predicted=pred)


def _as_frame(values, index, names) -> pd.DataFrame:
    if isinstance(values, pd.DataFrame):
        frame = values.copy()
    elif isinstance(values, pd.Series):
        frame = values.to_frame()
    else:
        arr = np.asarray(values)
        frame = pd.DataFrame(arr.reshape(-1, 1) if arr.ndim == 1 else arr)
    if index is not None:
        if len(index) != len(frame):
            raise ValueError(f"{len(index)} row labels for {len(frame)} rows")
        frame.index = pd.Index(index)
    if names is not None and len(names) == frame.shape[1]:
        frame.columns = list(names)
    return frame


def file_row(label, file_rows=None):
    """The row of the file for a label of the uploaded table, or the label when it is not a whole number.

    ``file_rows`` is the list of ``table_file_rows``. With it, the row is the row of the
    uploaded file also after a join, and for a text file with blank lines.
    """
    if isinstance(label, (int, np.integer)) and not isinstance(label, bool):
        if file_rows is not None and 0 <= int(label) < len(file_rows):
            return int(file_rows[int(label)])
        return int(label) + FILE_ROW_OFFSET
    return str(label)


def table_file_rows(store, rows: int | None = None):
    """The file row of each row of the table of a session, or None when row n is file row n + 2.

    The list is used only when its length is the number of rows of the table.
    """
    listed = store.get(FILE_ROWS_KEY) if store is not None else None
    if listed is None:
        return None
    if rows is None:
        table = store.get("data")
        rows = len(table) if table is not None else -1
    return listed if len(listed) == rows else None


def joined_file_rows(first_file_rows, first_positions) -> list[int] | None:
    """The file row in the first file for each row of a joined table, or None when row n is file row n + 2."""
    positions = np.asarray(first_positions, dtype="int64")
    if first_file_rows is None:
        rows = positions + FILE_ROW_OFFSET
    else:
        rows = np.asarray(first_file_rows, dtype="int64")[positions]
    if np.array_equal(rows, np.arange(len(rows)) + FILE_ROW_OFFSET):
        return None
    return [int(r) for r in rows]


# Scores. The formulas give the values of scikit-learn's r2_score, mean_squared_error,
# mean_absolute_error, accuracy_score and f1_score (zero_division=0). The tests compare them.


def _regression_scores(truth: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    """R², RMSE and MAE of one sample: the mean over the targets, as the results table states."""
    error = pred - truth
    ss_res = np.sum(error**2, axis=0)
    ss_tot = np.sum((truth - truth.mean(axis=0)) ** 2, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, np.nan)
    rmse = np.sqrt(np.mean(error**2, axis=0))
    mae = np.mean(np.abs(error), axis=0)
    # One target without spread in the sample gives no R² for the sample.
    return float(np.mean(r2)), float(np.mean(rmse)), float(np.mean(mae))


def _classification_scores(truth: np.ndarray, pred: np.ndarray, n_classes: int) -> tuple[float, float, float]:
    """Accuracy, weighted F1 and macro F1 of one sample of class codes."""
    table = np.bincount(truth * n_classes + pred, minlength=n_classes * n_classes).reshape(n_classes, n_classes)
    hits = np.diag(table).astype(float)
    support = table.sum(axis=1).astype(float)
    predicted = table.sum(axis=0).astype(float)
    present = (support + predicted) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(present, 2.0 * hits / (support + predicted), 0.0)
    accuracy = hits.sum() / table.sum()
    weighted = float(np.sum(f1 * support) / support.sum())
    macro = float(f1[present].mean())
    return float(accuracy), weighted, macro


_LABELS = {
    "regression": (("r2", "R²"), ("rmse", "RMSE"), ("mae", "MAE")),
    "classification": (("accuracy", "Accuracy"), ("f1_weighted", "F1 (weighted)"), ("f1_macro", "F1 (macro)")),
}


def _arrays(rows: HoldoutRows):
    """The two arrays that the score functions take, a keep mask, and the class count."""
    if rows.kind == "regression":
        truth = rows.measured.to_numpy(dtype=float)
        pred = rows.predicted.to_numpy(dtype=float)
        keep = np.isfinite(truth).all(axis=1) & np.isfinite(pred).all(axis=1)
        return truth, pred, keep, 0
    truth_text = rows.measured.iloc[:, 0].astype(str).to_numpy()
    pred_text = rows.predicted.iloc[:, 0].astype(str).to_numpy()
    classes = np.unique(np.concatenate([truth_text, pred_text]))
    truth = np.searchsorted(classes, truth_text)
    pred = np.searchsorted(classes, pred_text)
    return truth, pred, np.ones(len(truth), dtype=bool), len(classes)


def _score(kind: str, truth, pred, n_classes: int):
    return _regression_scores(truth, pred) if kind == "regression" else _classification_scores(truth, pred, n_classes)


def holdout_scores(rows: HoldoutRows) -> dict[str, float]:
    """The scores of the test rows by key: r2, rmse, mae, or accuracy, f1_weighted, f1_macro."""
    truth, pred, keep, n_classes = _arrays(rows)
    values = _score(rows.kind, truth[keep], pred[keep], n_classes)
    return {key: float(v) for (key, _label), v in zip(_LABELS[rows.kind], values, strict=True)}


def score_ranges(
    rows: HoldoutRows | None,
    seed: int | None,
    groups: pd.Series | None = None,
    group_column: str | None = None,
    n_resamples: int = N_RESAMPLES,
    level: float = RANGE_LEVEL,
) -> dict | None:
    """A range for each test score, from resampling the test rows with replacement.

    Each resample draws as many test rows as the test set has, and the scores are
    computed for it. The range of a score contains the middle ``level`` share of the
    resampled values (the percentile method). The range states how much the score
    depends on which rows are in the test set. The model is not fitted again, so the
    range does not state how much the score depends on the training rows.

    With ``groups`` (the column of a grouped split) whole groups are drawn, because the
    rows of one group are alike and a draw of single rows gives a range that is too narrow.

    The result has ``scores`` with ``value``, ``low`` and ``high`` for each score, or
    ``reason`` when no range is stated.
    """
    if rows is None or rows.n == 0:
        return None
    truth, pred, keep, n_classes = _arrays(rows)
    truth, pred = truth[keep], pred[keep]
    n = int(len(truth))
    out = {
        "level": float(level),
        "resamples": int(n_resamples),
        "rows": n,
        "unit": "rows",
        "groups": None,
        "group_column": None,
        "scores": [],
        "reason": None,
    }
    if n < MIN_ROWS_FOR_RANGE:
        out["reason"] = (
            f"The test set has {n} {'row' if n == 1 else 'rows'}, and a range is stated for "
            f"{MIN_ROWS_FOR_RANGE} rows or more."
        )
        return out
    members = None
    if groups is not None:
        codes = pd.factorize(groups.reindex(rows.measured.index)[keep].astype(str))[0]
        members = [np.flatnonzero(codes == g) for g in range(int(codes.max()) + 1)] if len(codes) else []
        out["unit"] = "groups"
        out["groups"] = len(members)
        out["group_column"] = str(group_column) if group_column is not None else None
        if len(members) < MIN_GROUPS_FOR_RANGE:
            out["reason"] = (
                f"The test set has {len(members)} {'group' if len(members) == 1 else 'groups'}. "
                f"With a grouped split whole groups are resampled, "
                f"and a range is stated for {MIN_GROUPS_FOR_RANGE} groups or more."
            )
            return out
    rng = np.random.default_rng(seed)
    point = _score(rows.kind, truth, pred, n_classes)
    draws = np.full((n_resamples, len(point)), np.nan)
    for b in range(n_resamples):
        if members is None:
            pick = rng.integers(0, n, size=n)
        else:
            pick = np.concatenate([members[g] for g in rng.integers(0, len(members), size=len(members))])
        draws[b] = _score(rows.kind, truth[pick], pred[pick], n_classes)
    tail = (1.0 - level) / 2.0
    for column, (key, label) in enumerate(_LABELS[rows.kind]):
        values = draws[:, column]
        values = values[np.isfinite(values)]
        entry = {"key": key, "label": label, "value": float(point[column]), "low": None, "high": None}
        if not np.isfinite(point[column]):
            entry["value"] = None
        if len(values) >= MIN_VALID_SHARE * n_resamples:
            entry["low"] = float(np.quantile(values, tail))
            entry["high"] = float(np.quantile(values, 1.0 - tail))
        out["scores"].append(entry)
    return out


def largest_errors(rows: HoldoutRows | None, limit: int = 10, file_rows=None) -> dict | None:
    """The test rows that the model predicted worst.

    Regression: for each target, the ``limit`` rows with the largest absolute error
    (5 for each target when there are several). The error is the prediction minus
    the measured value. Classification: the rows with a wrong class, up to 20.
    """
    if rows is None or rows.n == 0:
        return None
    if rows.kind == "classification":
        truth = rows.measured.iloc[:, 0].astype(str)
        pred = rows.predicted.iloc[:, 0].astype(str)
        wrong = truth.to_numpy() != pred.to_numpy()
        items = [
            {"file_row": file_row(label, file_rows), "measured": t, "predicted": p}
            for label, t, p in zip(truth.index[wrong], truth[wrong], pred[wrong], strict=True)
        ]
        return {"kind": "classification", "rows": rows.n, "wrong": int(wrong.sum()), "items": items[:20]}
    per_target = limit if len(rows.targets) == 1 else min(limit, 5)
    items = []
    for position, target in enumerate(rows.targets[:10]):
        truth = rows.measured.iloc[:, position]
        error = rows.predicted.iloc[:, position] - truth
        order = error.abs().sort_values(ascending=False, kind="stable").index[:per_target]
        for label in order:
            if not np.isfinite(error.loc[label]):
                continue
            items.append(
                {
                    "file_row": file_row(label, file_rows),
                    "target": target,
                    "measured": float(truth.loc[label]),
                    "predicted": float(rows.predicted.iloc[:, position].loc[label]),
                    "error": float(error.loc[label]),
                }
            )
    return {"kind": "regression", "rows": rows.n, "items": items}


def holdout_table(rows: HoldoutRows, extra: pd.DataFrame | None = None, file_rows=None) -> pd.DataFrame:
    """One line for each test row: file row, columns of ``extra``, measured, predicted, and error or match."""
    table = pd.DataFrame(
        {"File row": [file_row(label, file_rows) for label in rows.measured.index]}, index=rows.measured.index
    )
    if extra is not None:
        for name in extra.columns:
            table[str(name)] = extra[name].reindex(rows.measured.index)
    for position, target in enumerate(rows.targets):
        truth = rows.measured.iloc[:, position]
        pred = rows.predicted.iloc[:, position]
        table[f"Measured {target}"] = truth
        table[f"Predicted {target}"] = pred
        if rows.kind == "regression":
            table[f"Error {target}"] = pred - truth
        else:
            table[f"Correct {target}"] = np.where(
                truth.astype(str).to_numpy() == pred.astype(str).to_numpy(), "yes", "no"
            )
    return table.sort_values("File row", kind="stable") if _sortable(table["File row"]) else table


def _sortable(column: pd.Series) -> bool:
    return all(isinstance(v, (int, np.integer)) for v in column)


def scores_by_group(rows: HoldoutRows | None, groups: pd.Series | None, column: str | None = None) -> dict | None:
    """The test scores of each value of one column.

    A group with fewer than ``MIN_ROWS_PER_GROUP`` test rows is counted and not scored.
    R² needs two different measured values in the group. The groups are in the order
    of the count of test rows, largest first, and at most ``MAX_GROUPS`` are listed.
    """
    if rows is None or rows.n == 0 or groups is None:
        return None
    truth, pred, keep, n_classes = _arrays(rows)
    names = groups.reindex(rows.measured.index)
    blank = names.isna().to_numpy()
    names = names.astype(str).to_numpy()
    counts = pd.Series(names[keep & ~blank]).value_counts(sort=True)
    # A group often has rows of one or two classes. An F1 score then depends on which
    # classes the group has, so a classification run states the accuracy of each group alone.
    labels = {key: label for key, label in _LABELS[rows.kind] if rows.kind == "regression" or key == "accuracy"}
    listed = []
    for name, count in counts.items():
        entry = {"group": str(name), "rows": int(count), "scores": None}
        if count >= MIN_ROWS_PER_GROUP:
            pick = keep & ~blank & (names == name)
            values = _score(rows.kind, truth[pick], pred[pick], n_classes)
            entry["scores"] = {
                key: (None if np.isnan(v) else float(v))
                for (key, _label), v in zip(_LABELS[rows.kind], values, strict=True)
                if key in labels
            }
        listed.append(entry)
    reason = None
    if not any(entry["scores"] for entry in listed):
        reason = (
            f"No value of '{column}' has {MIN_ROWS_PER_GROUP} test rows or more, and no scores by group are stated. "
            "A column with a few different values, such as a site or a season, gives groups."
        )
    return {
        "column": str(column) if column is not None else None,
        "reason": reason,
        "kind": rows.kind,
        "labels": labels,
        "min_rows": MIN_ROWS_PER_GROUP,
        "groups": listed[:MAX_GROUPS],
        "groups_total": int(len(listed)),
        "rows_without_group": int((keep & blank).sum()),
    }


TEST_ROWS_FILE = "test_row_predictions.csv"
TIME_SPLIT_NOTE = "The rows of a time-ordered test set can depend on each other, and the range is then too narrow."


def _format(value, digits: int) -> str:
    return "not available" if value is None else f"{float(value):.{int(digits)}f}".replace("-", "−")


def score_range_text(ranges: dict | None, digits: int = 3) -> str:
    """One sentence that states the range of each score, or the reason that none is stated."""
    if not ranges:
        return ""
    if ranges.get("reason"):
        return str(ranges["reason"])
    parts = [
        f"{s['label']} {_format(s['low'], digits)} to {_format(s['high'], digits)}"
        for s in ranges.get("scores", [])
        if s.get("low") is not None and s.get("high") is not None
    ]
    if not parts:
        return ""
    if ranges.get("unit") == "groups":
        drawn = f"the {ranges['groups']} groups of '{ranges['group_column']}' in the test set"
    else:
        drawn = f"the {ranges['rows']} test rows"
    text = (
        f"Range of each test score: {'; '.join(parts)}. A range contains {ranges['level'] * 100:.0f}% of "
        f"the scores of {ranges['resamples']:,} resamples of {drawn}, and the model was not fitted again."
    )
    if ranges.get("note"):
        text += " " + str(ranges["note"])
    return text


def summarize_holdout(
    rows: HoldoutRows | None,
    seed: int | None,
    table: pd.DataFrame | None = None,
    split_method: str = "random",
    split_column: str | None = None,
    by_column: str | None = None,
    file_rows=None,
) -> dict:
    """The results that a run states from its test rows, as JSON values.

    ``table`` is the cleaned table of the run, for the column of a grouped split and
    the column of the scores by group. ``by_column`` names that column. Without it the
    column of a grouped split is used. Keys: ``score_ranges``, ``largest_errors``,
    ``scores_by_group``. A part that fails is None, and the run goes on.
    """
    out = {"score_ranges": None, "largest_errors": None, "scores_by_group": None}
    if rows is None:
        return out

    def column(name):
        if table is None or name is None or name not in table.columns:
            return None
        values = table[name]
        return values.iloc[:, 0] if isinstance(values, pd.DataFrame) else values

    try:
        groups = column(split_column) if split_method == "group" else None
        ranges = score_ranges(rows, seed, groups=groups, group_column=split_column)
        if ranges is not None:
            ranges["note"] = TIME_SPLIT_NOTE if split_method == "time" and not ranges.get("reason") else None
        out["score_ranges"] = ranges
    except Exception as e:
        logger.warning("Score ranges not computed: %s", e)
    try:
        out["largest_errors"] = largest_errors(rows, file_rows=file_rows)
    except Exception as e:
        logger.warning("Largest errors not listed: %s", e)
    try:
        name = by_column or (split_column if split_method == "group" else None)
        out["scores_by_group"] = scores_by_group(rows, column(name), name)
    except Exception as e:
        logger.warning("Scores by group not computed: %s", e)
    return out


def write_holdout_file(rows: HoldoutRows, path, table: pd.DataFrame | None = None, columns=(), file_rows=None) -> None:
    """Write one line for each test row to ``path`` as CSV, with ``columns`` of ``table`` beside the file row."""
    from python_scripts.helpers import text_cells_as_text

    extra = None
    if table is not None:
        names = [c for c in dict.fromkeys(columns) if c is not None and c in table.columns]
        if names:
            extra = table.loc[:, ~table.columns.duplicated()][names]
    text_cells_as_text(holdout_table(rows, extra, file_rows)).to_csv(path, index=False)


def holdout_sheets(summary: dict, digits: int = 3) -> dict[str, pd.DataFrame]:
    """The sheets that the workbook of a run gets from ``summarize_holdout``, by sheet name."""
    sheets = {}
    ranges = summary.get("score_ranges")
    if ranges:
        if ranges.get("reason"):
            sheets["Score Ranges"] = pd.DataFrame({"Score": ["not stated"], "Note": [ranges["reason"]]})
        else:
            frame = pd.DataFrame(
                [
                    {"Score": s["label"], "Test value": s["value"], "Range low": s["low"], "Range high": s["high"]}
                    for s in ranges["scores"]
                ]
            )
            frame[["Test value", "Range low", "Range high"]] = frame[["Test value", "Range low", "Range high"]].round(
                digits
            )
            frame["Note"] = [score_range_text(ranges, digits).split(". ", 1)[-1]] + [None] * (len(frame) - 1)
            sheets["Score Ranges"] = frame
    errors = summary.get("largest_errors")
    if errors and errors.get("items"):
        if errors["kind"] == "regression":
            sheets["Largest Errors"] = (
                pd.DataFrame(errors["items"])
                .round(digits)
                .rename(
                    columns={
                        "file_row": "File row",
                        "target": "Target",
                        "measured": "Measured",
                        "predicted": "Predicted",
                        "error": "Error (predicted - measured)",
                    }
                )
            )
        else:
            sheets["Wrong Rows"] = pd.DataFrame(errors["items"]).rename(
                columns={"file_row": "File row", "measured": "Measured class", "predicted": "Predicted class"}
            )
    by_group = summary.get("scores_by_group")
    if by_group and by_group.get("groups"):
        keys = list(by_group["labels"])
        lines = []
        for g in by_group["groups"]:
            line = {str(by_group.get("column") or "Group"): g["group"], "Test rows": g["rows"]}
            for key in keys:
                value = (g["scores"] or {}).get(key)
                line[by_group["labels"][key]] = _sheet_score(value, digits)
            lines.append(line)
        sheets["Scores by Group"] = pd.DataFrame(lines)
    return sheets


def add_sheets(file_path, sheets: dict[str, pd.DataFrame]) -> None:
    """Add ``sheets`` to the workbook at ``file_path``. A failure is logged and the workbook stays as written."""
    if not sheets:
        return
    try:
        from openpyxl import load_workbook

        from python_scripts.helpers import excel_table

        workbook = load_workbook(file_path)
        for name, frame in sheets.items():
            if name in workbook.sheetnames:
                del workbook[name]
            sheet = workbook.create_sheet(name)
            safe = excel_table(frame)
            sheet.append([str(c) for c in safe.columns])
            for values in safe.itertuples(index=False):
                sheet.append([None if (isinstance(v, float) and not np.isfinite(v)) else _plain(v) for v in values])
        workbook.save(file_path)
    except Exception as e:
        logger.warning("Sheets not added to %s: %s", file_path, e)


def _sheet_score(value: float | None, digits: int) -> float | str | None:
    """A score for a sheet. A workbook has no infinite number, so the score of a fit that diverged is text."""
    if value is None or np.isfinite(value):
        return None if value is None else round(value, digits)
    return "inf" if value > 0 else "-inf"


def _plain(value):
    """A value that openpyxl writes: numpy numbers as Python numbers."""
    if isinstance(value, np.generic):
        return value.item()
    return value

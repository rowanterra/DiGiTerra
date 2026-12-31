"""How each column of the uploaded table is read, and a short reason for an unusual column.

The Upload page shows the table as a sheet, with the type of each column in the header.
describe_columns gives the type and the reason, and sheet_rows gives the cells of one part
of the table. Neither one changes the table.

Types:
    number      the cells are numbers, or numbers with values such as "<0.5"
    category    text with values that repeat
    true_false  True and False
    date        text in a date format that python_scripts.preprocessing.dates reads
    text        text with a different value in almost every row, such as sample names
    blank       no cell has a value

The models leave out a feature of the type date or text until a person selects another type,
because each value would become a column of its own (SKIPPED_KINDS).

A reason points out what a person can check. A column of whole numbers from 1 to 42 can be
measurements or the codes of 42 sites, and the values alone do not tell which.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from python_scripts.preprocessing.dates import compact_dates, read_dates
from python_scripts.preprocessing.detection_limits import PENDING_KEY
from python_scripts.preprocessing.missing_codes import number_codes, numbers_read_as_text, text_in_first_row
from python_scripts.preprocessing.read_as_number import STORE_KEY as NUMBER_KEY

BLANK_SHARE_TO_CHECK = 0.3
# Text is a label for each row when more than this share of the filled cells differ.
DIFFERENT_SHARE = 0.8
FEWEST_DIFFERENT = 20
DATE_SHARE = 0.9
SKIPPED_KINDS = ("date", "text")
# Cells that are read to find out whether a text column has dates.
DATE_CELLS_READ = 200
CELL_LENGTH = 200
# Cells that set the width of a column on the page.
WIDTH_CELLS_READ = 60


def _number_text(value) -> str:
    number = float(value)
    return str(int(number)) if number.is_integer() and abs(number) < 1e15 else repr(number)


def cell_text(value) -> str:
    """One cell as the sheet shows it: a blank as an empty text, and 116.0 as 116."""
    if value is None or value is pd.NaT:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return "" if np.isnan(value) else _number_text(value)
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    text = str(value)
    return text if len(text) <= CELL_LENGTH else text[: CELL_LENGTH - 1] + "…"


def _count(n: int, one: str, many: str) -> str:
    return f"{n:,} {one if n == 1 else many}"


def _number_reason(column: pd.Series) -> str | None:
    values = column.dropna()
    if compact_dates(column) is not None:
        return f"has dates written as numbers, such as {_number_text(values.iloc[0])}"
    if not np.isfinite(values.astype(float)).all() or not (values % 1 == 0).all():
        return None
    low, high, different = float(values.min()), float(values.max()), int(values.nunique())
    if different >= 3 and low in (0.0, 1.0) and high - low + 1 == different:
        span = f"{_number_text(low)} to {_number_text(high)}"
        if different == len(values) and different > 10:
            return f"counts the rows from {span}"
        return f"has whole numbers {span}, which may be codes"
    return None


def _is_date(filled: pd.Series, name: str) -> bool:
    try:
        read = read_dates(filled.iloc[:DATE_CELLS_READ], name)[0]
    except (TypeError, ValueError, AttributeError):
        return False
    return bool(read.notna().mean() > DATE_SHARE)


def _text_kind(column: pd.Series, name: str, zeros: bool, mixed: dict | None) -> tuple[str, str | None]:
    filled = column.dropna()
    if zeros:
        text = filled.astype(str)
        return "category", f"has numbers with a zero in front, such as {text[text.str.match('^0[0-9]+$')].iloc[0]}"
    if _is_date(filled, name):
        return "date", f"has dates, such as {str(filled.iloc[0]).strip()}"
    if mixed:
        return "category", f"has numbers with other text, such as {mixed['examples'][0]}"
    different = int(filled.astype(str).nunique())
    if different > DIFFERENT_SHARE * len(filled) and different > FEWEST_DIFFERENT:
        return "text", "has a different value in almost every row"
    return "category", None


def table_of_the_file(store: dict) -> pd.DataFrame:
    """The table with the cells of the file, such as "<0.5", also after a rule replaced them."""
    df = store["data"]
    source = (store.get(PENDING_KEY) or {}).get("source") or {}
    names = [n for n, cells in source.items() if n in df.columns and len(cells) == len(df)]
    if not names:
        return df
    df = df.copy(deep=False)
    for name in names:
        df[name] = pd.Series(source[name], index=df.index, dtype=object)
    return df


def _marked(column: pd.Series, mark) -> np.ndarray:
    """The cells that the reason of the column is about."""
    if mark == "limit":
        return (column.notna() & pd.to_numeric(column, errors="coerce").isna()).to_numpy(dtype=bool)
    if mark == "first":
        return (column.index == 0).astype(bool)
    if mark == "blank":
        return column.isna().to_numpy(dtype=bool)
    if isinstance(mark, list):
        return column.isin(mark).to_numpy(dtype=bool)
    return np.zeros(len(column), dtype=bool)


def describe_columns(store: dict) -> list[dict]:
    """One dict per column: index, name, kind, reason (or None), mark, and the first marked row."""
    from core.helpers import zeros_in_front_columns

    df = table_of_the_file(store)
    limits = (store.get(PENDING_KEY) or {}).get("columns") or {}
    codes = store.get("missing_codes") or {}
    read = store.get(NUMBER_KEY) or {}
    zeros = set(zeros_in_front_columns(df))
    absent = number_codes(df)
    units = text_in_first_row(df)
    mixed = numbers_read_as_text(df, [c for c in df.columns if str(c) not in limits])
    out = []
    for index, label in enumerate(df.columns):
        name, column = str(label), df.iloc[:, index]
        filled = int(column.notna().sum())
        blanks = len(column) - filled
        reasons: list[str] = []
        mark = None
        if not filled:
            kind = "blank"
            reasons.append("has no values")
        elif pd.api.types.is_bool_dtype(column):
            kind = "true_false"
        elif pd.api.types.is_datetime64_any_dtype(column):
            kind = "date"
            reasons.append(f"has dates, such as {column.dropna().iloc[0]:%Y-%m-%d}")
        elif pd.api.types.is_numeric_dtype(column):
            kind = "number"
            if name in absent:
                mark = absent[name]["codes"]
                rows = _count(absent[name]["count"], "row", "rows")
                reasons.append(f"has {' and '.join(map(_number_text, mark))} in {rows}, which may mean no value")
            elif reason := _number_reason(column):
                reasons.append(reason)
        elif name in units:
            kind, mark = "category", "first"
            reasons.append(f"has the text {units[name]} in the first row and numbers in the other rows")
        elif name in limits:
            kind, mark = "number", "limit"
            cells = _marked(column, mark)
            example = cell_text(column[cells].iloc[0]).strip()
            count = _count(int(cells.sum()), "value", "values")
            side = "above" if not limits[name].get("below_limit") and limits[name].get("above_limit") else "below"
            reasons.append(f"has {count} {side} a detection limit, such as {example}")
        else:
            kind, reason = _text_kind(column, name, name in zeros, mixed.get(name))
            if reason:
                reasons.append(reason)
        if name in codes:
            info = codes[name]
            cells_read = _count(int(info["count"]), "cell", "cells")
            reasons.append(f"has {cells_read} such as {info['codes'][0]}, read as blank")
            mark = "blank" if mark is None else mark
        if filled > 1 and column.nunique(dropna=True) == 1:
            reasons.append("has the same value in every filled row")
        if filled and blanks / len(column) >= BLANK_SHARE_TO_CHECK:
            reasons.append(f"is {round(100 * blanks / len(column))}% blank")
            mark = "blank" if mark is None else mark
        marked = np.flatnonzero(_marked(column, mark)) if mark is not None else []
        out.append(
            {
                "index": index,
                "name": name,
                "kind": kind,
                "reason": ", and ".join(reasons) or None,
                "limits": name in limits,
                "codes": name in absent,
                "longest": max((len(cell_text(v)) for v in column.iloc[:WIDTH_CELLS_READ]), default=0),
                "read_as_number": name in read,
                "blanks_made": int((read.get(name) or {}).get("blanks") or 0),
                "mark": mark,
                "first_row": int(marked[0]) if len(marked) else None,
            }
        )
    return out


def sheet_rows(store: dict, columns: list[dict], row: int, rows: int, column: int, count: int) -> dict:
    """The cells of one part of the table as text, and the marked cells as [row, column] pairs."""
    df = table_of_the_file(store).iloc[row : row + rows, column : column + count]
    texts = [[cell_text(v) for v in df.iloc[:, i].tolist()] for i in range(df.shape[1])]
    marks = []
    for i in range(df.shape[1]):
        mark = columns[column + i]["mark"]
        if mark is not None:
            marks += [[int(r), i] for r in np.flatnonzero(_marked(df.iloc[:, i], mark))]
    return {"row": row, "column": column, "cells": [list(r) for r in zip(*texts, strict=True)], "marks": marks}

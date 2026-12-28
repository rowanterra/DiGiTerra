"""Read a column of date text in one order of day and month for the whole column.

A date such as 03/04/2024 is 4 March in one country and 3 April in another. Read one
cell at a time, 13/01/2024 can only be 13 January while 12/01/2024 becomes 1 December,
so the order of the rows in time is wrong. Here the cells of a column settle the order
together: a first number above 12 is a day, and a second number above 12 is a day.
When no cell settles the order, the order is month first for / and -, and day first
for a dot, and the note that read_dates returns says so.

Only the forms below are read. A cell of another form is not a date here (NaT), so the
caller stops with a message. No cell is given to a reader that guesses.

- Year first: 2024-01-31, 2024/01/31, 2024.01.31.
- Three numbers with the year last: 31/01/2024, 31.01.24, 1-31-2024, 31 01 2024.
- A year and a month: 2024-01, read as the first day of the month.
- A month name: 31 Jan 2024, 31-Jan-2024, January 31, 2024.
- Each with a time of day after it (14:00, 14:00:05.5, 2:00 PM) and an offset (Z, +05:30),
  or with the time of day or a weekday name before it.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

DAY_FIRST = "day_first"
MONTH_FIRST = "month_first"
ORDERS = (DAY_FIRST, MONTH_FIRST)

_TIME = r"\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:\s*[AaPp]\.?[Mm]\.?)?"
_ZONE = r"(?:Z|z|UTC|GMT|[+-]\d{2}(?::?\d{2})?)"
_REST = rf"(?:[Tt\s,]*{_TIME}\s*{_ZONE}?)?"
_WEEKDAY = r"^(?:mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun)[a-z]*\.?,?\s+"
_LEADING_TIME = rf"^({_TIME})[\s,]+(\S.*)$"
_MONTHS = "jan feb mar apr may jun jul aug sep sept oct nov dec".split()
_MONTH = r"(jan|feb|mar|apr|may|jun|jul|aug|sept|sep|oct|nov|dec)[a-z]*\.?"
_SEP = r"\s*[/.\-]\s*|\s+"
_YEAR_FIRST = rf"^(\d{{4}})\s*([/.\-])\s*(\d{{1,2}})\s*\2\s*(\d{{1,2}})(?!\d)({_REST})$"
_YEAR_MONTH = r"^(\d{4})[/\-](\d{1,2})$"
_SHORT_DATE = rf"^(\d{{1,2}})({_SEP})(\d{{1,2}})(?:{_SEP})(\d{{4}}|\d{{2}})(?!\d)({_REST})$"
_DAY_NAME = rf"^(\d{{1,2}})(?:st|nd|rd|th)?[\s\-/.]*{_MONTH}[\s\-/.,]*(\d{{4}})(?!\d)({_REST})$"
_NAME_DAY = rf"^{_MONTH}[\s\-/.]*(\d{{1,2}})(?:st|nd|rd|th)?[\s,]+(\d{{4}})(?!\d)({_REST})$"


def _full_year(text: pd.Series) -> pd.Series:
    """A year of two digits as four: 69 to 99 are 1969 to 1999, 00 to 68 are 2000 to 2068."""
    number = text.astype(int)
    return number.where(text.str.len() == 4, number + 2000 - 100 * (number >= 69)).astype(str).str.zfill(4)


def _stamp(year: pd.Series, month: pd.Series, day: pd.Series, rest: pd.Series) -> pd.Series:
    """UTC timestamps from the parts of a date. The text is year first, which has one reading."""
    rest = rest.fillna("").str.replace(r"^[Tt\s,]+", " ", regex=True).str.replace(",", ".", regex=False)
    rest = rest.str.replace(r"\s*(?:UTC|GMT)$", "Z", regex=True)
    day = pd.Series(day, index=year.index) if not isinstance(day, pd.Series) else day
    text = year.astype(str).str.zfill(4) + "-" + month.astype(str).str.zfill(2) + "-" + day.astype(str).str.zfill(2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime((text + rest).astype(object), errors="coerce", utc=True, format="mixed")


def _separator_is_dot(separators: pd.Series) -> bool:
    return bool((separators.str.strip() == ".").all())


# Rows out of order, as a part of all rows, up to which a table counts as sorted by time.
_FEW_OUT_OF_ORDER = 0.05


def _rows_in_the_other_order(times: np.ndarray, other: np.ndarray) -> np.ndarray | None:
    """The fewest rows that need the other date for a table that never goes back in time.

    None when no choice between the two dates of each row gives such a table.
    """
    n = len(times)
    never = n + 1
    cost_time, cost_other = 0, 1 if other[0] != times[0] else never
    came_from = np.zeros((n, 2), dtype=np.int8)
    for i in range(1, n):
        costs = []
        for choice, now in enumerate((times[i], other[i])):
            if choice and other[i] == times[i]:
                costs.append(never)
                continue
            before_time = cost_time if times[i - 1] <= now else never
            before_other = cost_other if other[i - 1] <= now else never
            came_from[i, choice] = before_other < before_time
            costs.append(min(min(before_time, before_other) + choice, never))
        cost_time, cost_other = costs
        if min(costs) >= never:
            return None
    if min(cost_time, cost_other) >= never:
        return None
    changed = np.zeros(n, dtype=bool)
    choice = int(cost_other < cost_time)
    for i in range(n - 1, -1, -1):
        changed[i] = bool(choice)
        choice = came_from[i, choice]
    return changed


def _row_order_note(read: pd.Series, other: pd.Series, text: pd.Series, column: str, day_first: bool) -> str:
    """A note when a few dates fit the order of the rows only with day and month exchanged.

    03/05/2024 between 4 and 6 March is 5 March, although the column has the day first.
    The cell itself is a valid date, so the rows are the only sign. The note needs a table
    that is sorted by time apart from such dates. A table in another order gets no note.
    """
    known = read.notna().to_numpy() & other.notna().to_numpy()
    times, exchanged = read[known].astype("int64").to_numpy(), other[known].astype("int64").to_numpy()
    if len(times) < 3:
        return ""
    steps = np.diff(times)
    sign = 1 if (steps > 0).sum() >= (steps < 0).sum() else -1
    back = int((sign * steps < 0).sum())
    if back == 0 or back > max(1, _FEW_OUT_OF_ORDER * len(steps)):
        return ""
    changed = _rows_in_the_other_order(sign * times, sign * exchanged)
    if changed is None or changed.sum() > len(times) / 2:
        return ""
    sample = text[known][changed].iloc[0]
    order = "month" if day_first else "day"
    return (
        f" The row order suggests that one or more dates of column '{column}', such as '{sample}', have the "
        f"{order} first, unlike the other dates."
    )


def read_dates(values: pd.Series, column: str, order: str | None = None) -> tuple[pd.Series, str, str | None]:
    """The dates of a column as UTC timestamps, a note, and the order of day and month.

    A cell that has none of the forms of this module gives NaT. The note is empty unless
    the column has dates such as 03/04/2024 and no cell settles which number is the day, or
    the order of the rows shows that a few dates have day and month exchanged.
    The order is "day_first", "month_first", or None for a column without such dates.
    order states the order of an earlier table (the table of a model), and the column
    is read in it. A column that shows both orders, or another order than the stated
    one, raises ValueError.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, utc=True), "", None
    text = values.astype("string").str.strip()
    text = text.str.replace(_WEEKDAY, "", regex=True, flags=re.IGNORECASE)
    text = text.str.replace(_LEADING_TIME, r"\2 \1", regex=True)
    out = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    note = ""

    first = text.str.extract(_YEAR_FIRST)
    rows = first[0].notna()
    if rows.any():
        out.loc[rows] = _stamp(first.loc[rows, 0], first.loc[rows, 2], first.loc[rows, 3], first.loc[rows, 4])

    month_only = text.str.extract(_YEAR_MONTH)
    rows = month_only[0].notna()
    if rows.any():
        out.loc[rows] = _stamp(month_only.loc[rows, 0], month_only.loc[rows, 1], 1, month_only.loc[rows, 0].str[:0])

    named = text.str.extract(_DAY_NAME, flags=re.IGNORECASE)
    rows = named[0].notna()
    if rows.any():
        month = named.loc[rows, 1].str.lower().str[:3].map(lambda m: _MONTHS.index(m) % 12 + 1 if m != "oct" else 10)
        out.loc[rows] = _stamp(named.loc[rows, 2], month, named.loc[rows, 0], named.loc[rows, 3])
    named = text.str.extract(_NAME_DAY, flags=re.IGNORECASE)
    rows = named[0].notna()
    if rows.any():
        month = named.loc[rows, 0].str.lower().str[:3].map(lambda m: _MONTHS.index(m) % 12 + 1 if m != "oct" else 10)
        out.loc[rows] = _stamp(named.loc[rows, 2], month, named.loc[rows, 1], named.loc[rows, 3])

    parts = text.str.extract(_SHORT_DATE)
    short = parts[0].notna()
    used = None
    if short.any():
        one, two = parts.loc[short, 0].astype(int), parts.loc[short, 2].astype(int)
        year = parts.loc[short, 3]
        if (year.str.len() == 2).all() and (year.astype(int) <= 31).all() and year.nunique() > max(2, one.nunique()):
            sample = text[short].iloc[0]
            raise ValueError(
                f"The column '{column}' has dates such as '{sample}' with two digits for the year, and the last "
                "number changes more than the first. DiGiTerra cannot tell which number is the year. Write "
                "the year with four digits, or the dates as 2024-01-31, then upload the file again."
            )
        day_first, month_first = bool((one > 12).any()), bool((two > 12).any())
        if day_first and month_first:
            a = text[short][one > 12].iloc[0]
            b = text[short][two > 12].iloc[0]
            raise ValueError(
                f"The column '{column}' has dates with the day first, such as '{a}', and dates with the "
                f"month first, such as '{b}'. Write every date in one order, or as 2024-01-31, then "
                "upload the file again."
            )
        if order in ORDERS:
            against = month_first if order == DAY_FIRST else day_first
            if against:
                sample = text[short][(two if order == DAY_FIRST else one) > 12].iloc[0]
                was = "day first" if order == DAY_FIRST else "month first"
                raise ValueError(
                    f"The model was trained on dates with the {was} in column '{column}', and this file has "
                    f"dates in the other order, such as '{sample}'. Write the dates in the order of the "
                    "training file, or as 2024-01-31, then upload the file again."
                )
            day_first = order == DAY_FIRST
        elif not day_first and not month_first:
            day_first = _separator_is_dot(parts.loc[short, 1])
            sample = text[short].iloc[0]
            words = "day, month, year" if day_first else "month, day, year"
            note = (
                f" The dates of column '{column}', such as '{sample}', can be read with the day first or "
                f"with the month first. DiGiTerra read them as {words}. If that is not the order of the "
                "file, write the dates as 2024-01-31."
            )
        used = DAY_FIRST if day_first else MONTH_FIRST
        day, month = (one, two) if day_first else (two, one)
        out.loc[short] = _stamp(_full_year(year), month, day, parts.loc[short, 4])
        if not note:
            either = (one <= 12) & (two <= 12) & (one != two)
            if either.any():
                other = out.copy()
                both = short.copy()
                both[short] = either.to_numpy()
                other.loc[both] = _stamp(
                    _full_year(year[either]), day[either], month[either], parts.loc[short, 4][either]
                )
                note = _row_order_note(out, other, text, column, day_first)
    return out, note, used


def compact_dates(values: pd.Series) -> pd.Series | None:
    """Whole numbers such as 20240131 as UTC timestamps, or None when the column is not of that kind.

    Every value has to be a date between 1900 and 2100 written as year, month, day
    without separators. As numbers, 20240131 and 20240201 are 70 apart and not one day.
    """
    number = pd.to_numeric(values, errors="coerce")
    if number.isna().any() or len(number) == 0 or (number != number.round()).any():
        return None
    if not number.between(19000101, 21001231).all():
        return None
    read = pd.to_datetime(number.astype("int64").astype(str), format="%Y%m%d", errors="coerce", utc=True)
    return None if read.isna().any() else pd.Series(read, index=values.index)


def number_dates(values: pd.Series, column: str) -> str:
    """A note for whole numbers that look like dates without separators, such as 240131.

    20240131 is read as a date by compact_dates. 31012024 has the day first, so the
    numbers do not follow the dates, and the column stops with a message. For numbers
    of six digits the column is read as numbers, and the note says so.
    """
    number = pd.to_numeric(values, errors="coerce")
    if len(number) < 3 or number.isna().any() or (number != number.round()).any() or number.nunique() < 3:
        return ""
    text = number.astype("int64").astype(str)
    sample = text.iloc[0]

    def reads(form: str, cells: pd.Series = text) -> bool:
        return bool(pd.to_datetime(cells, format=form, errors="coerce").notna().all())

    if (text.str.len().isin([7, 8])).all() and compact_dates(values) is None:
        wide = text.str.zfill(8)
        years = wide.str[4:].astype(int).between(1900, 2100).all()
        if years and (reads("%d%m%Y", wide) or reads("%m%d%Y", wide)):
            raise ValueError(
                f"The column '{column}' has numbers such as {sample}, which look like dates with the year last. "
                "The numbers do not follow the order of such dates. Write the dates as 2024-01-31, then "
                "upload the file again."
            )
    six = (text.str.len() == 6).all() and (reads("%Y%m") or reads("%y%m%d") or reads("%d%m%y"))
    long = (text.str.len() == 12).all() and reads("%Y%m%d%H%M")
    long = long or ((text.str.len() == 14).all() and reads("%Y%m%d%H%M%S"))
    if six or long:
        return (
            f" The column '{column}' has numbers such as {sample}, which look like dates without separators. "
            "DiGiTerra read them as numbers. If they are dates, write them as 2024-01-31."
        )
    return ""


FORMS = "2024-01-31, 31/01/2024, 31.01.2024 or 31 Jan 2024, with a time such as 14:00 after the date"

__all__ = ["DAY_FIRST", "FORMS", "MONTH_FIRST", "compact_dates", "number_dates", "read_dates"]

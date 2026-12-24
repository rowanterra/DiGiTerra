"""Read a column of date text in one order of day and month for the whole column.

A date such as 03/04/2024 is 4 March in one country and 3 April in another. Read one
cell at a time, 13/01/2024 can only be 13 January while 12/01/2024 becomes 1 December,
so the order of the rows in time is wrong. Here the cells of a column settle the order
together: a first number above 12 is a day, and a second number above 12 is a day.
When no cell settles the order, the order is month first for / and -, and day first
for a dot, and the note that read_dates returns says so.
"""

from __future__ import annotations

import warnings

import pandas as pd

# 31/01/2024, 31.01.24, 1-31-2024, each with an optional time of day after it.
_SHORT_DATE = r"^(\d{1,2})([/.\-])(\d{1,2})\2(\d{4}|\d{2})(?!\d)(.*)$"


def _full_year(text: pd.Series) -> pd.Series:
    """A year of two digits as four: 69 to 99 are 1969 to 1999, 00 to 68 are 2000 to 2068."""
    number = text.astype(int)
    return number.where(text.str.len() == 4, number + 2000 - 100 * (number >= 69)).astype(str).str.zfill(4)


def read_dates(values: pd.Series, column: str) -> tuple[pd.Series, str]:
    """The dates of a column as UTC timestamps (NaT for a cell that is not a date), and a note.

    The note is empty unless the column has dates such as 03/04/2024 and no cell settles
    which number is the day. A column whose cells show both orders raises ValueError.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.to_datetime(values, utc=True), ""
    text = values.astype("string").str.strip()
    parts = text.str.extract(_SHORT_DATE)
    short = parts[0].notna()
    out = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns, UTC]")
    note = ""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if (~short & text.notna()).any():
            # Year-first dates and dates with a month name have one reading for each cell.
            rest = text[~short & text.notna()].astype(object)
            out.loc[rest.index] = pd.to_datetime(rest, errors="coerce", utc=True, format="mixed")
        if short.any():
            first, second = parts.loc[short, 0].astype(int), parts.loc[short, 2].astype(int)
            day_first, month_first = bool((first > 12).any()), bool((second > 12).any())
            if day_first and month_first:
                a = text[short][first > 12].iloc[0]
                b = text[short][second > 12].iloc[0]
                raise ValueError(
                    f"The column '{column}' has dates with the day first, such as '{a}', and dates with the "
                    f"month first, such as '{b}'. Write every date in one order, or as 2024-01-31, then "
                    "upload the file again."
                )
            if not day_first and not month_first:
                day_first = bool((parts.loc[short, 1] == ".").all())
                sample = text[short].iloc[0]
                order = "day, month, year" if day_first else "month, day, year"
                note = (
                    f" The dates of column '{column}', such as '{sample}', can be read with the day first or "
                    f"with the month first. DiGiTerra read them as {order}. If that is not the order of the "
                    "file, write the dates as 2024-01-31."
                )
            day, month = (first, second) if day_first else (second, first)
            iso = (
                _full_year(parts.loc[short, 3])
                + "-"
                + month.astype(str).str.zfill(2)
                + "-"
                + day.astype(str).str.zfill(2)
                + parts.loc[short, 4].fillna("")
            )
            out.loc[iso.index] = pd.to_datetime(iso.astype(object), errors="coerce", utc=True, format="mixed")
    return out, note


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


__all__ = ["compact_dates", "read_dates"]

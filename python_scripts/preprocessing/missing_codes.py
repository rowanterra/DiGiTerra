"""Cells of a numeric column that state "no value" as text, such as "#DIV/0!" or "--".

A spreadsheet writes an error literal where a formula has no result, and people write
"--" or "?" where a measurement is absent. One such cell makes pandas read the column
as text, and a text feature is encoded as one category for each distinct number. This
module reads those cells as blanks, so the column stays numeric and the missing-value
setting of the run decides what happens to the rows.

A column is changed only when every other cell is a number, a blank, or a
detection-limit token (python_scripts.preprocessing.detection_limits), and at least
one cell is a number. A column of labels is not changed.

numbers_read_as_text reports a text column that is mostly numbers and has other text
that this module does not know, such as "12 mg/L". The data checks stop a run on such
a feature, because the encoding is not what the file means.
"""

from __future__ import annotations

import pandas as pd

from python_scripts.preprocessing.detection_limits import _ABOVE, _BELOW, _NO_LIMIT

# Compared in lower case after the surrounding spaces are removed.
MISSING_CODES = frozenset(
    {
        "#div/0!",
        "#n/a",
        "#na",
        "#value!",
        "#ref!",
        "#name?",
        "#num!",
        "#null!",
        "#error!",
        "-",
        "--",
        "---",
        "\u2013",
        "\u2014",
        "?",
        "??",
        ".",
        "..",
        "...",
        "*",
        "na",
        "n/a",
        "n.a.",
        "nan",
        "null",
        "none",
        "missing",
        "not measured",
        "not analyzed",
        "not analysed",
    }
)
# A text column counts as numbers when at least this share of its filled cells are numbers.
MOSTLY_NUMERIC_SHARE = 0.8
EXAMPLES_SHOWN = 3


def _parts(series: pd.Series):
    """Masks over one text column: filled, number, detection-limit token, missing code."""
    text = series.astype("string").str.strip()
    present = (series.notna() & (text != "")).fillna(False).astype(bool)
    numeric = pd.to_numeric(text.where(present), errors="coerce")
    number = present & numeric.notna()
    lowered = text.str.lower()
    token = (
        present & ~number & (text.str.match(_BELOW) | text.str.match(_ABOVE) | lowered.isin(_NO_LIMIT)).fillna(False)
    )
    code = present & ~number & ~token & lowered.isin(MISSING_CODES).fillna(False)
    return text, present, numeric, number, token, code


def _is_text(series: pd.Series) -> bool:
    return not (
        pd.api.types.is_numeric_dtype(series)
        or pd.api.types.is_datetime64_any_dtype(series)
        or pd.api.types.is_bool_dtype(series)
    )


def blank_missing_codes(df: pd.DataFrame, columns=None):
    """Read missing-value codes in numeric columns as blanks. Returns (frame, summary).

    summary is {name: {"count": n, "codes": [..]}} for each changed column. columns
    restricts the search to those names; None means every text column.
    """
    summary: dict[str, dict] = {}
    out = df
    for name in df.columns:
        if columns is not None and name not in columns:
            continue
        series = df[name]
        if not _is_text(series):
            continue
        try:
            text, present, numeric, number, token, code = _parts(series)
        except (TypeError, ValueError):
            continue
        if not code.any() or not number.any() or (present & ~number & ~token & ~code).any():
            continue
        if out is df:
            out = df.copy()
        if token.any():
            # Detection-limit cells stay as text for the detection-limit rule.
            out[name] = series.astype(object).where(~code, other=None)
        else:
            out[name] = numeric.astype(float)
        seen = list(dict.fromkeys(text[code].tolist()))
        summary[str(name)] = {"count": int(code.sum()), "codes": seen[:EXAMPLES_SHOWN]}
    return out, summary


def describe_missing_codes(summary: dict) -> str | None:
    """One sentence per column for the upload and prediction notes."""
    if not summary:
        return None
    out = []
    for name, info in summary.items():
        count = int(info["count"])
        codes = ", ".join(str(c) for c in info["codes"])
        cells = "1 cell that is not a number" if count == 1 else f"{count:,} cells that are not numbers"
        verb = "The cell is read as a blank." if count == 1 else "The cells are read as blanks."
        out.append(f"Column {name} has {cells}, such as {codes}. {verb}")
    return " ".join(out)


def numbers_read_as_text(df: pd.DataFrame, columns) -> dict[str, dict]:
    """Text columns that are mostly numbers. {name: {"numbers": n, "other": n, "examples": [..]}}."""
    found: dict[str, dict] = {}
    for name in columns:
        if name not in df.columns:
            continue
        series = df[name]
        if not _is_text(series):
            continue
        try:
            text, present, _numeric, number, _token, _code = _parts(series)
        except (TypeError, ValueError):
            continue
        n_present = int(present.sum())
        n_number = int(number.sum())
        if not n_present or n_number == n_present or n_number / n_present < MOSTLY_NUMERIC_SHARE:
            continue
        other = present & ~number
        examples = [str(v)[:40] for v in dict.fromkeys(text[other].tolist())][:EXAMPLES_SHOWN]
        found[str(name)] = {"numbers": n_number, "other": int(other.sum()), "examples": examples}
    return found

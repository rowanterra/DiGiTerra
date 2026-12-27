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

import re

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
        out.append(f"The column '{name}' has {cells}, such as {codes}. {verb}")
    return " ".join(out)


# A number written with other characters. The check does not convert such a cell,
# because "12,5" and "1,234" look alike. Three forms are read as a number for certain:
# a separator or decimal comma with a sign, currency sign or percent sign, an accounting
# negative in parentheses, and a number with a unit. A unit counts when one unit
# is on at least _SAME_UNIT_SHARE of the cells with text after the number. A column of
# sample codes such as "100 A" and "101 B", plot names, dates and version numbers does
# not have one unit or a valid separator pattern, and such a column gets a warning.
_NUMBER_CORE = r"(?:\d{1,3}(?:[,.'\u00a0\u202f\u2009 ]\d{3})+(?:[.,]\d+)?|\d+[.,]\d+|\d+)"
_NUMBER_PREFIX = r"[+\-\u2212\u2013]?\s*[$\u20ac\u00a3\u00a5]?\s*"
_SURE_NUMBER = re.compile(
    rf"^(?:{_NUMBER_PREFIX}{_NUMBER_CORE}\s*%?|\(\s*[$\u20ac\u00a3\u00a5]?\s*{_NUMBER_CORE}\s*%?\s*\))$"
)
_NUMBER_WITH_UNIT = re.compile(
    rf"^{_NUMBER_PREFIX}{_NUMBER_CORE}\s*((?:[^\W\d_]|\u00b0)[\w/\u00b7^%\u00b0.\-]{{0,11}})$"
)
# Digits at the start and other characters after, in any pattern.
_DIGITS_WITH_TEXT = re.compile(r"^[+\-\u2212\u2013(]?\s*[$\u20ac\u00a3\u00a5]?\s*\d.{0,40}$")
_SAME_UNIT_SHARE = 0.8
_OTHER_MINUS = ("\u2212", "\u2013")
_OTHER_SPACE = ("\u00a0", "\u202f", "\u2009")


# Text after a number that is a unit of measurement for certain.
_KNOWN_UNITS = frozenset(
    "g kg mg ug \u00b5g \u03bcg ng t lb oz l ml ul \u00b5l dl m cm mm km um \u00b5m nm in ft mi ha "
    "s ms min h hr d yr ppm ppb ppt pct mol mmol umol nmol pa kpa mpa hpa bar mbar psi atm n kn j kj cal kcal "
    "w kw mw v mv kv ma hz khz mhz k ntu ph psu tds us ms/cm us/cm meq "
    # Flow, volume, time and rotation. A column such as "120 cfs" was read as sample codes.
    "cfs cms cfm gpm gph gpd mgd lpm lps gal gallon gallons bbl "
    "sec secs second seconds mins minute minutes hrs hour hours day days wk wks week weeks "
    "mo month months yrs year years rpm".split()
)


def _is_series_of_codes(cells: pd.Series, unit: str) -> bool:
    """True for cells such as "100 A" to "159 A", which are sample codes more often than numbers.

    The cells are whole numbers with at least three different values, and the text after
    the number is not a known unit. A shared suffix alone does not make the cells
    measurements, so the column keeps its labels and gets the warning for digits with text.
    A code can repeat, as the code of a replicate sample does. A number with a known unit,
    or with a decimal part, is a measurement and stops the run.
    """
    if unit in _KNOWN_UNITS or any(ch in unit for ch in "/%\u00b0^\u00b7"):
        return False
    numbers = cells.str.extract(r"^\s*([+\-]?\d+)\s*[^\d.,\s]", expand=False)
    return bool(numbers.notna().all() and numbers.nunique() >= 3)


def _shown(value) -> str:
    """A cell for a message, with a note where the odd character cannot be seen."""
    text = str(value)
    shown = text.strip()[:40]
    if any(ch in text for ch in _OTHER_SPACE):
        return f"{shown} (with a space that is not a plain space)"
    if any(ch in text for ch in _OTHER_MINUS):
        return f"{shown} (with a minus sign that is not the hyphen)"
    return shown


def numbers_read_as_text(df: pd.DataFrame, columns) -> dict[str, dict]:
    """Text columns that are numbers, or numbers written with other characters.

    {name: {"numbers": n, "other": n, "examples": [..], "formatted": n, "tokens": n, "unknown": n}}.
    numbers counts the cells that are plain numbers. formatted counts numbers written with
    other characters, and a number with a hidden space around it. tokens counts
    detection-limit cells and missing-value codes. unknown counts the rest. examples
    shows the unknown cells when the column has one, and otherwise the formatted cells and the tokens.
    An entry with the key "ambiguous" is a column of digits with text that is not a number
    for certain, such as sample codes or dates. It has numbers, ambiguous and examples only.
    """
    found: dict[str, dict] = {}
    for name in columns:
        if name not in df.columns:
            continue
        series = df[name]
        if not _is_text(series):
            continue
        try:
            text, present, _numeric, number, token, code = _parts(series)
            # A cell that is a number only after its surrounding spaces are removed.
            is_string = series.map(lambda v: isinstance(v, str)).astype(bool)
            hidden = present & number & is_string & pd.to_numeric(series, errors="coerce").isna()
            candidate = present & ~number & ~token & ~code
            formatted = candidate & text.str.match(_SURE_NUMBER).fillna(False)
            units = text.where(candidate & ~formatted).str.extract(_NUMBER_WITH_UNIT, expand=False)
            # One letter with no space before it, as in "2x" or "4x", is a label more often than a unit.
            units = units.where(~text.str.match(r"^.*\d[^\W\d_]$").fillna(False))
            with_unit = units.notna()
            if with_unit.any():
                counts = units[with_unit].str.casefold().value_counts()
                if counts.iloc[0] >= _SAME_UNIT_SHARE * int(with_unit.sum()):
                    same = with_unit & (units.str.casefold() == counts.index[0])
                    if not _is_series_of_codes(text[same], str(counts.index[0])):
                        formatted = formatted | same
            loose = candidate & ~formatted & text.str.match(_DIGITS_WITH_TEXT).fillna(False)
        except (TypeError, ValueError):
            continue
        n_present = int(present.sum())
        n_number = int((number & ~hidden).sum())
        n_formatted = int((formatted | hidden).sum())
        if not n_present or n_number == n_present:
            continue
        if (n_number + n_formatted) / n_present < MOSTLY_NUMERIC_SHARE:
            # Digits with text in a pattern that is not a number for certain.
            n_loose = int(loose.sum())
            if n_loose and (n_number + n_formatted + n_loose) / n_present >= MOSTLY_NUMERIC_SHARE:
                shown = series.astype("string")[loose | formatted].tolist()
                found[str(name)] = {
                    "ambiguous": n_loose + n_formatted,
                    "numbers": n_number,
                    "examples": [_shown(v) for v in dict.fromkeys(shown)][:EXAMPLES_SHOWN],
                }
            continue
        other = present & ~(number & ~hidden)
        known = token | code
        unknown = other & ~known & ~formatted & ~hidden
        raw = series.astype("string")
        # With a cell that DiGiTerra cannot read, the examples show such cells alone.
        if unknown.any():
            ordered = [*raw[unknown].tolist(), *raw[formatted | hidden].tolist()]
        else:
            ordered = [*raw[formatted | hidden].tolist(), *raw[other & known].tolist()]
        examples = [_shown(v) for v in dict.fromkeys(ordered)][:EXAMPLES_SHOWN]
        found[str(name)] = {
            "numbers": n_number,
            "other": int(other.sum()),
            "examples": examples,
            "formatted": n_formatted,
            "tokens": int((other & known).sum()),
            "unknown": int(unknown.sum()),
        }
    return found

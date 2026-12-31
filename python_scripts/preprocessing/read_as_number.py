"""Read a text column as numbers when a person chooses the type Number for the column.

A cell that is a number keeps its value. When every cell with other text is a number with
one unit, such as "501 gpm", the unit is dropped and the number is kept. A value such as
"<0.5" stays for the detection-limit rule. Every other cell becomes a blank, and the
missing-value setting of the run decides what happens to the row.

New rows at prediction are read in the same way, from the record of the run.
"""

from __future__ import annotations

import pandas as pd

from python_scripts.preprocessing.join_tables import numbers_after_a_join
from python_scripts.preprocessing.missing_codes import EXAMPLES_SHOWN, _is_text, _parts

STORE_KEY = "read_as_number"
_WITH_UNIT = r"^([+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*([^\W\d_][^\s,;]{0,11}|%|°[CF]?)$"


def _numbers_with_unit(text: pd.Series, rest: pd.Series, unit: str | None):
    """The numbers of the cells that have a number and one shared unit, and the unit."""
    parts = text.where(rest).str.extract(_WITH_UNIT)
    units = parts[1].dropna().str.casefold()
    if unit is None:
        if units.empty or units.nunique() != 1:
            return None, None
        unit = str(units.iloc[0])
    same = parts[1].str.casefold().eq(unit).fillna(False).astype(bool)
    return pd.to_numeric(parts[0].where(same), errors="coerce"), unit


def read_as_number(series: pd.Series, unit: str | None = None) -> tuple[pd.Series, dict]:
    """The column with its cells read as numbers, and what the reading did.

    The second value has numbers and blanks (counts of cells), codes (examples of the cells
    that became blanks), and unit (the dropped unit, or None).
    """
    if not _is_text(series):
        return series, {"numbers": int(series.notna().sum()), "blanks": 0, "codes": [], "unit": None}
    text, present, numeric, number, token, _code = _parts(series)
    rest = present & ~number & ~token
    with_unit, unit = _numbers_with_unit(text, rest, unit)
    if with_unit is not None:
        numeric = numeric.astype(float).where(number, with_unit.astype(float))
        rest = rest & with_unit.isna()
    values = numeric.astype(float).where(~rest & ~token)
    if token.any():
        kept = values.astype(object).where(values.notna(), None)
        out = kept.where(~token, series.astype(object))
    else:
        out = values
    out.name = series.name
    return out, {
        "numbers": int(values.notna().sum()) + int(token.sum()),
        "blanks": int(rest.sum()),
        "codes": list(dict.fromkeys(text[rest].tolist()))[:EXAMPLES_SHOWN],
        "unit": unit if with_unit is not None else None,
    }


def record_after_join(record: dict | None, first_positions) -> dict:
    """The record for a joined table: the cells of the file are in the row order of the join.

    With no row positions the cells are left out, so Undo is refused.
    """
    out = {}
    for name, info in (record or {}).items():
        cells = info.get("source") or []
        known = first_positions is not None and len(first_positions) and max(first_positions) < len(cells)
        rows = [cells[i] for i in first_positions] if known else []
        if rows:
            before, after = pd.Series(cells, dtype=object), pd.Series(rows, dtype=object)
            numbers = numbers_after_a_join(before, after)
            rows = [None if pd.isna(v) else v for v in numbers.tolist()] if numbers is not after else rows
        out[name] = {**info, "source": rows}
    return out


def recorded_units(store: dict) -> dict:
    """{column: unit or None} for the record of a run."""
    return {str(name): info.get("unit") for name, info in (store.get(STORE_KEY) or {}).items()}


def apply_recorded(df: pd.DataFrame, record) -> pd.DataFrame:
    """New rows with the columns of the record read as numbers."""
    if not isinstance(record, dict):
        return df
    for name, unit in record.items():
        if name in df.columns and _is_text(df[name]):
            if unit is None or isinstance(unit, str):
                df = df.assign(**{name: read_as_number(df[name], unit or "")[0]})
    return df

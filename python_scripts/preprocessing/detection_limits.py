"""Values reported as below a detection limit, such as "<0.5" or "ND".

A laboratory reports a concentration below its detection limit as text. One such
cell makes a numeric column a text column, and the column is then unusable as a
measurement. This module finds those columns at upload and replaces each censored
cell with a number by one stated rule, so the column stays numeric. The rule and
the count of replaced cells for each column are returned for the upload response
and the run record.

Rules:
    half    half the limit (the default, a common convention in geochemistry)
    limit   the limit itself
    zero    0
    text    no change; the column stays text

A token with no number, such as "ND" or "BDL", states no limit. Under every rule
other than text the cell becomes a blank, and the missing-value setting of the
run decides what happens to it.

A column is changed only when every other cell in it is a number or a blank, so a
column of labels is never touched.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

RULES = ("half", "limit", "zero", "text")
DEFAULT_RULE = "half"
# A number as a laboratory writes it: 5, 5.0, .5, or 5. with no digit after the point.
_NUMBER = r"((?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)"
_BELOW = re.compile(rf"^\s*<\s*=?\s*{_NUMBER}\s*$")
# A value above the upper limit of the method, such as ">100". The cell becomes the
# limit under every replacement rule, because half the limit or 0 has no meaning here.
_ABOVE = re.compile(rf"^\s*>\s*=?\s*{_NUMBER}\s*$")
_NO_LIMIT = {
    "nd",
    "n.d.",
    "n.d",
    "bdl",
    "b.d.l.",
    "<dl",
    "<lod",
    "<loq",
    "<mdl",
    "<rl",
    "<lld",
    "non-detect",
    "nondetect",
}


def parse_rule(raw) -> str:
    value = str(raw or DEFAULT_RULE).strip().lower()
    if value not in RULES:
        raise ValueError(f"The detection-limit rule must be one of: {', '.join(RULES)}. The request sent {raw!r}.")
    return value


def _convert_column(series: pd.Series, rule: str):
    """Return (numeric series, n_below, n_no_limit, limits, n_above), or None when the column is not censored data."""
    text = series.astype("string").str.strip()
    present = series.notna() & (text != "")
    if not present.any():
        return None
    numeric = pd.to_numeric(text.where(present), errors="coerce")
    unparsed = present & numeric.isna()
    if not unparsed.any():
        return None
    limits = text.where(unparsed).str.extract(_BELOW, expand=False)
    below = unparsed & limits.notna()
    upper_limits = text.where(unparsed).str.extract(_ABOVE, expand=False)
    above = unparsed & upper_limits.notna()
    no_limit = unparsed & text.str.lower().isin(_NO_LIMIT)
    if (unparsed & ~below & ~above & ~no_limit).any() or not (below.any() or above.any() or no_limit.any()):
        return None
    # A column of tokens alone carries no measurement.
    if not (numeric.notna().any() or below.any() or above.any()):
        return None
    limit_values = pd.to_numeric(limits, errors="coerce")
    factor = {"half": 0.5, "limit": 1.0, "zero": 0.0}[rule]
    out = numeric.astype(float)
    out[below] = limit_values[below].astype(float) * factor
    out[above] = pd.to_numeric(upper_limits, errors="coerce")[above].astype(float)
    out[no_limit] = np.nan
    distinct = sorted({float(v) for v in limit_values[below].dropna()})
    return out, int(below.sum()), int(no_limit.sum()), distinct, int(above.sum())


def apply_detection_limits(df: pd.DataFrame, rule: str = DEFAULT_RULE, columns=None):
    """Replace censored cells in the text columns of df. Returns (frame, summary).

    summary is {"rule": rule, "columns": {name: {"below_limit": n, "no_limit": n,
    "limits": [..], "above_limit": n}}}. The key above_limit is present only when n is above 0.
    columns restricts the search to those names; None means every
    text column. With rule "text" the frame is returned unchanged with an empty summary.
    """
    rule = parse_rule(rule)
    summary = {"rule": rule, "columns": {}}
    if rule == "text":
        return df, summary
    out = df
    for name in df.columns:
        if columns is not None and name not in columns:
            continue
        series = df[name]
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_datetime64_any_dtype(series):
            continue
        converted = _convert_column(series, rule)
        if converted is None:
            continue
        values, n_below, n_no_limit, limits, n_above = converted
        if out is df:
            out = df.copy()
        out[name] = values
        summary["columns"][str(name)] = {"below_limit": n_below, "no_limit": n_no_limit, "limits": limits[:20]}
        if n_above:
            summary["columns"][str(name)]["above_limit"] = n_above
    return out, summary


RULE_PHRASE = {"half": "half the limit", "limit": "the limit", "zero": "0"}


def describe(summary: dict) -> str | None:
    """One message for the upload response and the run notes, or None when nothing was replaced."""
    columns = (summary or {}).get("columns") or {}
    if not columns:
        return None
    parts = []
    for name, info in columns.items():
        bits = []
        if info.get("below_limit"):
            bits.append(f"{info['below_limit']} below a limit")
        if info.get("above_limit"):
            bits.append(f"{info['above_limit']} above a limit")
        if info.get("no_limit"):
            bits.append(f"{info['no_limit']} with no limit stated")
        parts.append(f"{name} ({', '.join(bits)})")
    any_below = any(info.get("below_limit") for info in columns.values())
    any_above = any(info.get("above_limit") for info in columns.values())
    side = "below" if any_below or not any_above else "outside"
    message = f"DiGiTerra found values {side} a detection limit in these columns. {'; '.join(parts)}."
    if any_below or not any_above:
        message += f" Each value below a limit is replaced with {RULE_PHRASE[summary['rule']]}."
    if any_above:
        message += " Each value above a limit is replaced with the limit."
    if any(info.get("no_limit") for info in columns.values()):
        message += " A value with no limit stated is a blank."
    return message


PENDING_KEY = "detection_limits_pending"


def scan_detection_limits(df: pd.DataFrame) -> dict | None:
    """Count the censored cells of df without replacing one. None when the file has none.

    Returns {"columns": {name: counts}, "count": total, "source": {name: [cell text or None]}}.
    source keeps the cells of each such column as they were read, so the rule that
    Model Preprocessing sends can be applied, and applied again with another value.
    """
    _frame, summary = apply_detection_limits(df, "limit")
    columns = summary["columns"]
    if not columns:
        return None
    count = sum(
        int(info.get("below_limit", 0)) + int(info.get("above_limit", 0)) + int(info.get("no_limit", 0))
        for info in columns.values()
    )
    source = {name: [None if pd.isna(v) else str(v) for v in df[name].tolist()] for name in columns}
    return {"columns": columns, "count": count, "source": source}


def describe_pending(pending: dict) -> str:
    """One sentence for the upload response when the rule is not chosen yet."""
    parts = []
    for name, info in pending["columns"].items():
        bits = []
        for key, words in (
            ("below_limit", "below a limit"),
            ("above_limit", "above a limit"),
            ("no_limit", "with no limit stated"),
        ):
            if info.get(key):
                bits.append(f"{info[key]} {words}")
        parts.append(f"{name} ({', '.join(bits)})")
    return (
        f"DiGiTerra found values below a detection limit in these columns. {'; '.join(parts)}. "
        "Select the rule for these values on Model Preprocessing."
    )


def apply_pending_rule(store, rule: str):
    """Apply the rule to the columns that the upload scan found. Returns (frame, summary).

    The columns are first put back to the cells of the file, so a second request with
    another rule gives the result of that rule alone.
    """
    rule = parse_rule(rule)
    pending = store.get(PENDING_KEY) or {}
    frame = store["data"].copy()
    names = []
    for name, cells in (pending.get("source") or {}).items():
        if name in frame.columns and len(cells) == len(frame):
            frame[name] = pd.Series(cells, index=frame.index, dtype=object)
            names.append(name)
    frame, summary = apply_detection_limits(frame, rule, columns=set(names))
    return frame, summary


__all__ = [
    "DEFAULT_RULE",
    "PENDING_KEY",
    "RULES",
    "apply_detection_limits",
    "apply_pending_rule",
    "describe",
    "describe_pending",
    "parse_rule",
    "scan_detection_limits",
]

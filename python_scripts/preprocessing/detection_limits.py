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
_BELOW = re.compile(r"^\s*<\s*=?\s*([0-9]*\.?[0-9]+(?:[eE][+-]?[0-9]+)?)\s*$")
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
    """Return (numeric series, n_below, n_no_limit, limits), or None when the column is not censored data."""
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
    no_limit = unparsed & text.str.lower().isin(_NO_LIMIT)
    if (unparsed & ~below & ~no_limit).any() or not (below.any() or no_limit.any()):
        return None
    # A column of tokens alone carries no measurement.
    if not (numeric.notna().any() or below.any()):
        return None
    limit_values = pd.to_numeric(limits, errors="coerce")
    factor = {"half": 0.5, "limit": 1.0, "zero": 0.0}[rule]
    out = numeric.astype(float)
    out[below] = limit_values[below].astype(float) * factor
    out[no_limit] = np.nan
    distinct = sorted({float(v) for v in limit_values[below].dropna()})
    return out, int(below.sum()), int(no_limit.sum()), distinct


def apply_detection_limits(df: pd.DataFrame, rule: str = DEFAULT_RULE, columns=None):
    """Replace censored cells in the text columns of df. Returns (frame, summary).

    summary is {"rule": rule, "columns": {name: {"below_limit": n, "no_limit": n,
    "limits": [..]}}}. columns restricts the search to those names; None means every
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
        values, n_below, n_no_limit, limits = converted
        if out is df:
            out = df.copy()
        out[name] = values
        summary["columns"][str(name)] = {"below_limit": n_below, "no_limit": n_no_limit, "limits": limits[:20]}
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
        if info.get("no_limit"):
            bits.append(f"{info['no_limit']} with no limit stated")
        parts.append(f"{name} ({', '.join(bits)})")
    message = (
        f"DiGiTerra found values below a detection limit in these columns. {'; '.join(parts)}. "
        f"Each value below a limit is replaced with {RULE_PHRASE[summary['rule']]}."
    )
    if any(info.get("no_limit") for info in columns.values()):
        message += " A value with no limit stated is a blank."
    return message


__all__ = ["DEFAULT_RULE", "RULES", "apply_detection_limits", "describe", "parse_rule"]

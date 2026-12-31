"""Join the uploaded table with a second table on one or more matching columns.

A study often has its measurements in one file and the site or sample descriptions in
another. The two files share a column such as a sample ID. This module adds the
columns of the second table to the rows of the first table that have the same value
in the matching columns.

Before a join, ``check_join`` counts the rows of each table that have a match, the
rows that have none, the rows with a blank in a matching column, and the values that
repeat. A value that repeats in the second table would copy a row of the first table
once for each repeat, so ``join_tables`` stops on such a value unless the request
states what to do with the repeats.

Comparison of two cells:
    A number is compared as a number, so 7 and 7.0 are equal. A number typed as text,
    such as "2.0", is compared as that number. The rule is the same for a number of any
    size: 1000000000000000 and 1000000000000000.0 are equal.
    Text is compared after the spaces at both ends are removed. "007" and "7" differ.
    A date cell and a date as text in the form 2024-01-31 are equal. Other date forms are text.
    Upper and lower case differ unless ignore_case is set.
    A blank cell matches no row.

The rows of the joined table are in the order of the first table.
"""

from __future__ import annotations

import re
from decimal import Decimal

import pandas as pd

from python_scripts.preprocessing.utilities import is_text_column

KEEP_RULES = ("all", "matching")
REPEAT_RULES = ("stop", "first", "all")
MAX_KEY_COLUMNS = 5
MAX_EXAMPLES = 5
# join_tables puts the position in the first table of each joined row in ``frame.attrs`` under this name.
FIRST_ROWS_ATTR = "first_rows"
SECOND_FILE_SUFFIX = " (file 2)"
_SEPARATOR = "\x1f"


class JoinRefused(ValueError):
    """The request names a join that DiGiTerra does not make. The message states the reason."""


# A plain decimal number with no zeros before it. "007" is not such a number and stays text.
_PLAIN_NUMBER = re.compile(r"^[+-]?(0|[1-9]\d{0,39})(\.\d{1,40})?$")
_LEADING_ZEROS = re.compile(r"^[+-]?0\d+(\.\d+)?$")


def _number_text(value) -> str:
    """One text for a number of any size. A whole number has no decimal point: 7, 7.0 and "7.0" give "7"."""
    if isinstance(value, str):
        number = Decimal(value)
        if number == number.to_integral_value():
            return str(int(number))
        value = float(number)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return repr(value)
    return str(int(value))


_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?$")


def _date_text(text: str) -> str:
    """One form for a date cell and for a date as text in the order year-month-day.

    A time of midnight is left out, so the date cell 2024-01-01 00:00:00 equals the text 2024-01-01.
    """
    day, _, clock = text.replace("T", " ").partition(" ")
    if not clock:
        return day
    if clock.count(":") == 1:
        clock += ":00"
    if "." in clock:
        clock = clock.rstrip("0").rstrip(".")
    return day if clock == "00:00:00" else f"{day} {clock}"


def _cell_text(value, ignore_case: bool):
    """The text that stands for one cell in a comparison, or None for a blank."""
    if value is None:
        return None
    if isinstance(value, bool):
        text = str(value)
    elif isinstance(value, (int,)):
        text = str(value)
    elif isinstance(value, float):
        if value != value:  # NaN
            return None
        text = _number_text(value)
    else:
        try:
            if pd.isna(value):
                return None
        except (TypeError, ValueError):
            pass
        if hasattr(value, "isoformat"):
            text = _date_text(value.isoformat())
        elif hasattr(value, "item"):
            return _cell_text(value.item(), ignore_case)
        else:
            text = str(value).strip()
            if _PLAIN_NUMBER.match(text):
                # A number typed as text, such as "2.0" in a column that also has words.
                return _number_text(text)
            if _ISO_DATE.match(text):
                text = _date_text(text)
    if text == "":
        return None
    return text.casefold() if ignore_case else text


def key_series(frame: pd.DataFrame, columns, ignore_case: bool = False) -> pd.Series:
    """One comparison text for each row from the matching columns. None when a cell is blank."""
    parts = [[_cell_text(v, ignore_case) for v in frame[name].tolist()] for name in columns]
    keys = []
    for cells in zip(*parts, strict=True):
        keys.append(None if any(c is None for c in cells) else _SEPARATOR.join(cells))
    return pd.Series(keys, index=frame.index, dtype=object)


def _cells_of_numbers(column: pd.Series):
    """The numbers of a text column, or None when a cell has other text or zeros in front, such as 007."""
    text = column.dropna().astype(str).str.strip()
    text = text[text != ""]
    if text.empty or text.str.match(_LEADING_ZEROS).any():
        return None
    numbers = pd.to_numeric(text, errors="coerce")
    if not numbers.abs().lt(float("inf")).all():
        return None
    return numbers.reindex(column.index)


def numbers_after_a_join(before: pd.Series, after: pd.Series) -> pd.Series:
    """The joined column as numbers when the join left out its last cell with other text.

    A cell such as "<30" makes a column of measurements text. Without that row the cells
    are numbers, as they are in a file that never had the cell. A column that was text for
    another reason, such as IDs with zeros in front, stays text.
    """
    if not is_text_column(after):
        return after
    numbers = _cells_of_numbers(after)
    if numbers is None:
        return after
    text = before.dropna().astype(str).str.strip()
    text = text[text != ""]
    was_numbers = pd.to_numeric(text, errors="coerce").notna().all()
    return after if was_numbers or text.str.match(_LEADING_ZEROS).any() else numbers


def _shown(key: str) -> str:
    return " | ".join(key.split(_SEPARATOR))


def _check_columns(first, second, first_keys, second_keys) -> None:
    if not first_keys or not second_keys:
        raise JoinRefused("Select a matching column in each file.")
    if len(first_keys) != len(second_keys):
        raise JoinRefused("Select the same number of matching columns in the two files.")
    if len(first_keys) > MAX_KEY_COLUMNS:
        raise JoinRefused(f"A join takes at most {MAX_KEY_COLUMNS} pairs of matching columns.")
    for label, frame, names in (("first", first, first_keys), ("second", second, second_keys)):
        for name in names:
            if name not in frame.columns:
                raise JoinRefused(f"The {label} file has no column named {name!r}.")
        if len(set(names)) != len(names):
            raise JoinRefused(f"A column of the {label} file is selected twice as a matching column.")


def added_column_names(first: pd.DataFrame, second: pd.DataFrame, second_keys) -> dict:
    """Map each column that the second table adds to its name in the joined table.

    A column of the second table with the name of a column of the first table gets the
    ending " (file 2)". The matching columns of the second table are not added.
    """
    taken = {str(c) for c in first.columns}
    names = {}
    for column in second.columns:
        if column in second_keys:
            continue
        new = str(column)
        if new in taken:
            new = f"{column}{SECOND_FILE_SUFFIX}"
            counter = 2
            while new in taken:
                new = f"{column}{SECOND_FILE_SUFFIX[:-1]}, {counter})"
                counter += 1
        taken.add(new)
        names[column] = new
    return names


def check_join(first, second, first_keys, second_keys, ignore_case: bool = False) -> dict:
    """Count what a join on these columns does, without making the join."""
    first_keys, second_keys = list(first_keys or []), list(second_keys or [])
    _check_columns(first, second, first_keys, second_keys)
    kf = key_series(first, first_keys, ignore_case)
    ks = key_series(second, second_keys, ignore_case)
    first_present, second_present = kf.notna(), ks.notna()
    second_counts = ks[second_present].value_counts(sort=False)
    first_counts = kf[first_present].value_counts(sort=False)
    # For each row of the first table, the number of rows of the second table with its value.
    per_row = kf.map(second_counts).fillna(0).astype(int)
    first_matched = int((per_row > 0).sum())
    second_matched = int(ks[second_present].isin(first_counts.index).sum())
    repeated_second = second_counts[second_counts > 1]
    multiplying = repeated_second[repeated_second.index.isin(first_counts.index)]
    names = added_column_names(first, second, second_keys)
    report = {
        "first_columns": [str(c) for c in first_keys],
        "second_columns": [str(c) for c in second_keys],
        "ignore_case": bool(ignore_case),
        "first_rows": int(len(first)),
        "second_rows": int(len(second)),
        "first_rows_matched": first_matched,
        "first_rows_unmatched": int((first_present & (per_row == 0)).sum()),
        "first_rows_blank": int((~first_present).sum()),
        "second_rows_matched": second_matched,
        "second_rows_unmatched": int(second_present.sum()) - second_matched,
        "second_rows_blank": int((~second_present).sum()),
        "first_repeated_values": int((first_counts > 1).sum()),
        "second_repeated_values": int(len(repeated_second)),
        "second_repeated_rows": int(repeated_second.sum()),
        "second_largest_repeat": int(repeated_second.max()) if len(repeated_second) else 1,
        "rows_multiply": bool(len(multiplying)),
        "multiplying_values": int(len(multiplying)),
        "rows_if_all_repeats": {
            "all": int(per_row.clip(lower=1).sum()),
            "matching": int(per_row.sum()),
        },
        "rows_if_one_row_per_value": {"all": int(len(first)), "matching": first_matched},
        "added_columns": [names[c] for c in names],
        "renamed_columns": {str(k): v for k, v in names.items() if str(k) != v},
        "joined_columns": int(len(first.columns) + len(names)),
        "examples": {
            "first_unmatched": [
                _shown(k) for k in pd.unique(kf[first_present & (per_row == 0)])[:MAX_EXAMPLES].tolist()
            ],
            "second_unmatched": [
                _shown(k) for k in pd.unique(ks[second_present & ~ks.isin(first_counts.index)])[:MAX_EXAMPLES].tolist()
            ],
            "second_repeated": [_shown(k) for k in multiplying.index[:MAX_EXAMPLES].tolist()],
        },
    }
    report["more_rows_if_case_ignored"] = 0
    if not ignore_case and report["first_rows_unmatched"]:
        folded = key_series(first, first_keys, True).isin(set(key_series(second, second_keys, True).dropna()))
        report["more_rows_if_case_ignored"] = max(0, int(folded.sum()) - first_matched)
    # Text with zeros in front stays text, so "007" does not equal the number 7.
    zeros = []
    for frame, names in ((first, first_keys), (second, second_keys)):
        for name in names:
            column = frame[name]
            if column.dtype == object or pd.api.types.is_string_dtype(column):
                cells = column.dropna().astype(str).str.strip()
                zeros.extend(cells[cells.str.match(_LEADING_ZEROS)].unique()[:MAX_EXAMPLES].tolist())
    report["leading_zero_values"] = list(dict.fromkeys(zeros))[:MAX_EXAMPLES]
    # The page shows the sentences of the selected rows to keep without a second check.
    report["messages"] = describe_check(report)
    report["messages_matching"] = describe_check(report, keep="matching")
    return report


def _n(count: int, one: str, many: str | None = None) -> str:
    return f"{count:,} {one if count == 1 else (many or one + 's')}"


def _have(count: int) -> str:
    return "has" if count == 1 else "have"


def _examples(values) -> str:
    return ", ".join(str(v) for v in values)


def describe_check(report: dict, keep: str = "all") -> list[str]:
    """Sentences for the page: each count of the check that a reader has to act on.

    keep is a rule of KEEP_RULES. It sets what becomes of a first-file row with no match.
    """
    out = []
    first, second = report["first_rows"], report["second_rows"]
    out.append(
        f"{report['first_rows_matched']:,} of {_n(first, 'row')} of the first file "
        f"{_have(report['first_rows_matched'])} a match in the second file."
    )
    if report["first_rows_unmatched"]:
        count = report["first_rows_unmatched"]
        text = f"{_n(count, 'row')} of the first file {_have(count)} no match"
        examples = report["examples"]["first_unmatched"]
        if examples:
            text += f" (values such as {_examples(examples)})"
        rows = "this row" if count == 1 else "these rows"
        if keep == "matching":
            out.append(f"{text}. The joined table leaves out {rows}.")
        else:
            out.append(f"{text}. The added columns are blank in {rows}.")
    if report["first_rows_blank"]:
        out.append(
            f"{_n(report['first_rows_blank'], 'row')} of the first file {_have(report['first_rows_blank'])} "
            f"a blank in a matching column and {'matches' if report['first_rows_blank'] == 1 else 'match'} no row."
        )
    unused = report["second_rows_unmatched"] + report["second_rows_blank"]
    if unused:
        text = (
            f"{unused:,} of {_n(second, 'row')} of the second file "
            f"{'matches' if unused == 1 else 'match'} no row of the first file"
        )
        examples = report["examples"]["second_unmatched"]
        if examples:
            text += f" (values such as {_examples(examples)})"
        out.append(text + (". This row is not" if unused == 1 else ". These rows are not") + " in the joined table.")
    if report.get("leading_zero_values") and (report["first_rows_unmatched"] or unused):
        out.append(
            "A matching column has text with zeros in front (values such as "
            f"{_examples(report['leading_zero_values'])}). "
            "Such text is compared as written, and 007 does not equal 7."
        )
    if report["more_rows_if_case_ignored"]:
        out.append(
            f"{_n(report['more_rows_if_case_ignored'], 'more row')} of the first file match when upper and "
            "lower case are read as equal."
        )
    if report["rows_multiply"]:
        text = (
            f"{_n(report['multiplying_values'], 'matching value')} of the first file "
            f"{'is' if report['multiplying_values'] == 1 else 'are'} in more than one row of the second file"
        )
        examples = report["examples"]["second_repeated"]
        if examples:
            text += f" (values such as {_examples(examples)})"
        text += (
            f". The largest count is {report['second_largest_repeat']:,} rows for one value. A join that keeps "
            f"every match has {report['rows_if_all_repeats'][keep]:,} rows."
        )
        out.append(text)
    elif report["second_repeated_values"]:
        out.append(
            f"{_n(report['second_repeated_values'], 'value')} of the second file repeat, and none of these "
            "values is in the first file."
        )
    if not report["first_rows_matched"]:
        out.append("No row matches. Check that the two columns contain the same kind of value.")
    return out


def join_tables(
    first: pd.DataFrame,
    second: pd.DataFrame,
    first_keys,
    second_keys,
    keep: str = "all",
    repeated: str = "stop",
    ignore_case: bool = False,
    max_cells: int = 0,
):
    """Return (joined table, record of the join).

    keep      "all" keeps every row of the first table. "matching" keeps the rows with a match.
    repeated  what to do when a matching value is in more than one row of the second table:
              "stop" raises JoinRefused, "first" uses the first such row, and "all" keeps
              every match, so the row of the first table is copied.
    max_cells stops a join whose table would have more cells. 0 means no limit.
    """
    if keep not in KEEP_RULES:
        raise JoinRefused(f"The rows to keep must be one of: {', '.join(KEEP_RULES)}. The request sent {keep!r}.")
    if repeated not in REPEAT_RULES:
        raise JoinRefused(
            f"The rule for repeated values must be one of: {', '.join(REPEAT_RULES)}. The request sent {repeated!r}."
        )
    report = check_join(first, second, first_keys, second_keys, ignore_case)
    first_keys, second_keys = list(first_keys), list(second_keys)
    if not report["first_rows_matched"]:
        raise JoinRefused("No join was made because no row of the first file has a match in the second file.")
    if report["rows_multiply"] and repeated == "stop":
        raise JoinRefused(
            f"{_n(report['multiplying_values'], 'matching value')} of the first file "
            f"{'is' if report['multiplying_values'] == 1 else 'are'} in more than one row of the second file "
            f"(values such as {_examples(report['examples']['second_repeated'])}). "
            "Select a rule for repeated values, then join the files."
        )
    use_all = repeated == "all" and report["rows_multiply"]
    rows = (report["rows_if_all_repeats"] if use_all else report["rows_if_one_row_per_value"])[keep]
    cells = rows * report["joined_columns"]
    if max_cells and cells > max_cells:
        raise JoinRefused(
            f"The joined table would have {rows:,} rows and {report['joined_columns']:,} columns "
            f"({cells:,} cells). The limit is {max_cells:,} cells."
        )
    names = added_column_names(first, second, second_keys)
    right = second[list(names)].rename(columns=names)
    key_name = "__digiterra_join_key__"
    right.insert(0, key_name, key_series(second, second_keys, ignore_case).to_numpy())
    right = right[right[key_name].notna()]
    if not use_all:
        right = right.drop_duplicates(subset=key_name, keep="first")
    left = first.reset_index(drop=True)
    left_keys = key_series(left, first_keys, ignore_case)
    # A position column keeps the order of the first table after the merge.
    position = "__digiterra_join_row__"
    left = left.assign(**{key_name: left_keys.to_numpy(), position: range(len(left))})
    joined = left.merge(right, how="left" if keep == "all" else "inner", on=key_name, sort=False)
    joined = joined.sort_values(position, kind="stable")
    # For each row of the joined table, the position of its row in the first table.
    first_positions = joined[position].to_numpy(dtype="int64")
    joined = joined.drop(columns=[key_name, position]).reset_index(drop=True)
    sources = [(c, left[c]) for c in first.columns] + [(new, second[old]) for old, new in names.items()]
    for column, before in sources:
        cells = joined[column]
        numbers = numbers_after_a_join(before, cells)
        if numbers is not cells:
            joined[column] = numbers
    if len(joined) != rows:
        raise RuntimeError(f"The join has {len(joined)} rows and the check counted {rows}.")
    record = {
        "first_columns": report["first_columns"],
        "second_columns": report["second_columns"],
        "keep": keep,
        "repeated_values": repeated if report["rows_multiply"] else "none in the matching rows",
        "ignore_case": bool(ignore_case),
        "rows_before": report["first_rows"],
        "columns_before": int(len(first.columns)),
        "rows_after": int(len(joined)),
        "columns_after": int(len(joined.columns)),
        "second_rows": report["second_rows"],
        "first_rows_matched": report["first_rows_matched"],
        "first_rows_unmatched": report["first_rows_unmatched"],
        "first_rows_blank": report["first_rows_blank"],
        "second_rows_not_used": report["second_rows_unmatched"] + report["second_rows_blank"],
        "matching_values_repeated_in_second": report["multiplying_values"],
        "added_columns": report["added_columns"],
        "renamed_columns": report["renamed_columns"],
    }
    joined.attrs[FIRST_ROWS_ATTR] = first_positions
    return joined, record


KEEP_PHRASE = {
    "all": "every row of the first file was kept",
    "matching": "the rows of the first file with a match were kept",
}
REPEAT_PHRASE = {
    "first": "For a value in more than one row of the second file, the first such row was used.",
    "all": "For a value in more than one row of the second file, the row of the first file is in the table "
    "once for each such row.",
}


def describe_join(record: dict) -> str:
    """One paragraph for the page, the model card and the run notes."""
    second = (record.get("second_file") or {}).get("filename") or "the second file"
    pairs = ", ".join(
        f"{a} = {b}" if a != b else str(a)
        for a, b in zip(record["first_columns"], record["second_columns"], strict=True)
    )
    text = (
        f"The table was joined with {second} on {pairs}, and {KEEP_PHRASE[record['keep']]}. "
        f"The table has {record['rows_after']:,} rows ({record['rows_before']:,} before the join) and "
        f"{_n(len(record['added_columns']), 'added column')}. "
        f"{_n(record['first_rows_matched'], 'row')} of the first file had a match."
    )
    blank = record["first_rows_unmatched"] + record["first_rows_blank"]
    if blank and record["keep"] == "all":
        text += f" The added columns are blank in {_n(blank, 'row')} with no match."
    if record.get("repeated_values") in REPEAT_PHRASE:
        text += " " + REPEAT_PHRASE[record["repeated_values"]]
    if record.get("ignore_case"):
        text += " Upper and lower case were read as equal."
    return text


def describe_joins(records) -> str | None:
    """The paragraphs of every join of the table, or None when the table is one file."""
    records = [r for r in (records or []) if isinstance(r, dict) and r.get("first_columns")]
    return " ".join(describe_join(r) for r in records) or None


def suggest_pairs(first: pd.DataFrame, second: pd.DataFrame) -> list[list[str]]:
    """Columns with the same name in the two tables, compared without case and outer spaces."""
    by_name = {}
    for column in second.columns:
        by_name.setdefault(str(column).strip().casefold(), str(column))
    return [[str(c), by_name[str(c).strip().casefold()]] for c in first.columns if str(c).strip().casefold() in by_name]


__all__ = [
    "KEEP_RULES",
    "REPEAT_RULES",
    "JoinRefused",
    "added_column_names",
    "check_join",
    "describe_check",
    "describe_join",
    "describe_joins",
    "join_tables",
    "key_series",
    "suggest_pairs",
]

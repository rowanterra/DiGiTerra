"""Join the uploaded table with a second file on matching columns.

Two routes. ``POST /join/check`` reads the second file and counts what a join on the
selected columns does. ``POST /join/apply`` makes the join, and the joined table then
is the table of the session. The browser sends the second file with each request, so
the session has one table at a time, as before.
"""

import datetime as _dt
import json
import logging
import os
import uuid

import numpy as np
import pandas as pd
from flask import Blueprint, current_app, jsonify, request

from core.constants import (
    COLUMN_NAME_DISPLAY_LENGTH,
    FILENAME_DISPLAY_LENGTH,
    HTTP_BAD_REQUEST,
    HTTP_INTERNAL_SERVER_ERROR,
    HTTP_TOO_MANY_REQUESTS,
    MAX_CELLS,
    MAX_FRAME_MB,
)
from core.helpers import (
    FrameTooLarge,
    allowed_file,
    clean_upload_name,
    describe_sheet,
    ensure_user_vis_dir,
    estimate_decoded_bytes,
    parser_error_sentence,
    take_sheet,
    upload_disk_name,
)
from core.model_change import file_marks
from core.state import MemoryBudgetExceeded, admit_frame, get_session_id, get_session_storage, reserve_transient
from core.table_change import names_columns_of_the_page, replaces_table, table_and_record_together
from core.worker import WorkerError, WorkerLimitUnavailable, read_table_isolated
from python_scripts.preprocessing.detection_limits import (
    PENDING_KEY,
    apply_detection_limits,
    describe,
    describe_pending,
    scan_detection_limits,
)
from python_scripts.preprocessing.holdout_rows import FILE_ROWS_KEY, joined_file_rows, table_file_rows
from python_scripts.preprocessing.join_tables import (
    FIRST_ROWS_ATTR,
    JoinRefused,
    check_join,
    describe_join,
    join_tables,
    suggest_pairs,
)
from python_scripts.preprocessing.missing_codes import blank_missing_codes, describe_missing_codes
from python_scripts.preprocessing.past_values import STORE_KEY as PAST_VALUES_KEY
from python_scripts.preprocessing.past_values import remove_past_columns
from python_scripts.preprocessing.read_as_number import STORE_KEY as NUMBER_KEY
from python_scripts.preprocessing.read_as_number import record_after_join
from python_scripts.reporting.bundle import sha256_file


def _past_values_removed_note(count: int) -> str:
    what = "The past-value column was" if count == 1 else f"The {count} past-value columns were"
    return (
        f"{what} removed, because past values are computed from the rows before a join. "
        "Forecast from past values adds past-value columns to the joined table."
    )


bp = Blueprint("join", __name__)
logger = logging.getLogger(__name__)

JOINS_KEY = "joins"
JOINED_TABLE_FILE = "joined_table.csv"
# Names tried in turn (joined_table.csv, joined_table_2.csv, ...) when another program has a file open.
JOINED_TABLE_NAMES = 5
JOINED_TABLE_NOT_WRITTEN = (
    "The file of the joined table was not written, because another program has the file open. "
    "The join is complete. Close joined_table.csv in the other program, then join again for a new file."
)
MAX_SUGGESTIONS_CHECKED = 10


class _Refusal(Exception):
    """A response that ends the request: (body, status)."""

    def __init__(self, message: str, status: int = HTTP_BAD_REQUEST):
        super().__init__(message)
        self.message, self.status = message, status


def _read_second_file():
    """Read the file of the request. Returns (table, file facts, missing-value codes)."""
    if "file" not in request.files:
        raise _Refusal("The request has no second file. Select a file and try again.")
    file = request.files["file"]
    if file.filename == "":
        raise _Refusal("No second file is selected. Select a file and try again.")
    if not allowed_file(file.filename):
        raise _Refusal("DiGiTerra cannot read this file type. Use a .csv, .tsv, .txt, .xlsx, .xlsm, or .parquet file.")
    stored_filename = upload_disk_name(file.filename)
    filepath = os.path.join(current_app.config["UPLOAD_FOLDER"], stored_filename)
    # A cleaning program can remove the folder while the application is open.
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    file.save(filepath)
    try:
        facts = {
            "filename": clean_upload_name(file.filename),
            "sha256": sha256_file(filepath),
            "bytes": int(os.path.getsize(filepath)),
        }
        # Both tables are in memory during the request.
        try:
            reserve_transient(get_session_id(), estimate_decoded_bytes(filepath))
        except MemoryBudgetExceeded as e:
            raise _Refusal(str(e), HTTP_TOO_MANY_REQUESTS) from e
        except Exception as e:  # unreadable container; the parser gives the specific message
            logger.debug("Decoded-size estimate unavailable for %s: %s", stored_filename, e)
        try:
            data = read_table_isolated(filepath, max_cells=MAX_CELLS, max_frame_mb=MAX_FRAME_MB)
        except FrameTooLarge as e:
            raise _Refusal(str(e)) from e
        except WorkerLimitUnavailable as e:
            logger.error("Isolated parse unavailable on this platform: %s", e)
            raise _Refusal(
                "DiGiTerra did not read the second file. This installation cannot apply a memory limit to "
                "the parse. Ask the operator to run the server profile on a platform whose kernel applies "
                "RLIMIT_AS. Linux and the BSDs apply it.",
                HTTP_INTERNAL_SERVER_ERROR,
            ) from e
        except WorkerError as e:
            raise _Refusal(f"DiGiTerra cannot read the second file within the limits for one upload. {e}") from e
        except pd.errors.EmptyDataError as e:
            raise _Refusal("The second file is empty. Select a file that contains data.") from e
        except pd.errors.ParserError as e:
            raise _Refusal(parser_error_sentence(e)) from e
        except Exception as e:
            logger.error("Error reading the second file: %s", e, exc_info=True)
            raise _Refusal(
                "DiGiTerra cannot read the second file. Save the file again from a spreadsheet program."
            ) from e
    finally:
        try:
            os.remove(filepath)
        except OSError:
            logger.debug("Temporary file of the join already removed or unavailable: %s", filepath)
    facts["sheet_note"] = describe_sheet(*take_sheet(data))
    if data.empty:
        raise _Refusal("The second file has no data rows. Select a file that contains data.")
    if data.columns.duplicated().any():
        seen, names = {}, []
        for col in data.columns:
            if col in seen:
                seen[col] += 1
                names.append(f"{col}.{seen[col]}")
            else:
                seen[col] = 0
                names.append(col)
        data.columns = names
    data, missing_codes = blank_missing_codes(data)
    facts["rows"], facts["columns"] = int(len(data)), int(len(data.columns))
    return data, facts, missing_codes


def _name_list(field: str) -> list[str]:
    """A list of column names from a form field that contains JSON, or one name."""
    raw = request.form.get(field)
    if raw is None or str(raw).strip() == "":
        return []
    try:
        value = json.loads(raw)
    except RecursionError as e:
        raise _Refusal(f"{field} must be a list of column names.") from e
    except ValueError:
        value = raw
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, (str, int, float)) for v in value):
        raise _Refusal(f"{field} must be a list of column names.")
    return [str(v) for v in value]


def _columns(frame, names: list[str], label: str) -> list:
    """The columns of frame with these names. A name is compared as text."""
    by_text = {}
    for column in frame.columns:
        by_text.setdefault(str(column), column)
    missing = [n for n in names if n not in by_text]
    if missing:
        raise _Refusal(f"The {label} file has no column named {missing[0]!r}.")
    return [by_text[n] for n in names]


def _flag(field: str) -> bool:
    return str(request.form.get(field) or "").strip().lower() in {"1", "true", "yes", "on"}


def _first_table(store):
    """The table of the session with the cells of the file in the detection-limit columns.

    The table has no past-value columns.
    """
    if store.get("data") is None:
        raise _Refusal("No data uploaded. Upload a file first.")
    # Past-value columns are computed from the rows before the join, so the join starts without them.
    first = remove_past_columns(store["data"], store.get(PAST_VALUES_KEY))
    pending = store.get(PENDING_KEY) or {}
    restored = None
    for name, cells in (pending.get("source") or {}).items():
        if name in first.columns and len(cells) == len(first):
            if restored is None:
                restored = first.copy()
            restored[name] = pd.Series(cells, index=first.index, dtype=object)
    return first if restored is None else restored


def _best_pair(first, second) -> tuple[list, dict | None]:
    """The same-name pair of columns with the most matching rows, and its check."""
    best, best_report = [], None
    for a, b in suggest_pairs(first, second)[:MAX_SUGGESTIONS_CHECKED]:
        try:
            report = check_join(first, second, _columns(first, [a], "first"), _columns(second, [b], "second"))
        except (JoinRefused, _Refusal):
            continue
        if best_report is None or report["first_rows_matched"] > best_report["first_rows_matched"]:
            best, best_report = [a, b], report
    if best_report is not None and not best_report["first_rows_matched"]:
        return [], None
    return best, best_report


@bp.route("/join/check", methods=["POST"])
@names_columns_of_the_page
def join_check():
    """Read the second file and count the matches of a join. No table changes."""
    store = get_session_storage()
    try:
        with table_and_record_together(get_session_id()):
            first = _first_table(store)
        second, facts, _codes = _read_second_file()
        first_names, second_names = _name_list("firstColumns"), _name_list("secondColumns")
        out = {
            "second_file": {k: facts[k] for k in ("filename", "rows", "columns")},
            "first_columns": [str(c) for c in first.columns],
            "second_columns": [str(c) for c in second.columns],
            "suggested": [],
            "check": None,
        }
        if first_names or second_names:
            out["check"] = check_join(
                first,
                second,
                _columns(first, first_names, "first"),
                _columns(second, second_names, "second"),
                ignore_case=_flag("ignoreCase"),
            )
        else:
            out["suggested"], out["check"] = _best_pair(first, second)
        return jsonify(out)
    except _Refusal as e:
        return jsonify({"error": e.message}), e.status
    except JoinRefused as e:
        return jsonify({"error": str(e)}), HTTP_BAD_REQUEST


def _whole_numbers_without_point(frame, names):
    """A copy of frame in which a matching column of whole numbers has no decimal point.

    A column of whole numbers with a blank is a column of decimal numbers in the table, and
    a CSV file of the table would show the ID 7 as 7.0.
    """
    out = frame
    for name in names:
        column = frame[name] if name in frame.columns else None
        if column is None or not pd.api.types.is_float_dtype(column):
            continue
        present = column.dropna()
        if len(present) and np.isfinite(present).all() and (present == np.floor(present)).all():
            if present.abs().max() < 2**53:
                if out is frame:
                    out = frame.copy()
                out[name] = column.astype("Int64")
    return out


def _write_joined_table(joined, first_keys) -> str | None:
    """Write the joined table as a file of the session, for a check of the join by eye.

    Returns the name of the file, or None when no file was written. A spreadsheet program
    on Windows locks a file that it has open. The table then goes to the next free name, so
    the page never offers the file of an earlier join.
    """
    from python_scripts.helpers import text_cells_as_text

    try:
        folder = ensure_user_vis_dir()
        table = text_cells_as_text(_whole_numbers_without_point(joined, first_keys))
    except Exception as e:
        logger.warning("File of the joined table not written: %s", e)
        return None
    stem, _, extension = JOINED_TABLE_FILE.rpartition(".")
    names = [JOINED_TABLE_FILE, *(f"{stem}_{n}.{extension}" for n in range(2, JOINED_TABLE_NAMES + 1))]
    for name in names:
        temporary = folder / f"{name}.{uuid.uuid4().hex}.tmp"
        try:
            table.to_csv(temporary, index=False)
            os.replace(temporary, folder / name)
            return name
        except OSError as e:
            logger.warning("File %s of the joined table not written: %s", name, e)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        except Exception as e:
            logger.warning("File of the joined table not written: %s", e)
            return None
    return None


def _short(name: str, limit: int) -> str:
    return name[:limit] + ("..." if len(name) > limit - 1 else "")


@bp.route("/join/apply", methods=["POST"])
@replaces_table
@names_columns_of_the_page
def join_apply():
    """Join the table of the session with the second file. The joined table replaces the table."""
    session_id = get_session_id()
    store = get_session_storage()
    try:
        first = _first_table(store)
        second, facts, second_codes = _read_second_file()
        sheet_note = facts.pop("sheet_note", None)
        first_keys = _columns(first, _name_list("firstColumns"), "first")
        second_keys = _columns(second, _name_list("secondColumns"), "second")
        # A rule that the upload request sent applies to the second file as well, so
        # "<0.5" is the same number in both files.
        limits = store.get("detection_limits") or {"rule": None, "columns": {}}
        rule = limits.get("rule")
        sent_rule = bool(rule) and not store.get(PENDING_KEY)
        added_limits = {}
        if sent_rule and rule != "text":
            limit_columns = {c for c in second.columns if c not in second_keys}
            second, second_limits = apply_detection_limits(second, rule, columns=limit_columns)
            added_limits = second_limits["columns"]
        joined, record = join_tables(
            first,
            second,
            first_keys,
            second_keys,
            keep=str(request.form.get("keep") or "all").strip().lower(),
            repeated=str(request.form.get("repeated") or "stop").strip().lower(),
            ignore_case=_flag("ignoreCase"),
            max_cells=MAX_CELLS,
        )
    except _Refusal as e:
        return jsonify({"error": e.message}), e.status
    except JoinRefused as e:
        return jsonify({"error": str(e)}), HTTP_BAD_REQUEST

    first_positions = joined.attrs.pop(FIRST_ROWS_ATTR, None)
    record["second_file"] = facts
    record["joined_at"] = _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat()
    renamed = record["renamed_columns"]
    try:
        admit_frame(session_id, joined)
    except MemoryBudgetExceeded as e:
        return jsonify({"error": str(e)}), HTTP_TOO_MANY_REQUESTS

    # Values below a detection limit. With a rule from the upload request, the columns
    # of both files have the rule. Otherwise the joined table is counted again, and
    # Model Preprocessing asks for the rule.
    detection_pending = None
    if sent_rule:
        columns = dict(limits.get("columns") or {})
        columns.update({renamed.get(str(k), str(k)): v for k, v in added_limits.items()})
        detection_summary = {"rule": rule, "columns": columns}
        detection_message = describe(detection_summary) if rule != "text" else None
    else:
        detection_pending = scan_detection_limits(joined)
        detection_summary = {"rule": None, "columns": {}}
        detection_message = describe_pending(detection_pending) if detection_pending else None
    store["detection_limits"] = detection_summary
    if detection_pending:
        store[PENDING_KEY] = detection_pending
    else:
        store.pop(PENDING_KEY, None)
    codes = dict(store.get("missing_codes") or {})
    codes.update({renamed.get(str(k), str(k)): v for k, v in (second_codes or {}).items() if k not in second_keys})
    store["missing_codes"] = codes

    fingerprint = dict(store.get("data_fingerprint") or {})
    fingerprint.setdefault("file_rows", fingerprint.get("rows", record["rows_before"]))
    fingerprint.setdefault("file_columns", fingerprint.get("columns", record["columns_before"]))
    fingerprint["rows"], fingerprint["columns"] = int(len(joined)), int(len(joined.columns))
    fingerprint[JOINS_KEY] = [*(fingerprint.get(JOINS_KEY) or []), record]
    store["data_fingerprint"] = fingerprint
    # The record of an earlier run describes the table before the join.
    store.pop("manifest_written", None)
    # A join can add, remove or repeat rows, and a past value is read from the rows of one
    # site in time order. The columns are removed, and the user adds them to the joined table.
    # A row of the joined table keeps the row number of its row in the uploaded file.
    file_rows = None
    if first_positions is not None:
        file_rows = joined_file_rows(table_file_rows(store, record["rows_before"]), first_positions)
    if file_rows is None:
        store.pop(FILE_ROWS_KEY, None)
    else:
        store[FILE_ROWS_KEY] = file_rows
    # Undo of the type Number puts the cells of the file back, so they follow the rows of the join.
    if store.get(NUMBER_KEY):
        store[NUMBER_KEY] = record_after_join(store[NUMBER_KEY], first_positions)
    past = store.pop(PAST_VALUES_KEY, None) or {}
    past_removed = [str(c) for c in past.get("new_columns", [])]

    # The joined table as a file of the session, for a check of the join by eye.
    table_file = _write_joined_table(joined, first_keys)

    columns = [str(c) for c in joined.columns]
    filename = str(fingerprint.get("filename") or "")
    join_note = describe_join(record)
    response = {
        "filename": _short(filename, FILENAME_DISPLAY_LENGTH),
        "columns": columns,
        "firstcol": _short(columns[0], COLUMN_NAME_DISPLAY_LENGTH),
        "numcols": len(columns),
        "lastcol": _short(columns[-1], COLUMN_NAME_DISPLAY_LENGTH),
        "rows": int(len(joined)),
        "total_cells": int(len(joined) * len(columns)),
        "join": record,
        "join_note": join_note,
        "second_filename": facts["filename"],
        "table_file": table_file,
        "file_marks": file_marks(ensure_user_vis_dir(), [table_file] if table_file else []),
    }
    warnings = [sheet_note] if sheet_note else []
    if table_file is None:
        response["table_file_note"] = JOINED_TABLE_NOT_WRITTEN
        warnings.append(JOINED_TABLE_NOT_WRITTEN)
    if past_removed:
        response["past_values_removed"] = past_removed
        response["past_values_removed_note"] = _past_values_removed_note(len(past_removed))
        warnings.append(response["past_values_removed_note"])
    missing_codes_note = describe_missing_codes({k: v for k, v in (second_codes or {}).items() if k not in second_keys})
    if missing_codes_note:
        warnings.append(missing_codes_note)
        response["missing_codes_note"] = missing_codes_note
    if detection_message:
        warnings.append(detection_message)
        response["detection_limits_note"] = detection_message
        if detection_pending:
            response["detection_limit_count"] = detection_pending["count"]
            response["detection_limit_columns"] = detection_pending["columns"]
        else:
            response["detection_limits"] = detection_summary
    if warnings:
        response["warnings"] = warnings
    logger.info("Join of the session table with %s: %s rows, %s columns", facts["filename"], len(joined), len(columns))
    return jsonify(response)

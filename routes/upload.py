"""File upload route."""

import datetime as _dt
import logging
import os

import pandas as pd
from flask import Blueprint, current_app, jsonify, request

from core.constants import (
    BYTES_PER_MB,
    CELL_COUNT_WARNING_LARGE,
    CELL_COUNT_WARNING_MODERATE,
    COLUMN_NAME_DISPLAY_LENGTH,
    ENFORCE_UPLOAD_LIMIT,
    FILE_SIZE_WARNING_MB,
    FILENAME_DISPLAY_LENGTH,
    HTTP_BAD_REQUEST,
    HTTP_INTERNAL_SERVER_ERROR,
    HTTP_TOO_MANY_REQUESTS,
    MAX_CELLS,
    MAX_FRAME_MB,
    MAX_UPLOAD_MB,
)
from core.helpers import (
    FrameTooLarge,
    allowed_file,
    clean_upload_name,
    describe_sheet,
    estimate_decoded_bytes,
    original_upload_name,
    parser_error_sentence,
    take_sheet,
    text_encoding_note,
    text_file_rows,
    upload_disk_name,
    zeros_in_front_columns,
    zeros_in_front_note,
)
from core.state import MemoryBudgetExceeded, admit_frame, get_session_id, get_session_storage, reserve_frame
from core.table_change import replaces_table
from core.worker import WorkerError, WorkerLimitUnavailable, read_table_isolated
from python_scripts.preprocessing.detection_limits import (
    PENDING_KEY,
    apply_detection_limits,
    describe,
    describe_pending,
    parse_rule,
    scan_detection_limits,
)
from python_scripts.preprocessing.holdout_rows import FILE_ROWS_KEY
from python_scripts.preprocessing.missing_codes import (
    blank_missing_codes,
    describe_first_row,
    describe_missing_codes,
    describe_number_codes,
    number_codes,
    text_in_first_row,
)
from python_scripts.reporting.bundle import sha256_file

bp = Blueprint("upload", __name__)
logger = logging.getLogger(__name__)


@bp.route("/upload", methods=["POST"])
@replaces_table
def upload_file():
    """Handle file upload and return column information."""
    logger.info(
        "Upload request received. Content-Type: %s, Files: %s", request.content_type, list(request.files.keys())
    )
    store = get_session_storage()
    encoding_note = None
    if "file" not in request.files:
        logger.warning("No 'file' key in request.files")
        return jsonify({"error": "The request has no file. Select a file and upload it again."}), HTTP_BAD_REQUEST
    file = request.files["file"]
    if file.filename == "":
        logger.warning("File filename is empty")
        return jsonify({"error": "No file is selected. Select a file and click Upload."}), HTTP_BAD_REQUEST
    logger.info("Processing file upload: %s", file.filename)
    if not allowed_file(file.filename):
        return jsonify(
            {"error": "DiGiTerra cannot read this file type. Use a .csv, .tsv, .txt, .xlsx, .xlsm, or .parquet file."}
        ), HTTP_BAD_REQUEST
    safe_filename_val = clean_upload_name(file.filename)
    stored_filename = upload_disk_name(file.filename)
    filepath = os.path.join(current_app.config["UPLOAD_FOLDER"], stored_filename)
    # A cleaning program can remove the folder while the application is open.
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    file.save(filepath)
    # The file on disk is read once into a DataFrame and never opened again, so it
    # is removed on every exit from this block. Left in place, uploads accumulate
    # until the disk is full.
    try:
        file_size_mb = os.path.getsize(filepath) / BYTES_PER_MB
        if ENFORCE_UPLOAD_LIMIT and MAX_UPLOAD_MB > 0 and file_size_mb > MAX_UPLOAD_MB:
            return jsonify(
                {"error": f"The file is larger than the limit of {MAX_UPLOAD_MB:.1f} MB. Upload a smaller file."}
            ), HTTP_BAD_REQUEST

        size_warning = (
            f"Large file detected ({file_size_mb:.1f} MB). Processing may take longer."
            if file_size_mb > FILE_SIZE_WARNING_MB
            else None
        )

        # The hash is taken from the bytes on disk before the file is removed, so
        # the run manifest can name the exact file that was modeled.
        encoding_note = text_encoding_note(filepath)
        file_bytes = os.path.getsize(filepath)
        file_sha256 = sha256_file(filepath)
        # The budget is checked against the decoded size from metadata before the
        # parse, so a file that cannot fit costs a directory read, not a parse.
        try:
            reserve_frame(get_session_id(), estimate_decoded_bytes(filepath))
        except MemoryBudgetExceeded as e:
            return jsonify({"error": str(e)}), HTTP_TOO_MANY_REQUESTS
        except Exception as e:  # unreadable container; the parser gives the specific message
            logger.debug("Decoded-size estimate unavailable for %s: %s", stored_filename, e)
        try:
            # Under the server profile this parse happens in a child process with a
            # memory limit, so a file that gets past the metadata check cannot take
            # the machine with it.
            data = read_table_isolated(filepath, max_cells=MAX_CELLS, max_frame_mb=MAX_FRAME_MB)
        except FrameTooLarge as e:
            return jsonify({"error": str(e)}), HTTP_BAD_REQUEST
        except WorkerLimitUnavailable as e:
            # Not the file's fault and not the caller's: this installation cannot
            # bound a parse, so it declines to run one. The operator has to move it.
            logger.error("Isolated parse unavailable on this platform: %s", e)
            return jsonify(
                {
                    "error": "DiGiTerra did not read the file. This installation cannot apply a "
                    "memory limit to the parse. Ask the operator to run the server profile on a "
                    "platform whose kernel applies RLIMIT_AS. Linux and the BSDs apply it."
                }
            ), HTTP_INTERNAL_SERVER_ERROR
        except WorkerError as e:
            logger.warning("Isolated parse refused %s: %s", stored_filename, e)
            return jsonify(
                {"error": f"DiGiTerra cannot read the file within the limits for one upload. {e}"}
            ), HTTP_BAD_REQUEST
        except pd.errors.EmptyDataError:
            return jsonify({"error": "The file is empty. Upload a file that contains data."}), HTTP_BAD_REQUEST
        except pd.errors.ParserError as e:
            logger.error("Parsing error: %s", e)
            return jsonify({"error": parser_error_sentence(e)}), HTTP_BAD_REQUEST
        except Exception as e:
            logger.error("Error reading file: %s", e, exc_info=True)
            return jsonify(
                {"error": "DiGiTerra cannot read the file. Save the file again from a spreadsheet program."}
            ), HTTP_BAD_REQUEST
        file_rows = text_file_rows(filepath, len(data))
    finally:
        try:
            os.remove(filepath)
        except OSError:
            logger.debug("Temporary upload already removed or unavailable: %s", filepath)

    sheet_name, other_sheets = take_sheet(data)
    sheet_note = describe_sheet(sheet_name, other_sheets)
    if data.empty:
        message = "The file has no data rows. Upload a file that contains data."
        return jsonify({"error": f"{message} {sheet_note}" if sheet_note else message}), HTTP_BAD_REQUEST

    if data.columns.duplicated().any():
        logger.warning("Duplicate column names detected in uploaded file. Renaming duplicates.")
        new_columns = []
        seen = {}
        for col in data.columns:
            if col in seen:
                seen[col] += 1
                new_columns.append(f"{col}.{seen[col]}")
            else:
                seen[col] = 0
                new_columns.append(col)
        data.columns = new_columns

    # Cells such as "#DIV/0!" or "--" in a column of numbers are read as blanks.
    data, missing_codes = blank_missing_codes(data)
    missing_codes_note = describe_missing_codes(missing_codes)

    # Cells such as "<0.5". The rule is chosen on Model Preprocessing, so the upload
    # counts the cells and leaves them as read. A request that sends the rule here,
    # as the guided page and scripts do, gets the replacement at upload.
    detection_pending = None
    sent_rule = (request.form.get("detectionLimitRule") or "").strip()
    if sent_rule:
        try:
            detection_rule = parse_rule(sent_rule)
        except ValueError as e:
            return jsonify({"error": str(e)}), HTTP_BAD_REQUEST
        data, detection_summary = apply_detection_limits(data, detection_rule)
        detection_message = describe(detection_summary)
    else:
        detection_pending = scan_detection_limits(data)
        detection_summary = {"rule": None, "columns": {}}
        detection_message = describe_pending(detection_pending) if detection_pending else None

    total_cells = len(data) * len(data.columns)
    if total_cells > CELL_COUNT_WARNING_LARGE:
        cell_warning = (
            f"Large dataset detected ({len(data):,} rows × {len(data.columns)} columns = {total_cells:,} cells). "
            "Processing may take longer."
        )
    elif total_cells > CELL_COUNT_WARNING_MODERATE:
        cell_warning = (
            f"Moderate dataset size ({len(data):,} rows × {len(data.columns)} columns = {total_cells:,} cells)."
        )
    else:
        cell_warning = None

    try:
        admit_frame(get_session_id(), data)
    except MemoryBudgetExceeded as e:
        return jsonify({"error": str(e)}), HTTP_TOO_MANY_REQUESTS
    store["original_file_name"] = original_upload_name(file.filename)
    store["data_fingerprint"] = {
        "filename": safe_filename_val,
        "sha256": file_sha256,
        "bytes": int(file_bytes),
        "rows": int(len(data)),
        "columns": int(len(data.columns)),
        "uploaded_at": _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat(),
    }
    store["detection_limits"] = detection_summary
    store["missing_codes"] = missing_codes
    if detection_pending:
        store[PENDING_KEY] = detection_pending
    else:
        store.pop(PENDING_KEY, None)
    # A new file invalidates the previous run's record.
    for stale in ("manifest_written", "past_values", "read_as_number"):
        store.pop(stale, None)
    # The row of the file for each table row, when blank lines of the file shift the rows.
    if file_rows is None:
        store.pop(FILE_ROWS_KEY, None)
    else:
        store[FILE_ROWS_KEY] = file_rows
    columns = data.columns.tolist()
    firstcol = columns[0][:COLUMN_NAME_DISPLAY_LENGTH]
    if len(columns[0]) > COLUMN_NAME_DISPLAY_LENGTH - 1:
        firstcol += "..."
    numcols = len(columns)
    lastcol = columns[-1][:COLUMN_NAME_DISPLAY_LENGTH]
    if len(columns[-1]) > COLUMN_NAME_DISPLAY_LENGTH - 1:
        lastcol += "..."
    # Display the sanitized name, not the raw browser name, so the response
    # never echoes markup from the client.
    filename_display = safe_filename_val[:FILENAME_DISPLAY_LENGTH]
    if len(safe_filename_val) > FILENAME_DISPLAY_LENGTH - 1:
        filename_display += "..."

    response_data = {
        "filename": filename_display,
        "columns": columns,
        "firstcol": firstcol,
        "numcols": numcols,
        "lastcol": lastcol,
        "rows": len(data),
        "total_cells": total_cells,
    }
    if sheet_name:
        response_data["sheet_name"] = sheet_name
    warnings = []
    if sheet_note:
        warnings.append(sheet_note)
        response_data["sheet_note"] = sheet_note
    if size_warning:
        warnings.append(size_warning)
    if cell_warning:
        warnings.append(cell_warning)
    if encoding_note:
        warnings.append(encoding_note)
    if missing_codes_note:
        warnings.append(missing_codes_note)
        response_data["missing_codes_note"] = missing_codes_note
    first_row_note = describe_first_row(text_in_first_row(data))
    if first_row_note:
        warnings.append(first_row_note)
        response_data["first_row_note"] = first_row_note
    codes_found = number_codes(data)
    if codes_found:
        response_data["number_codes"] = codes_found
        response_data["number_codes_note"] = (
            f"{describe_number_codes(codes_found)} Such a number often stands for a missing value."
        )
        warnings.append(f"{response_data['number_codes_note']} Model Preprocessing has a choice for it.")
    zeros_note = zeros_in_front_note(zeros_in_front_columns(data))
    if zeros_note:
        warnings.append(zeros_note)
        response_data["zeros_in_front_note"] = zeros_note
    if detection_message:
        warnings.append(detection_message)
        response_data["detection_limits_note"] = detection_message
        if detection_pending:
            response_data["detection_limit_count"] = detection_pending["count"]
            response_data["detection_limit_columns"] = detection_pending["columns"]
        else:
            response_data["detection_limits"] = detection_summary
    if warnings:
        response_data["warnings"] = warnings
        logger.info("Upload warnings for %s: %s", filename_display, "; ".join(warnings))
    return jsonify(response_data)

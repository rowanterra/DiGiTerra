"""Past-value columns for a forecast: add them to the uploaded table, or remove them."""

import logging

from flask import Blueprint, jsonify, request

from core import jobs
from core.constants import COLUMN_NAME_DISPLAY_LENGTH, HTTP_BAD_REQUEST, HTTP_CONFLICT, HTTP_TOO_MANY_REQUESTS
from core.state import MemoryBudgetExceeded, admit_frame, get_session_id, get_session_storage
from python_scripts.preprocessing.past_values import (
    STORE_KEY,
    PastValuesSpec,
    add_past_values,
    parse_steps,
    parse_time_step,
    remove_past_columns,
    time_keys,
)

bp = Blueprint("past_values", __name__)
logger = logging.getLogger(__name__)


def _column_name(value, columns) -> str | None:
    """A column given by name or by position (0 for the first column). None for an empty value."""
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ValueError(f"{value!r} does not name a column.")
    if isinstance(value, int):
        if not 0 <= value < len(columns):
            raise ValueError(f"Column number {value} is outside the table, which has {len(columns)} columns.")
        return str(columns[value])
    if str(value) in {str(c) for c in columns}:
        return str(value)
    raise ValueError(f"The table has no column '{value}'.")


def _table_facts(frame) -> dict:
    columns = [str(c) for c in frame.columns]
    return {
        "columns": columns,
        "numcols": len(columns),
        "firstcol": columns[0][:COLUMN_NAME_DISPLAY_LENGTH],
        "lastcol": columns[-1][:COLUMN_NAME_DISPLAY_LENGTH],
        "rows": int(len(frame)),
        "total_cells": int(len(frame) * len(columns)),
    }


@bp.route("/past-values", methods=["POST"])
def past_values():
    """Add past-value columns to the table of the session, or remove them with {"remove": true}.

    A second request starts from the columns of the file, so the result is that of the
    last request alone.
    """
    body = request.get_json(silent=True) or {}
    refusal = jobs.table_change_refusal(get_session_id())
    if refusal:
        return jsonify({"error": refusal}), HTTP_CONFLICT
    store = get_session_storage()
    if "data" not in store or store["data"] is None:
        return jsonify({"error": "No data uploaded. Upload a file first."}), HTTP_BAD_REQUEST
    earlier = store.get(STORE_KEY)
    base = remove_past_columns(store["data"], earlier)

    if body.get("remove"):
        try:
            admit_frame(get_session_id(), base)
        except MemoryBudgetExceeded as e:
            return jsonify({"error": str(e)}), HTTP_TOO_MANY_REQUESTS
        store.pop(STORE_KEY, None)
        return jsonify({**_table_facts(base), "past_values": None, "past_values_note": None})

    try:
        names = list(base.columns)
        chosen = body.get("columns")
        if not isinstance(chosen, (list, tuple)):
            chosen = [chosen] if chosen not in (None, "") else []
        typed_step, step_has_unit = parse_time_step(body.get("timeStep"))
        time_name = _column_name(body.get("timeColumn"), names) or ""
        spec = PastValuesSpec(
            time_column=_column_name(body.get("timeColumn"), names) or "",
            site_column=_column_name(body.get("siteColumn"), names),
            columns=[_column_name(c, names) for c in chosen],
            lags=parse_steps(body.get("stepsBack"), "Steps back"),
            windows=parse_steps(body.get("meanOver"), "Mean over"),
            step=typed_step,
        )
        if step_has_unit and time_keys(base[time_name], time_name)[1] != "datetime":
            raise ValueError(
                f"The time column '{time_name}' holds numbers. Enter the time between readings as a "
                "number in the units of that column, without s, min, h or d."
            )
        frame, summary = add_past_values(base, spec, stop_when_empty=True)
    except (ValueError, TypeError) as e:
        return jsonify({"error": str(e)}), HTTP_BAD_REQUEST
    try:
        admit_frame(get_session_id(), frame)
    except MemoryBudgetExceeded as e:
        return jsonify({"error": str(e)}), HTTP_TOO_MANY_REQUESTS
    store[STORE_KEY] = summary
    logger.info("Past-value columns added: %s", summary["new_columns"])
    return jsonify({**_table_facts(frame), "past_values": summary, "past_values_note": summary["note"]})

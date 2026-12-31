"""The uploaded table as a sheet: the type of each column, and the cells of one part of the table."""

import pandas as pd
from flask import Blueprint, jsonify, request

from core.constants import HTTP_BAD_REQUEST, HTTP_TOO_MANY_REQUESTS
from core.state import TABLE_ID_KEY, MemoryBudgetExceeded, admit_frame, get_session_id, get_session_storage
from core.table_change import names_columns_of_the_page, refusal_of_columns, replaces_table
from python_scripts.preprocessing.column_view import describe_columns, sheet_rows, table_of_the_file
from python_scripts.preprocessing.detection_limits import PENDING_KEY, describe_pending, scan_detection_limits
from python_scripts.preprocessing.past_values import STORE_KEY as PAST_VALUES_KEY
from python_scripts.preprocessing.read_as_number import STORE_KEY as NUMBER_KEY
from python_scripts.preprocessing.read_as_number import read_as_number

bp = Blueprint("table_view", __name__)

VIEW_KEY = "column_view"
MOST_ROWS = 200
MOST_COLUMNS = 100


def columns_of_the_table(store: dict) -> list[dict]:
    """The described columns of the table, kept until the table changes."""
    now = [store.get(TABLE_ID_KEY), len(store["data"].columns)]
    kept = store.get(VIEW_KEY)
    if not kept or kept["table"] != now:
        kept = {"table": now, "columns": describe_columns(store)}
        store[VIEW_KEY] = kept
    return kept["columns"]


@bp.route("/table-view")
def table_view():
    store = get_session_storage()
    if store.get("data") is None:
        return jsonify({"error": "Upload a file first."}), HTTP_BAD_REQUEST
    columns = [{k: v for k, v in c.items() if k != "mark"} for c in columns_of_the_table(store)]
    return jsonify({"rows": len(store["data"]), "columns": columns})


@bp.route("/table-view/cells")
def table_cells():
    store = get_session_storage()
    if store.get("data") is None:
        return jsonify({"error": "Upload a file first."}), HTTP_BAD_REQUEST
    try:
        row, rows, column, count = (int(request.args[k]) for k in ("row", "rows", "column", "columns"))
    except (KeyError, ValueError):
        return jsonify({"error": "The request states no part of the table."}), HTTP_BAD_REQUEST
    if row < 0 or column < 0 or not 0 < rows <= MOST_ROWS or not 0 < count <= MOST_COLUMNS:
        return jsonify({"error": "The request states a part outside the table."}), HTTP_BAD_REQUEST
    return jsonify(sheet_rows(store, columns_of_the_table(store), row, rows, column, count))


def _refusal(message: str):
    return jsonify({"error": message}), HTTP_BAD_REQUEST


def _store_table(store: dict, name, cells: pd.Series, record: dict) -> None:
    """The table of the file with new cells in one column. The rule for limits is chosen again."""
    df = table_of_the_file(store).copy(deep=False)
    df[name] = cells
    admit_frame(get_session_id(), df)
    store[NUMBER_KEY] = record
    pending = scan_detection_limits(df)
    store["detection_limits"] = {"rule": None, "columns": {}}
    if pending:
        store[PENDING_KEY] = pending
    else:
        store.pop(PENDING_KEY, None)


@bp.route("/column-type", methods=["POST"])
@replaces_table
@names_columns_of_the_page
def column_type():
    """Read a text column as numbers, or put the cells of the file back.

    The body has column (a position), and type, which is "number" or "file". With "check"
    the answer states what the reading would do, and the table does not change.
    """
    store = get_session_storage()
    if store.get("data") is None:
        return _refusal("Upload a file first.")
    body = request.get_json(silent=True) or {}
    index, chosen = body.get("column"), body.get("type")
    if refusal := refusal_of_columns("indicators", index, len(store["data"].columns)):
        return _refusal(refusal)
    if not isinstance(index, int) or isinstance(index, bool) or chosen not in ("number", "file"):
        return _refusal("The request names no column or no type.")
    if store.get(PAST_VALUES_KEY):
        return _refusal(
            "The table has past-value columns. Remove these columns on Data Exploration, then change the type."
        )
    name = store["data"].columns[index]
    record = dict(store.get(NUMBER_KEY) or {})
    if chosen == "number":
        column = table_of_the_file(store).iloc[:, index]
        cells, info = read_as_number(column)
        if not info["numbers"]:
            return _refusal(f"The column '{name}' has no numbers, and the type Number would leave each cell blank.")
        if body.get("check"):
            return jsonify(info)
        record[str(name)] = {**info, "source": [None if pd.isna(v) else v for v in column.tolist()]}
    else:
        earlier = record.pop(str(name), None)
        if earlier is None or len(earlier["source"]) != len(store["data"]):
            return _refusal(f"The cells of the column '{name}' cannot be put back. Upload the file again.")
        info = {}
        cells = pd.Series(earlier["source"], index=store["data"].index, dtype=object)
        if all(v is None or isinstance(v, (int, float)) for v in earlier["source"]):
            cells = cells.astype(float)
    try:
        _store_table(store, name, cells, record)
    except MemoryBudgetExceeded as error:
        return jsonify({"error": str(error)}), HTTP_TOO_MANY_REQUESTS
    pending = store.get(PENDING_KEY)
    return jsonify(
        {
            **info,
            "detection_limits_note": describe_pending(pending) if pending else "",
            "detection_limit_count": pending["count"] if pending else 0,
            "detection_limit_columns": pending["columns"] if pending else {},
        }
    )

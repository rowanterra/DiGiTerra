"""The sheet of Upload and View File: types, reasons, cells, and the type Number for a text column."""

import io
import uuid

import numpy as np
import pandas as pd
import pytest

from core import state
from core.flask_app import app  # noqa: F401
from python_scripts.preprocessing.column_view import describe_columns, sheet_rows
from python_scripts.preprocessing.read_as_number import apply_recorded, read_as_number, recorded_units
from scripts.score_bundle import score
from tests.unit.test_two_tabs import _file, _finish, _request, two_tabs  # noqa: F401

ROWS = 60


@pytest.fixture
def client(two_tabs):  # noqa: F811
    return two_tabs[0]


def _table():
    rng = np.random.default_rng(3)
    x = rng.normal(5, 1, ROWS).round(3)
    return pd.DataFrame(
        {
            "sample": [f"Site {i} inflow" for i in range(ROWS)],
            "day": pd.date_range("2024-01-01", periods=ROWS).strftime("%Y-%m-%d"),
            "rock": ["shale", "coal", "sand"] * 20,
            "mine": [i % 12 + 1 for i in range(ROWS)],
            "flow": [f"{v} gpm" if i % 4 == 0 else str(v) for i, v in enumerate(x)],
            "iron": ["<0.5" if i in (2, 9) else f"{v / 2:.3f}" for i, v in enumerate(x)],
            "temp": [-999 if i in (4, 7) else round(v * 3, 2) for i, v in enumerate(x)],
            "x": x,
            "y": (x * 2 + rng.normal(0, 0.1, ROWS)).round(3),
        }
    )


def _upload(client, frame=None):
    answer = client.post("/upload", **_file(_table() if frame is None else frame))
    assert answer.status_code == 200, answer.get_json()
    return {c["name"]: c for c in client.get("/table-view").get_json()["columns"]}


def test_each_column_has_a_type_and_an_unusual_one_has_a_reason(client):
    columns = _upload(client)
    assert {n: c["kind"] for n, c in columns.items()} == {
        "sample": "text", "day": "date", "rock": "category", "mine": "number", "flow": "category",
        "iron": "number", "temp": "number", "x": "number", "y": "number",
    }  # fmt: skip
    reasons = {n: c["reason"] for n, c in columns.items()}
    assert reasons["sample"] == "has a different value in almost every row"
    assert reasons["day"] == "has dates, such as 2024-01-01"
    assert reasons["mine"] == "has whole numbers 1 to 12, which may be codes"
    assert reasons["flow"].startswith("has numbers with other text, such as ")
    assert reasons["iron"] == "has 2 values below a detection limit, such as <0.5"
    assert reasons["temp"] == "has -999 in 2 rows, which may mean no value"
    assert reasons["rock"] is None and reasons["x"] is None and reasons["y"] is None
    assert columns["iron"]["first_row"] == 2 and columns["temp"]["first_row"] == 4


def test_a_row_of_units_and_a_blank_column_have_a_reason():
    frame = pd.DataFrame({"iron": ["mg/L", "1", "2", "3", "4.5"], "empty": [None] * 5, "same": [1.5] * 5})
    units, empty, same = describe_columns({"data": frame})
    assert units["reason"] == "has the text mg/L in the first row and numbers in the other rows"
    assert units["first_row"] == 0
    assert (empty["kind"], empty["reason"]) == ("blank", "has no values")
    assert same["reason"] == "has the same value in every filled row"


def test_the_cells_of_a_part_are_those_of_the_file(client):
    columns = _upload(client)
    part = client.get("/table-view/cells?row=2&rows=5&column=5&columns=3").get_json()
    assert [r[0] for r in part["cells"]][0] == "<0.5" and part["cells"][2][1] == "-999"
    assert [0, 0] in part["marks"] and [2, 1] in part["marks"] and len(part["marks"]) == 2
    # The last part is shorter than the request.
    assert len(client.get("/table-view/cells?row=55&rows=100&column=0&columns=50").get_json()["cells"]) == 5
    for bad in ("row=-1&rows=5&column=0&columns=1", "row=0&rows=5000&column=0&columns=1", "row=0"):
        assert client.get(f"/table-view/cells?{bad}").status_code == 400
    assert len(columns) == 9


def test_the_sheet_needs_a_table(client):
    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    for path in ("/table-view", "/table-view/cells?row=0&rows=1&column=0&columns=1"):
        assert client.get(path).status_code == 400
    assert client.post("/column-type", json={"column": 0, "type": "number"}).status_code == 400


def test_a_whole_number_has_no_decimal_point_and_a_long_cell_is_cut():
    store = {"data": pd.DataFrame({"a": [116.0, np.nan, 0.25], "b": ["t" * 900, "u", None]})}
    cells = sheet_rows(store, describe_columns(store), 0, 3, 0, 2)["cells"]
    assert [r[0] for r in cells] == ["116", "", "0.25"]
    assert len(cells[0][1]) == 200 and cells[2][1] == ""


# --- text to Number -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cells, numbers, blanks, unit",
    [
        (["1", "2.5", "3e2"], 3, 0, None),
        (["501 gpm", "7 GPM", "12"], 3, 0, "gpm"),
        (["1 mg", "2 kg", "3"], 1, 2, None),
        (["<0.5", "2", "dry"], 2, 1, None),
        (["mg/L", "2", "3", None], 2, 1, None),
        (["a", "b"], 0, 2, None),
    ],
)
def test_text_read_as_numbers(cells, numbers, blanks, unit):
    out, info = read_as_number(pd.Series(cells, dtype=object))
    assert (info["numbers"], info["blanks"], info["unit"]) == (numbers, blanks, unit)
    assert int(out.isna().sum()) == blanks + sum(c is None for c in cells)


def test_new_rows_are_read_with_the_unit_of_the_run():
    rows = pd.DataFrame({"flow": ["5 gpm", "6", "7 cfs"], "other": ["a", "b", "c"]})
    out = apply_recorded(rows, {"flow": "gpm", "absent": None})
    assert out["flow"].tolist()[:2] == [5.0, 6.0] and np.isnan(out["flow"].iloc[2])
    assert out["other"].tolist() == ["a", "b", "c"]
    assert apply_recorded(rows, None) is rows


def test_the_type_number_states_the_blanks_and_can_be_undone(client):
    frame = _table()
    frame.loc[[0, 5], "flow"] = "dry"
    _upload(client, frame)
    index = list(frame.columns).index("flow")
    before = client.get(f"/table-view/cells?row=0&rows=60&column={index}&columns=1").get_json()["cells"]
    checked = client.post("/column-type", json={"column": index, "type": "number", "check": True}).get_json()
    assert checked["blanks"] == 2 and checked["codes"] == ["dry"] and checked["unit"] == "gpm"
    assert client.get("/table-view").get_json()["columns"][index]["kind"] == "category"
    changed = client.post("/column-type", json={"column": index, "type": "number"})
    # The column iron still waits for a rule.
    assert changed.status_code == 200 and changed.get_json()["detection_limit_count"] == 2
    now = client.get("/table-view").get_json()["columns"][index]
    assert (now["kind"], now["read_as_number"], now["blanks_made"]) == ("number", True, 2)
    assert client.post("/column-type", json={"column": index, "type": "file"}).status_code == 200
    after = client.get(f"/table-view/cells?row=0&rows=60&column={index}&columns=1").get_json()["cells"]
    assert after == before


def test_a_refused_type_leaves_the_table(client):
    _upload(client)
    table = client.get("/table-view").get_json()
    none = client.post("/column-type", json={"column": 0, "type": "number"})
    assert none.status_code == 400 and "has no numbers" in none.get_json()["error"]
    for body in ({"column": 99, "type": "number"}, {"column": 0, "type": "x"}, {"column": True, "type": "file"}, {}):
        assert client.post("/column-type", json=body).status_code == 400
    assert client.post("/column-type", json={"column": 4, "type": "file"}).status_code == 400
    assert client.get("/table-view").get_json() == table


def test_a_model_of_a_converted_column_predicts_from_the_text(client, tmp_path):
    frame = _table()
    _upload(client, frame)
    names = list(frame.columns)
    assert client.post("/column-type", json={"column": names.index("flow"), "type": "number"}).status_code == 200
    chosen = {
        "indicators": [names.index("flow"), names.index("x")], "predictors": [names.index("y")],
        "outputType": "Numeric", "stratify": 7, "detectionLimitRule": "half",
    }  # fmt: skip
    answer = client.post("/preprocess", json=chosen)
    assert answer.status_code == 200, answer.get_json()
    result = _finish(client, client.post("/process", json=_request([4, 7], [8], "Ridge")))
    assert "error" not in result, result
    store = state.get_session_storage(client.get_cookie("digiterra_session").value)
    assert recorded_units(store) == {"flow": "gpm"}
    assert store["inference_config"]["read_as_number"] == {"flow": "gpm"}
    rows = frame.head(8).to_csv(index=False).encode()
    predicted = client.post(
        "/predict", data={"predictFile": (io.BytesIO(rows), "r.csv")}, content_type="multipart/form-data"
    )
    assert predicted.status_code == 200, predicted.get_json()
    # The exported model reads the text of new rows in the same way.
    bundle, new_rows = tmp_path / "m.zip", tmp_path / "r.csv"
    bundle.write_bytes(client.get("/export-bundle").data)
    new_rows.write_bytes(rows)
    scored = score(str(bundle), str(new_rows), trust_unsigned=True)
    assert len(scored) == 8 and scored.filter(like="redict").notna().all(axis=None)


def test_the_type_does_not_change_beside_past_value_columns(client):
    frame = _table()
    _upload(client, frame)
    past = {"timeColumn": "day", "columns": ["x"], "stepsBack": "1"}
    assert client.post("/past-values", json=past).status_code == 200, "the past-value columns were not made"
    answer = client.post("/column-type", json={"column": 4, "type": "number"})
    assert answer.status_code == 400 and "past-value columns" in answer.get_json()["error"]


@pytest.mark.parametrize("keep", ["matching", "all"])
def test_undo_after_a_join_puts_each_cell_in_its_row(client, keep):
    """With as many rows as before, the cells of other rows came back with no message (2026-12-29)."""
    frame = pd.DataFrame({"id": [f"S{i:02d}" for i in range(20)], "flow": [f"{i}.5 gpm" for i in range(20)]})
    frame["y"] = range(20)
    _upload(client, frame)
    assert client.post("/column-type", json={"column": 1, "type": "number"}).status_code == 200
    ids = [f"S{i:02d}" for i in range(2, 20)] + ["S05", "S05"]
    second = pd.DataFrame({"id": ids, "z": range(len(ids))}).to_csv(index=False).encode()
    for z in ("z", "z2"):
        form = {
            "file": (io.BytesIO(second), f"{z}.csv"),
            "firstColumns": '["id"]',
            "secondColumns": '["id"]',
            "keep": keep,
            "repeated": "all",
        }
        answer = client.post("/join/apply", data=form, content_type="multipart/form-data")
        assert answer.status_code == 200, answer.get_json()
    answer = client.post("/column-type", json={"column": 1, "type": "file"})
    assert answer.status_code == 200, answer.get_json()
    store = state.get_session_storage(client.get_cookie("digiterra_session").value)
    data = store["data"]
    assert len(data) > 20 and data["flow"].tolist() == [f"{int(s[1:])}.5 gpm" for s in data["id"]]


@pytest.mark.parametrize("as_number", [False, True])
def test_a_column_is_a_number_when_the_join_leaves_out_its_last_limit(client, as_number):
    """The column stayed text and was left out of the features (2026-12-29)."""
    frame = pd.DataFrame({"id": [f"S{i:02d}" for i in range(20)], "flow": ["<30", *(f"{i}.5" for i in range(1, 20))]})
    frame["y"] = range(20)
    if as_number:
        frame.loc[0, "flow"] = "broken"
    _upload(client, frame)
    if as_number:
        assert client.post("/column-type", json={"column": 1, "type": "number"}).status_code == 200
    second = pd.DataFrame({"id": frame["id"][1:], "z": range(19)}).to_csv(index=False).encode()
    form = {
        "file": (io.BytesIO(second), "z.csv"),
        "firstColumns": '["id"]',
        "secondColumns": '["id"]',
        "keep": "matching",
        "repeated": "stop",
    }
    answer = client.post("/join/apply", data=form, content_type="multipart/form-data")
    assert answer.status_code == 200, answer.get_json()
    if as_number:
        assert client.post("/column-type", json={"column": 1, "type": "file"}).status_code == 200
    column = client.get("/table-view").get_json()["columns"][1]
    assert column["kind"] == "number" and not column["reason"], column


def test_a_new_upload_starts_with_the_cells_of_its_file(client):
    _upload(client)
    client.post("/column-type", json={"column": 4, "type": "number"})
    assert not any(c["read_as_number"] for c in _upload(client).values())


def test_the_guided_page_is_told_which_columns_start_out_of_the_features(client):
    _upload(client)
    assert [c["name"] for c in client.get("/column-types").get_json()["columns"] if c["skipped"]] == ["sample", "day"]

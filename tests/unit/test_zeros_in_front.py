"""A column with a cell such as 007 stays text in each file that DiGiTerra reads.

The reader made the number 7 of the site ID 007, so 007 and 7 were one ID. The tests
read files for upload, for a join and for prediction, and they check that a model with
numbers in a column still reads 007 as 7.
"""

import io
import uuid

import numpy as np
import pandas as pd
import pytest

from core.flask_app import app
from core.helpers import read_table_bounded, zeros_in_front_columns
from core.state import get_session_storage
from python_scripts import config
from python_scripts.preprocessing.progress_tracker import get_result, remove_tracker
from tests.unit.test_pipelines import BASE


def _read(tmp_path, text, name="t.csv"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return read_table_bounded(str(path))


def test_a_cell_with_a_zero_in_front_keeps_the_column_as_text(tmp_path):
    frame = _read(tmp_path, "id,n\n007,1\n7,2\n010,3\n,4\n 0012 ,5\n")
    assert frame["id"].tolist()[:3] == ["007", "7", "010"] and frame["id"].iloc[4] == "0012"
    assert pd.isna(frame["id"].iloc[3]) and pd.api.types.is_string_dtype(frame["id"].dropna())
    assert pd.api.types.is_integer_dtype(frame["n"])
    assert zeros_in_front_columns(frame) == ["id"]


def test_ordinary_numbers_with_a_zero_stay_numbers(tmp_path):
    frame = _read(tmp_path, "a,b,c,d,e\n0,0.5,-0.25,10,0e0\n0.0,0.05,0,100,1e-3\n1,.5,+0.5,1000,5\n")
    assert all(pd.api.types.is_numeric_dtype(frame[c]) for c in frame.columns), frame.dtypes
    assert frame["b"].tolist() == [0.5, 0.05, 0.5] and frame["a"].tolist() == [0.0, 0.0, 1.0]
    assert zeros_in_front_columns(frame) == []


def test_dates_times_and_text_with_zeros_change_no_number_column(tmp_path):
    frame = _read(tmp_path, "day,clock,site,x\n01/02/2024,09:30,A01,1.5\n03/02/2024,10:00,B02,2.5\n")
    assert frame["x"].tolist() == [1.5, 2.5] and frame["site"].tolist() == ["A01", "B02"]
    assert zeros_in_front_columns(frame) == []


def test_a_decimal_comma_file_and_a_tab_file_keep_the_zeros(tmp_path):
    frame = _read(tmp_path, "id;v\n007;0,5\n12;1,25\n")
    assert frame["id"].tolist() == ["007", "12"] and frame["v"].tolist() == [0.5, 1.25]
    frame = _read(tmp_path, "id\tv\n007\t0.5\n12\t1.25\n", name="t.tsv")
    assert frame["id"].tolist() == ["007", "12"] and frame["v"].tolist() == [0.5, 1.25]


def test_blank_lines_and_quotes_keep_the_rows_in_step(tmp_path):
    frame = _read(tmp_path, 'id,n\n"007",1\n\n"08",2\n9,3\n')
    assert frame["id"].tolist() == ["007", "08", "9"] and frame["n"].tolist() == [1, 2, 3]


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _upload_text(client, text, name="sites.csv"):
    data = {"file": (io.BytesIO(text.encode()), name)}
    return client.post("/upload", data=data, content_type="multipart/form-data")


def test_the_upload_keeps_the_zeros_and_states_the_column(client):
    r = _upload_text(client, "site,ph\n007,6.5\n7,7.0\n010,7.5\n")
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert (
        "The column 'site' is in text format" in body["zeros_in_front_note"]
        and body["zeros_in_front_note"] in body["warnings"]
    )
    store = get_session_storage(client.get_cookie("digiterra_session").value)
    assert store["data"]["site"].tolist() == ["007", "7", "010"]
    plain = _upload_text(client, "site,ph\n7,6.5\n8,0.5\n10,0\n").get_json()
    assert "zeros_in_front_note" not in plain


def test_a_join_matches_007_with_007_and_not_with_7(client):
    assert _upload_text(client, "site,ph\n007,6.5\n7,7.0\n010,7.5\n").status_code == 200
    second = "site,elev\n007,310\n7,455\n10,90\n"
    data = {
        "file": (io.BytesIO(second.encode()), "second.csv"),
        "firstColumns": '["site"]',
        "secondColumns": '["site"]',
    }
    r = client.post("/join/apply", data=data, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    table = get_session_storage(client.get_cookie("digiterra_session").value)["data"]
    assert table["site"].tolist() == ["007", "7", "010"]
    assert table["elev"].tolist()[:2] == [310, 455] and pd.isna(table["elev"].iloc[2])
    lines = client.get(f"/download/{r.get_json()['table_file']}").data.decode().splitlines()
    assert [line.split(",")[0] for line in lines[1:]] == ["007", "7", "010"]


def _train(sid, frame, indicators, predictors, model, **extra):
    from python_scripts.app_model_training import run_model_training

    store = get_session_storage(sid)
    store.clear()
    store["data"] = frame
    payload = dict(BASE, indicators=indicators, predictors=predictors, models=model)
    payload.update(extra)
    token = config.set_session_scope(sid)
    try:
        run_model_training(sid, payload, sid, lambda s: get_session_storage(s))
        result = get_result(sid)
    finally:
        config.reset_session_scope(token)
    remove_tracker(sid)
    assert result is not None and "error" not in result, result
    return store


def _predict(client, text):
    return client.post("/predict", data={"predictFile": (io.BytesIO(text.encode()), "new.csv")})


def _predictions(client, r):
    assert r.status_code == 200, r.get_json()
    rows = pd.read_csv(io.BytesIO(client.get("/download/predictions.csv").data))
    return rows[[c for c in rows.columns if c.startswith("Predicted_")][0]].to_numpy()


def test_a_model_with_numbers_in_a_column_reads_007_as_7_in_a_prediction_file(client):
    # The model has the column as numbers, as each model of an earlier version has.
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"code": rng.integers(1, 30, size=120).astype(float), "x": rng.normal(size=120)})
    frame["y"] = frame["code"] + 10.0 * frame["x"] + rng.normal(scale=0.1, size=120)
    sid = client.get_cookie("digiterra_session").value
    _train(sid, frame, [0, 1], [2], "Linear", scaler="none")
    with_zeros = _predictions(client, _predict(client, "code,x\n007,0.5\n012,-1\n25,0\n"))
    as_numbers = _predictions(client, _predict(client, "code,x\n7,0.5\n12,-1\n25,0\n"))
    assert np.allclose(with_zeros, as_numbers) and with_zeros[0] == pytest.approx(12.0, abs=0.5)
    # Text that is no number is still named.
    refused = _predict(client, "code,x\n007,0.5\nA12,-1\n")
    assert refused.status_code == 400 and "text where the model expects numbers" in refused.get_json()["error"]


def test_a_model_with_the_id_as_a_category_gives_one_prediction_for_one_id(client):
    rng = np.random.default_rng(1)
    ids = ["007", "012", "123", "456"]
    site = rng.choice(ids, size=160)
    level = pd.Series(site).map({"007": 1.0, "012": 5.0, "123": 9.0, "456": 13.0}).to_numpy()
    frame = pd.DataFrame({"site": site, "x": rng.normal(size=160)})
    frame["y"] = level + 0.5 * frame["x"] + rng.normal(scale=0.05, size=160)
    sid = client.get_cookie("digiterra_session").value
    _train(
        sid,
        frame,
        [0, 1],
        [2],
        "RF",
        scaler="none",
        hyperparameters={"n_estimators": 30},
        useTransformer="Yes",
        transformerCols=[0],
    )
    mixed = _predictions(client, _predict(client, "site,x\n007,0\n123,0\n456,0\n"))
    assert mixed[0] < mixed[1] < mixed[2], mixed
    # A file with no zero in front has numbers in the column. 123 and 456 are still those sites.
    plain = _predictions(client, _predict(client, "site,x\n123,0\n456,0\n"))
    assert np.allclose(plain, mixed[1:])


def test_the_code_of_a_run_reads_the_id_column_as_text(client):
    from python_scripts.reporting.run_code import build_run_code
    from tests.unit.test_join_tables import _train_on

    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"site": rng.choice(["007", "012", "123"], size=120), "x": rng.normal(size=120)})
    frame["y"] = 2.0 * frame["x"] + rng.normal(scale=0.5, size=120)
    assert _upload_text(client, frame.to_csv(index=False)).status_code == 200
    _train_on(client, [1], 2)
    store = get_session_storage(client.get_cookie("digiterra_session").value)
    assert store["data"]["site"].iloc[0] in {"007", "012", "123"}
    answer = build_run_code(store)
    assert answer["available"], answer["reasons"]
    assert "dtype={'site': str}" in answer["code"] or 'dtype={"site": str}' in answer["code"], answer["code"][:600]


ID_CELLS = ["007", "7", "010", "10", "0010", "123", "00"]


def _train_with_site_ids(client):
    """Random Forest with the site ID as a category. The IDs read as numbers, and 007 and 7 are two sites."""
    rng = np.random.default_rng(5)
    site = rng.choice(ID_CELLS, size=280)
    level = pd.Series(site).map({cell: 4.0 * i for i, cell in enumerate(ID_CELLS)}).to_numpy()
    frame = pd.DataFrame({"site": site, "x": rng.normal(size=280)})
    frame["y"] = level + 0.5 * frame["x"] + rng.normal(scale=0.05, size=280)
    assert _upload_text(client, frame.to_csv(index=False)).status_code == 200
    sid = client.get_cookie("digiterra_session").value
    table = get_session_storage(sid)["data"]
    assert table["site"].iloc[0] in ID_CELLS
    _train(
        sid,
        table,
        [0, 1],
        [2],
        "RF",
        scaler="none",
        hyperparameters={"n_estimators": 30},
        useTransformer="Yes",
        transformerCols=[0],
    )
    return sid


WITH_ZEROS = "site,x\n007,0\n7,0\n010,0\n10,0\n123,0\n00,0\n"
PLAIN = "site,x\n7,0\n10,0\n123,0\n"


@pytest.mark.parametrize("query", ["", "?share=1"])
def test_a_reopened_model_with_site_ids_as_a_category_predicts_as_before(client, monkeypatch, query):
    import uuid

    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    _train_with_site_ids(client)
    before = _predictions(client, _predict(client, WITH_ZEROS))
    plain_before = _predictions(client, _predict(client, PLAIN))
    assert len(set(np.round(before, 1))) == 6 and np.allclose(plain_before, before[[1, 3, 4]])
    exported = client.get(f"/export-bundle{query}")
    assert exported.status_code == 200, exported.get_json()
    from python_scripts.reporting.bundle import read_manifest

    record = {r["name"]: r for r in read_manifest(io.BytesIO(exported.data))["inputs"]}
    assert record["site"]["kind"] == "category" and "007" in record["site"]["levels"]

    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    opened = client.post("/import-bundle", data={"bundle": (io.BytesIO(exported.data), "model.zip")})
    assert opened.status_code == 200, opened.get_json()
    assert np.allclose(_predictions(client, _predict(client, WITH_ZEROS)), before)
    assert np.allclose(_predictions(client, _predict(client, PLAIN)), plain_before)
    # A site that the model has not seen is predicted and marked, with letters or with digits.
    for text in ("site,x\nA12,0\n", "site,x\n999,0\n"):
        unseen = _predict(client, text)
        assert unseen.status_code == 200, unseen.get_json()

    # A file written before the record named such a column a category has the kind number.
    store = get_session_storage(client.get_cookie("digiterra_session").value)
    store["input_kinds"] = {"site": "number", "x": "number"}
    assert np.allclose(_predictions(client, _predict(client, WITH_ZEROS)), before)
    assert np.allclose(_predictions(client, _predict(client, PLAIN)), plain_before)

    # The row of What If is predicted from the reopened model too.
    page = client.get("/what-if")
    assert page.status_code == 200, page.get_json()
    row = client.post("/what-if", json={"values": {"site": "007", "x": 0}})
    assert row.status_code == 200, row.get_json()

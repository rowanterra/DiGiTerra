"""What If on the Inference page: the prediction of one typed row.

The route /what-if predicts a row that the user sets with sliders. Each test trains
through run_model_training, as the app does, and compares the answer of the route
with the prediction of a file that has the same row (/predict). The two go through
the same steps, so the values are equal.
"""

import io
import uuid
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.state import get_session_storage
from python_scripts import config
from python_scripts.preprocessing.progress_tracker import get_result, remove_tracker
from python_scripts.reporting.bundle import sha256_file
from python_scripts.what_if import CURVE_POINTS, SLIDER_MARGIN
from tests.unit.test_pipelines import BASE

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"


@pytest.fixture
def client(monkeypatch):
    from app import app

    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    app.config["TESTING"] = True
    return app.test_client()


_SESSIONS: dict = {}


def _train(key: str, file: str, indicators, predictors, model: str, frame=None, **extra) -> str:
    """Train once per key and return the session id. A run takes several seconds."""
    if key in _SESSIONS:
        return _SESSIONS[key]
    from python_scripts.app_model_training import run_model_training

    sid = uuid.uuid4().hex
    store = get_session_storage(sid)
    store.clear()
    path = EXAMPLES / file
    df = frame if frame is not None else pd.read_csv(path)
    store["data"] = df.reset_index(drop=True)
    store["data_fingerprint"] = {
        "filename": file,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "rows": len(df),
        "columns": len(df.columns),
        "uploaded_at": "2026-12-23T00:00:00+00:00",
    }
    payload = dict(BASE, indicators=list(indicators), predictors=list(predictors), models=model, seedValue=7)
    payload.update(extra)
    token = config.set_session_scope(sid)
    try:
        run_model_training(sid, payload, sid, lambda s: get_session_storage(s))
        result = get_result(sid)
    finally:
        config.reset_session_scope(token)
    remove_tracker(sid)
    assert result is not None and "error" not in result, result
    _SESSIONS[key] = sid
    return sid


def _diabetes(client, model="Linear", key=None, **extra) -> str:
    sid = _train(key or f"diabetes-{model}", "diabetes.csv", range(10), [10], model, **extra)
    client.set_cookie("digiterra_session", sid)
    return sid


def _penguins(client, model="RF_classifier") -> str:
    frame = pd.read_csv(EXAMPLES / "penguins.csv").dropna()
    sid = _train(
        f"penguins-{model}",
        "penguins.csv",
        [1, 2, 3, 4, 5, 6],
        [0],
        model,
        frame=frame,
        useTransformer="Yes",
        transformerCols=[1, 6],
    )
    client.set_cookie("digiterra_session", sid)
    return sid


def _fields(client) -> dict:
    r = client.get("/what-if")
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def _start(fields: dict) -> dict:
    return {f["name"]: f["start"] for f in fields["inputs"]}


def _ask(client, values: dict, curve=None) -> dict:
    r = client.post("/what-if", json={"values": values, "curve": curve})
    assert r.status_code == 200, r.get_json()
    return r.get_json()


def _file_prediction(client, values: dict) -> pd.DataFrame:
    """Predict a file with the one row and return the rows of the predictions file."""
    data = pd.DataFrame([values]).to_csv(index=False).encode()
    r = client.post("/predict", data={"predictFile": (io.BytesIO(data), "one_row.csv")})
    assert r.status_code == 200, r.get_json()
    name = r.get_json()["results_file"]
    r = client.get(f"/download/{name}")
    assert r.status_code == 200
    return pd.read_csv(io.BytesIO(r.data))


def _session_files(sid: str) -> dict:
    token = config.set_session_scope(sid)
    try:
        folder = Path(config.VIS_DIR.current())
    finally:
        config.reset_session_scope(token)
    return {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}


def test_fields_state_the_range_of_the_file_and_start_at_the_median(client):
    _diabetes(client)
    fields = _fields(client)
    table = pd.read_csv(EXAMPLES / "diabetes.csv")
    assert fields["available"] and fields["problem_type"] == "regression"
    assert fields["targets"] == [table.columns[10]]
    assert [f["name"] for f in fields["inputs"]] == list(table.columns[:10])
    assert fields["start_from"] == "median" and fields["table_rows"] == len(table)
    assert fields["first_file_row"] == 2 and fields["last_file_row"] == len(table) + 1
    for field in fields["inputs"]:
        column = table[field["name"]]
        assert field["kind"] == "number"
        assert field["min"] == pytest.approx(column.min()) and field["max"] == pytest.approx(column.max())
        assert field["start"] == pytest.approx(column.median())
        span = column.max() - column.min()
        assert field["slider_min"] == pytest.approx(column.min() - SLIDER_MARGIN * span)
        assert field["slider_max"] == pytest.approx(column.max() + SLIDER_MARGIN * span)
        assert field["step"] > 0


def test_a_column_of_whole_numbers_gets_a_slider_step_of_one(client):
    _penguins(client)
    by_name = {f["name"]: f for f in _fields(client)["inputs"]}
    assert by_name["flipper_length_mm"]["integer"] and by_name["flipper_length_mm"]["step"] == 1
    assert not by_name["bill_length_mm"]["integer"] and by_name["bill_length_mm"]["step"] < 1


@pytest.mark.parametrize(
    "model, extra",
    [
        ("Linear", {}),
        ("RF", {}),
        ("Linear", {"scaler": "minmax"}),
        ("Linear", {"scaler": "none"}),
        ("Ridge", {"targetTransform": "log"}),
    ],
)
def test_the_typed_row_gets_the_prediction_of_a_file_with_that_row(client, model, extra):
    key = f"diabetes-{model}-{sorted(extra.items())}"
    _diabetes(client, model, key=key, **extra)
    fields = _fields(client)
    values = _start(fields)
    values[fields["inputs"][2]["name"]] = fields["inputs"][2]["max"]
    answer = _ask(client, values)
    rows = _file_prediction(client, values)
    column = answer["outputs"][0]["column"]
    assert answer["outputs"][0]["value"] == pytest.approx(rows[column].iloc[0], rel=1e-12)
    if "lower_90" in rows.columns:
        assert answer["outputs"][0]["lower"] == pytest.approx(rows["lower_90"].iloc[0], rel=1e-12)
        assert answer["outputs"][0]["upper"] == pytest.approx(rows["upper_90"].iloc[0], rel=1e-12)
    else:
        assert "lower" not in answer["outputs"][0]
    assert answer["novel_row"] == bool(rows["novel_row"].iloc[0])


def test_a_classifier_row_gets_the_class_and_the_probabilities_of_the_file(client):
    _penguins(client)
    fields = _fields(client)
    kinds = {f["name"]: f["kind"] for f in fields["inputs"]}
    assert kinds["island"] == "category" and kinds["sex"] == "category"
    island = next(f for f in fields["inputs"] if f["name"] == "island")
    assert island["levels"] == ["Biscoe", "Dream", "Torgersen"] and island["start"] == "Biscoe"
    values = _start(fields)
    values.update(island="Dream", bill_length_mm=48.5, sex="Female")
    answer = _ask(client, values)
    rows = _file_prediction(client, values)
    output = answer["outputs"][0]
    assert output["value"] == rows["Predicted_species"].iloc[0]
    assert {p["label"] for p in output["probabilities"]} == {"Adelie", "Chinstrap", "Gentoo"}
    for p in output["probabilities"]:
        assert p["value"] == pytest.approx(rows[f"probability_{p['label']}"].iloc[0], abs=1e-12)
    assert sum(p["value"] for p in output["probabilities"]) == pytest.approx(1.0)


def test_a_change_of_one_value_changes_the_prediction_of_a_linear_model_by_its_slope(client):
    _diabetes(client)
    fields = _fields(client)
    values = _start(fields)
    name = fields["inputs"][2]["name"]
    first = _ask(client, values)["outputs"][0]["value"]
    values[name] += 1.0
    second = _ask(client, values)["outputs"][0]["value"]
    values[name] += 1.0
    third = _ask(client, values)["outputs"][0]["value"]
    assert second != first
    assert third - second == pytest.approx(second - first, rel=1e-9)


def test_a_value_outside_the_range_of_the_file_is_marked(client):
    _diabetes(client)
    fields = _fields(client)
    values = _start(fields)
    assert _ask(client, values)["outside"] == []
    low, high = fields["inputs"][0], fields["inputs"][3]
    values[low["name"]] = low["min"] - 0.5
    values[high["name"]] = high["max"] + 0.5
    assert _ask(client, values)["outside"] == [low["name"], high["name"]]
    # A value at the end of the range is inside the range.
    values[low["name"]], values[high["name"]] = low["min"], high["max"]
    assert _ask(client, values)["outside"] == []


def test_a_row_far_from_the_training_rows_is_marked_by_the_novelty_detector(client):
    _diabetes(client)
    fields = _fields(client)
    assert _ask(client, _start(fields))["novel_row"] is False
    far = {f["name"]: f["max"] + 20 * (f["max"] - f["min"]) for f in fields["inputs"]}
    answer = _ask(client, far)
    assert answer["novel_row"] is True and len(answer["outside"]) == len(fields["inputs"])


def test_the_curve_has_the_prediction_of_each_value_of_one_column(client):
    _diabetes(client, "RF")
    fields = _fields(client)
    field = fields["inputs"][2]
    values = _start(fields)
    answer = _ask(client, values, curve=field["name"])
    curve = answer["curve"]
    assert curve["column"] == field["name"] and curve["range"] == [field["min"], field["max"]]
    xs = curve["x"]
    assert xs[0] == pytest.approx(field["slider_min"]) and xs[-1] == pytest.approx(field["slider_max"])
    assert len(xs) <= CURVE_POINTS and xs == sorted(xs)
    ys = curve["outputs"][0]["values"]
    assert len(ys) == len(xs) and len(curve["outputs"][0]["lower"]) == len(xs)
    for index in (0, len(xs) // 2, len(xs) - 1):
        values[field["name"]] = xs[index]
        assert _ask(client, values)["outputs"][0]["value"] == pytest.approx(ys[index], rel=1e-12)
    # A column that the model does not have gets a sentence, not an answer without a curve.
    r = client.post("/what-if", json={"values": values, "curve": "no such column"})
    assert r.status_code == 400 and "no number column 'no such column'" in r.get_json()["error"]


def test_the_curve_of_a_classifier_has_the_probability_of_each_class(client):
    _penguins(client)
    fields = _fields(client)
    answer = _ask(client, _start(fields), curve="bill_length_mm")
    lines = answer["curve"]["outputs"][0]["probabilities"]
    assert {p["label"] for p in lines} == {"Adelie", "Chinstrap", "Gentoo"}
    totals = np.sum([p["values"] for p in lines], axis=0)
    assert np.allclose(totals, 1.0)
    assert len(answer["curve"]["outputs"][0]["values"]) == len(answer["curve"]["x"])


def test_a_typed_row_writes_no_file_and_keeps_the_predictions_file(client):
    sid = _diabetes(client)
    fields = _fields(client)
    _file_prediction(client, _start(fields))
    before = _session_files(sid)
    values = _start(fields)
    values[fields["inputs"][1]["name"]] = fields["inputs"][1]["max"]
    _ask(client, values, curve=fields["inputs"][1]["name"])
    client.get("/what-if?row=3")
    assert _session_files(sid) == before


def test_a_file_row_gives_its_values_and_its_measured_target(client):
    _diabetes(client)
    table = pd.read_csv(EXAMPLES / "diabetes.csv")
    r = client.get("/what-if?row=5")
    assert r.status_code == 200, r.get_json()
    row = r.get_json()["row"]
    expected = table.iloc[3]
    assert row["file_row"] == 5 and row["blank_columns"] == []
    for name in table.columns[:10]:
        assert row["values"][name] == pytest.approx(expected[name])
    assert row["measured"] == [{"name": table.columns[10], "value": pytest.approx(expected.iloc[10])}]
    for bad in (1, len(table) + 2):
        r = client.get(f"/what-if?row={bad}")
        assert r.status_code == 400 and f"Row {bad} is not in the table" in r.get_json()["error"]
    assert client.get("/what-if?row=two").status_code == 400


@pytest.mark.parametrize(
    "change, text",
    [
        (lambda v, n: v.pop(n), "has no value"),
        (lambda v, n: v.update({n: ""}), "has no value"),
        (lambda v, n: v.update({n: "high"}), "is not a number"),
        (lambda v, n: v.update({n: "nan"}), "is not a number"),
        (lambda v, n: v.update({n: "inf"}), "is not a number"),
        (lambda v, n: v.update({n: True}), "is not a number"),
        (lambda v, n: v.update({n: 1e305}), "too large"),
    ],
)
def test_a_value_that_is_not_a_finite_number_is_refused_with_the_column_name(client, change, text):
    _diabetes(client)
    fields = _fields(client)
    values = _start(fields)
    name = fields["inputs"][4]["name"]
    change(values, name)
    r = client.post("/what-if", json={"values": values})
    assert r.status_code == 400
    assert text in r.get_json()["error"] and f"'{name}'" in r.get_json()["error"]


def test_a_request_without_values_and_a_session_without_a_model_get_a_message(client):
    _diabetes(client)
    assert client.post("/what-if", json={}).status_code == 400
    assert client.post("/what-if", data="not json").status_code == 400
    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    answer = client.get("/what-if").get_json()
    assert answer["available"] is False and "no model" in answer["reason"]
    r = client.post("/what-if", json={"values": {"a": 1}})
    assert r.status_code == 400 and "no model" in r.get_json()["error"]


def test_a_run_that_removed_rows_with_zero_refuses_a_row_with_zero(client):
    _diabetes(client, key="diabetes-zero", dropZero="indicator", zeroHandle="drop")
    fields = _fields(client)
    values = _start(fields)
    assert client.post("/what-if", json={"values": values}).status_code == 200
    values[fields["inputs"][0]["name"]] = 0
    r = client.post("/what-if", json={"values": values})
    assert r.status_code == 400 and "remove this row" in r.get_json()["error"]


def test_a_cluster_model_with_a_prediction_step_assigns_the_row(client):
    sid = _train("iris-kmeans", "iris_clustering.csv", [0, 1, 2, 3], [], "kmeans", hyperparameters={"n_clusters": 3})
    client.set_cookie("digiterra_session", sid)
    fields = _fields(client)
    assert fields["available"] and fields["problem_type"] == "cluster"
    values = _start(fields)
    answer = _ask(client, values, curve=fields["inputs"][0]["name"])
    rows = _file_prediction(client, values)
    assert answer["outputs"][0]["column"] == "Predicted_Cluster"
    assert answer["outputs"][0]["value"] == str(rows["Predicted_Cluster"].iloc[0])
    assert len(answer["curve"]["outputs"][0]["values"]) == len(answer["curve"]["x"])


def test_a_cluster_model_without_a_prediction_step_takes_no_row(client):
    sid = _train("iris-dbscan", "iris_clustering.csv", [0, 1, 2, 3], [], "dbscan")
    client.set_cookie("digiterra_session", sid)
    fields = _fields(client)
    if fields["available"]:
        pytest.skip("this DBSCAN model has a prediction step")
    assert fields["reason"]
    r = client.post("/what-if", json={"values": {}})
    assert r.status_code == 400 and r.get_json()["error"] == fields["reason"]


def test_a_model_with_two_targets_gets_two_predictions(client):
    sid = _train("linnerud", "linnerud.csv", [0, 1, 2], [3, 4], "Linear")
    client.set_cookie("digiterra_session", sid)
    fields = _fields(client)
    values = _start(fields)
    answer = _ask(client, values, curve=fields["inputs"][0]["name"])
    rows = _file_prediction(client, values)
    assert len(answer["outputs"]) == 2 and len(answer["curve"]["outputs"]) == 2
    for output in answer["outputs"]:
        assert output["value"] == pytest.approx(rows[output["column"]].iloc[0], rel=1e-12)


def test_a_model_from_a_file_starts_at_the_middle_of_each_range_and_has_no_file_rows(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_BUNDLE_KEY", "what-if-key")
    _diabetes(client, key="diabetes-shared")
    own = _fields(client)
    values = {f["name"]: (f["min"] + f["max"]) / 2 for f in own["inputs"]}
    own_answer = _ask(client, values)
    r = client.get("/export-bundle?share=1")
    assert r.status_code == 200, r.get_json()
    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    r = client.post("/import-bundle", data={"bundle": (io.BytesIO(r.data), "model.zip")})
    assert r.status_code == 200, r.get_json()

    fields = _fields(client)
    assert fields["available"] and fields["start_from"] == "middle" and fields["table_rows"] == 0
    for mine, theirs in zip(fields["inputs"], own["inputs"], strict=True):
        assert mine["min"] == theirs["min"] and mine["max"] == theirs["max"]
        assert mine["start"] == pytest.approx((mine["min"] + mine["max"]) / 2)
    answer = _ask(client, _start(fields), curve=fields["inputs"][0]["name"])
    assert answer["outputs"][0]["value"] == pytest.approx(own_answer["outputs"][0]["value"], rel=1e-12)
    assert answer["curve"]["x"]
    r = client.get("/what-if?row=5")
    assert r.status_code == 400 and "came from a file" in r.get_json()["error"]


# --- Audit of 2026-12-24: the table of a later upload, and a category the model never saw ---


def _through_the_routes(client, frame, features, target, name="a.csv", **extra):
    """Upload and train through the routes, as the page does. Returns the session's client."""
    from tests.unit.test_past_values import _train as train_by_route
    from tests.unit.test_past_values import _upload

    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    assert _upload(client, frame, name).status_code == 200
    train_by_route(client, list(frame.columns), features, target, **extra)
    return client


def _two_columns(seed=0, n=200):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"x": rng.normal(20, 4, n).round(3), "v": rng.normal(size=n).round(3)})
    frame["y"] = (2 * frame["x"] + frame["v"]).round(3)
    return frame


def test_a_table_uploaded_after_the_run_is_not_read_as_the_model_development_file(client):
    from tests.unit.test_past_values import _upload

    first = _two_columns()
    _through_the_routes(client, first, ["x", "v"], "y")
    before = _fields(client)
    assert before["start_from"] == "median" and before["table_rows"] == len(first)
    assert before["inputs"][0]["start"] == pytest.approx(first["x"].median())

    later = first.copy()
    later["x"] = later["x"] * 1000 + 5
    later["y"] = -1.0
    assert _upload(client, later, "b.csv").status_code == 200

    fields = _fields(client)
    assert fields["available"]
    assert fields["start_from"] == "middle_table_changed" and fields["table_rows"] == 0
    x = fields["inputs"][0]
    assert x["min"] == pytest.approx(first["x"].min()) and x["max"] == pytest.approx(first["x"].max())
    assert x["start"] == pytest.approx((x["min"] + x["max"]) / 2)
    r = client.get("/what-if?row=5")
    assert r.status_code == 400 and "changed since the run" in r.get_json()["error"]
    assert _ask(client, _start(fields))["outside"] == []


def test_a_table_that_lost_a_feature_column_after_the_run_gives_no_medians(client):
    sid = _diabetes(client, key="diabetes-lost-column")
    store = get_session_storage(sid)
    kept = store["data"]
    try:
        store["data"] = kept.drop(columns=[kept.columns[3]])
        fields = _fields(client)
        assert fields["start_from"] == "middle_table_changed" and fields["table_rows"] == 0
        for field in fields["inputs"]:
            assert field["start"] == pytest.approx((field["min"] + field["max"]) / 2)
    finally:
        store["data"] = kept
    assert _fields(client)["start_from"] == "median"


def _zones(n=300):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"zone": rng.choice([1, 2, 5], n), "v": rng.normal(size=n).round(3)})
    frame["y"] = (frame["v"] + frame["zone"] * 3).round(3)
    return frame


def test_a_number_column_encoded_as_categories_is_a_list_and_an_unseen_code_gets_a_warning(client):
    frame = _zones()
    _through_the_routes(client, frame, ["zone", "v"], "y", useTransformer="Yes", transformerCols=[0])
    fields = _fields(client)
    zone = next(f for f in fields["inputs"] if f["name"] == "zone")
    assert zone["kind"] == "category" and zone["levels"] == ["1", "2", "5"]
    assert zone["start"] == str(frame["zone"].mode().iloc[0])

    seen = _ask(client, {"zone": "2", "v": 0})
    assert seen["unseen_categories"] == [] and seen["outside"] == []
    rows = _file_prediction(client, {"zone": 2, "v": 0})
    assert seen["outputs"][0]["value"] == pytest.approx(rows["Predicted_y"].iloc[0], rel=1e-12)
    for code in (3, 4, 1.5):
        answer = _ask(client, {"zone": code, "v": 0})
        assert answer["unseen_categories"] == ["zone"], code
        assert answer["outside"] == []


def test_a_prediction_file_with_an_unseen_category_gets_a_note_and_a_column(client):
    _through_the_routes(client, _zones(), ["zone", "v"], "y", useTransformer="Yes", transformerCols=[0])
    new = pd.DataFrame({"zone": [1, 3, 5, 4], "v": [0, 0, 0, 0]})
    r = client.post("/predict", data={"predictFile": (io.BytesIO(new.to_csv(index=False).encode()), "n.csv")})
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    notes = " ".join(body["prediction_notes"])
    assert "2 rows have a category that the training rows do not have" in notes and "zone" in notes
    rows = pd.read_csv(io.BytesIO(client.get(f"/download/{body['results_file']}").data))
    assert rows["unseen_category_columns"].fillna("").tolist() == ["", "zone", "", "zone"]

    known = pd.DataFrame({"zone": [1, 2, 5], "v": [0, 0, 0]})
    r = client.post("/predict", data={"predictFile": (io.BytesIO(known.to_csv(index=False).encode()), "k.csv")})
    body = r.get_json()
    assert not any("category" in note for note in body["prediction_notes"])
    rows = pd.read_csv(io.BytesIO(client.get(f"/download/{body['results_file']}").data))
    assert "unseen_category_columns" not in rows.columns


def test_a_text_category_that_the_training_rows_do_not_have_gets_the_warning(client):
    _penguins(client)
    values = _start(_fields(client))
    values["island"] = "Elephant"
    answer = _ask(client, values)
    assert answer["unseen_categories"] == ["island"] and "island" not in answer["outside"]


def test_a_number_that_is_not_finite_or_has_400_digits_gets_a_sentence(client):
    """JSON of other programs can hold NaN, Infinity and whole numbers past the float range."""
    import json

    _diabetes(client)
    values = _start(_fields(client))
    first = next(iter(values))
    body = json.dumps({"values": dict(values, **{first: 123456789})})
    for text, sentence in (("NaN", "is not a number"), ("Infinity", "too large"), ("-Infinity", "too large")):
        r = client.post("/what-if", data=body.replace("123456789", text), content_type="application/json")
        assert r.status_code == 400 and sentence in r.get_json()["error"], (text, r.get_json())
    for text in ("9" * 400, "-" + "9" * 400):
        r = client.post("/what-if", data=body.replace("123456789", text), content_type="application/json")
        assert r.status_code == 400 and "too large" in r.get_json()["error"], r.get_json()


def test_a_page_with_the_fields_of_an_earlier_model_is_told_that_the_model_changed(client):
    """Another tab can train while the region is open. The page then reads the fields again."""
    _diabetes(client)
    fields = _fields(client)
    values = _start(fields)
    assert _ask(client, values)["outputs"]
    r = client.post("/what-if", json={"values": values, "token": fields["token"]})
    assert r.status_code == 200
    _penguins(client)
    other = _fields(client)
    assert other["token"] != fields["token"]
    r = client.post("/what-if", json={"values": values, "token": fields["token"]})
    assert r.status_code == 409 and r.get_json()["model_changed"] is True
    assert "has changed" in r.get_json()["error"]


def test_a_prediction_outside_the_range_of_the_target_gets_a_warning(client):
    """The run record has the smallest and the largest measured target of the model development file."""
    _diabetes(client)
    fields = _fields(client)
    values = _start(fields)
    assert _ask(client, values)["outside_target"] == []
    table = pd.read_csv(EXAMPLES / "diabetes.csv")
    target = table.columns[10]
    low, high = float(table[target].min()), float(table[target].max())
    bmi = fields["inputs"][2]
    far = dict(values, **{bmi["name"]: bmi["max"] * 4})
    answer = _ask(client, far)
    assert answer["outputs"][0]["value"] > high
    assert answer["outside_target"] == [{"name": target, "min": low, "max": high, "rows": 1}]

    # A prediction file with the two rows gets one sentence with the count and the range.
    data = pd.DataFrame([values, far]).to_csv(index=False).encode()
    r = client.post("/predict", data={"predictFile": (io.BytesIO(data), "two_rows.csv")})
    assert r.status_code == 200, r.get_json()
    notes = [n for n in r.get_json()["prediction_notes"] if "outside the range of the model development file" in n]
    assert notes == [
        f"1 of 2 predictions of {target} is outside the range of the model development file ({low:.6g} to {high:.6g})."
    ]


def test_a_class_prediction_has_no_target_range(client):
    _penguins(client)
    assert _ask(client, _start(_fields(client)))["outside_target"] == []

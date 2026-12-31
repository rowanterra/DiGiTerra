"""A page that shows one model gets no prediction, file or graphic of a model trained in another tab."""

import io
import threading
import time

import pytest

from core import model_change, state
from core.flask_app import app  # noqa: F401
from python_scripts import app_model_training as training
from python_scripts import config
from tests.unit.test_two_tabs import SELECTED, _file, _finish, _numbers, _process, two_tabs  # noqa: F401

RUN = "X-DiGiTerra-Run"


def _train(client, offset):
    """Upload, preprocess and run, as one tab does. Returns the result that the tab shows."""
    assert client.post("/upload", **_file(_numbers(offset))).status_code == 200
    assert client.post("/preprocess", json=SELECTED).status_code == 200
    result = _finish(client, _process(client))
    assert "error" not in result, result
    return result


def _rows(name="rows.csv"):
    sent = {"predictFile": (io.BytesIO(_numbers().head(5).to_csv(index=False).encode()), name)}
    return {"data": sent, "content_type": "multipart/form-data"}


@pytest.fixture
def two_models(two_tabs):  # noqa: F811
    """Tab one shows the first model. Tab two trained the second one."""
    client, _ = two_tabs
    first, second = _train(client, 0.0), _train(client, 5.0)
    assert first["run_id"] and second["run_id"] and first["run_id"] != second["run_id"]
    return client, first["run_id"], second["run_id"]


def _refused(answer, message=None):
    body = answer.get_json()
    return (
        answer.status_code == 409
        and body["model_changed"] is True
        and body["error"] == (message or model_change.EARLIER_MODEL_MESSAGE)
    )


def _ask(client, method, path, run, **kwargs):
    """The same request with the header, as from fetch, and with the address, as from a link."""
    joined = f"{path}{'&' if '?' in path else '?'}run={run}"
    return (
        getattr(client, method)(path, headers={RUN: run}, **kwargs),
        getattr(client, method)(joined, **kwargs),
    )


def test_predict_is_refused_for_the_page_of_an_earlier_model(two_models):
    client, first, second = two_models
    assert _refused(client.post("/predict", headers={RUN: first}, **_rows()))
    answer = client.post("/predict", headers={RUN: second}, **_rows())
    assert answer.status_code == 200 and answer.get_json()["run_id"] == second
    # A script names no model.
    assert client.post("/predict", **_rows()).status_code == 200


READS_THE_MODEL = [
    "/export-bundle",
    "/export-bundle?share=1",
    "/share-info",
    "/model-template.csv",
    "/run-code",
    "/what-if",
]
RUN_FILES = [
    "/download/model_performance.xlsx",
    "/download/visualizations.pdf",
    "/download/test_row_predictions.csv",
    "/user-visualizations/model_card.html",
    "/user-visualizations/target_plot_1.png",
    "/user-visualizations/shap_summary.png",
]


@pytest.mark.parametrize("path", READS_THE_MODEL + RUN_FILES)
def test_each_route_that_reads_the_run_is_refused_for_the_page_of_an_earlier_model(two_models, path):
    client, first, second = two_models
    for answer in _ask(client, "get", path, first):
        assert _refused(answer), (answer.status_code, answer.data[:200])
    for answer in _ask(client, "get", path, second):
        assert answer.status_code == 200, (answer.status_code, answer.data[:200])
    assert client.get(path).status_code == 200


def test_a_typed_row_is_refused_for_the_page_of_an_earlier_model(two_models):
    client, first, second = two_models
    fields = client.get("/what-if", headers={RUN: second}).get_json()
    values = {f["name"]: f["start"] for f in fields["inputs"]}
    assert _refused(client.post("/what-if", json={"values": values}, headers={RUN: first}))
    assert client.post("/what-if", json={"values": values}, headers={RUN: second}).status_code == 200


def test_the_state_of_the_session_names_its_model(two_models):
    client, _, second = two_models
    assert client.get("/loaded-model").get_json()["run"] == second


def test_a_link_opened_as_a_page_shows_the_sentence_and_not_json(two_models):
    client, first, _ = two_models
    answer = client.get(
        f"/user-visualizations/model_card.html?run={first}", headers={"Accept": "text/html,application/xhtml+xml"}
    )
    assert answer.status_code == 409 and answer.mimetype == "text/html"
    assert model_change.EARLIER_MODEL_MESSAGE in answer.get_data(as_text=True)


def test_a_model_replaced_during_the_prediction_is_not_answered(two_models, monkeypatch):
    client, _, second = two_models
    sid = client.get_cookie("digiterra_session").value
    import routes.prediction as prediction_routes

    predict = prediction_routes.run_predict

    def another_run_ends(*args, **kwargs):
        out = predict(*args, **kwargs)
        state.get_session_storage(sid)["run_id"] = "third"
        return out

    monkeypatch.setattr(prediction_routes, "run_predict", another_run_ends)
    assert _refused(client.post("/predict", headers={RUN: second}, **_rows()))


def test_a_model_opened_from_a_file_replaces_the_model_of_the_page(two_models, monkeypatch):
    client, _, second = two_models
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    saved = client.get("/export-bundle").data
    third = _train(client, 9.0)["run_id"]
    answer = client.post(
        "/import-bundle", data={"bundle": (io.BytesIO(saved), "m.zip")}, content_type="multipart/form-data"
    )
    assert answer.status_code == 200, answer.get_json()
    assert answer.get_json()["run"] == second
    assert _refused(client.post("/predict", headers={RUN: third}, **_rows()))
    assert _refused(client.get(f"/download/model_performance.xlsx?run={third}"))
    assert client.post("/predict", headers={RUN: second}, **_rows()).status_code == 200


def test_a_model_without_a_run_name_has_a_name_for_the_page(two_models):
    """A model file of an early version has no run name in its record."""
    client, first, _ = two_models
    sid = client.get_cookie("digiterra_session").value
    state.get_session_storage(sid)["run_id"] = None
    config.write_run_id(config.VIS_DIR.base / sid, None)
    named = client.get("/loaded-model").get_json()["run"]
    assert named
    assert _refused(client.get("/share-info", headers={RUN: first}))
    assert client.get("/share-info", headers={RUN: named}).status_code == 200


# --- files that a page made and another request made again --------------------------------


def _made(answer):
    assert answer.status_code == 200, answer.get_json()
    marks = answer.get_json()["file_marks"]
    assert marks
    return marks


def _each_file(client, marks):
    return [
        client.get(f"/{route}/{name}?made={mark}")
        for name, mark in marks.items()
        for route in ("download", "user-visualizations")
    ]


@pytest.mark.parametrize(
    ("path", "one", "other"),
    [
        ("/correlationMatrices", {"colsIgnore": [0, 1]}, {"colsIgnore": [1, 2]}),
        ("/pairplot", {"colsIgnore": [0, 1], "x": "a", "y": "b"}, None),
        ("/sample-map", {"colsIgnore": [0, 1], "method": "pca"}, {"colsIgnore": [1, 2], "method": "pca"}),
    ],
)
def test_a_file_made_again_by_another_tab_is_refused(two_tabs, path, one, other):  # noqa: F811
    client, _ = two_tabs
    first = _made(client.post(path, json=one))
    assert all(a.status_code == 200 for a in _each_file(client, first))
    second = _made(client.post(path, json=other or one))
    # A pair plot has the names of its two columns, so another pair is another file.
    first = {name: mark for name, mark in first.items() if name in second}
    assert first and all(_refused(a, model_change.FILE_MADE_AGAIN_MESSAGE) for a in _each_file(client, first))
    assert all(a.status_code == 200 for a in _each_file(client, second))


def test_the_graphics_of_a_prediction_are_of_the_rows_of_the_page(two_models):
    client, _, second = two_models
    first_rows = client.post("/predict", headers={RUN: second}, **_rows("one.csv"))
    marks = _made(first_rows)
    assert {"predictor_spread.png", "feature_map.png", "inference_pred_vs_actual_1.png"} <= set(marks)
    client.post("/predict", headers={RUN: second}, **_rows("two.csv"))
    assert all(_refused(a, model_change.FILE_MADE_AGAIN_MESSAGE) for a in _each_file(client, marks))
    # The predictions file has a name of its own and stays.
    name = first_rows.get_json()["results_file"]
    assert client.get(f"/download/{name}").status_code == 200


# --- the Save window of the desktop application -------------------------------------------


def test_the_desktop_save_is_refused_for_an_earlier_model(tmp_path):
    from tests.unit.test_desktop_save import _api

    target = tmp_path / "saved" / "x.pdf"
    target.parent.mkdir()
    api = _api(tmp_path, str(target))
    folder = tmp_path / "out"
    config.write_run_id(folder, "new")
    refused = api.save_file("graphics.pdf", "x.pdf", {"run": "old"})
    assert refused["saved"] is False and refused["message"] == model_change.EARLIER_MODEL_MESSAGE
    refused = api.save_file("graphics.pdf", "x.pdf", {"made": "1"})
    assert refused["saved"] is False and refused["message"] == model_change.FILE_MADE_AGAIN_MESSAGE
    assert not target.exists()
    marks = {"run": "new", "made": model_change.file_mark(folder / "graphics.pdf")}
    assert api.save_file("graphics.pdf", "x.pdf", marks)["saved"] is True
    assert target.read_bytes() == (folder / "graphics.pdf").read_bytes()


def test_what_if_waits_for_the_record_of_a_run_that_has_written_its_model(two_tabs, monkeypatch):  # noqa: F811
    """Without the record the columns had no ranges, and the page stated that the table has changed."""
    build = training.build_manifest
    model_is_written = threading.Event()

    def slow(*args, **kwargs):
        model_is_written.set()
        time.sleep(1.5)
        return build(*args, **kwargs)

    monkeypatch.setattr(training, "build_manifest", slow)
    client, _ = two_tabs
    started = _process(client)
    assert model_is_written.wait(120)
    fields = client.get("/what-if").get_json()
    assert [field["kind"] for field in fields["inputs"]] == ["number"] * 3
    assert fields["start_from"] != "middle_table_changed"
    assert "error" not in _finish(client, started)


@pytest.mark.parametrize("path", ["/user-visualizations/target_plot_1.png", "/download/model_performance.xlsx"])
def test_a_page_whose_session_was_restarted_gets_the_reason(two_models, path):
    client, _, second = two_models
    assert client.post("/restart-session").status_code == 200
    for answer in _ask(client, "get", path, second):
        assert _refused(answer, model_change.RESULTS_GONE_MESSAGE)
    # A page without a run, and a script, get the plain answer.
    assert client.get(path).status_code == 404

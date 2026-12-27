"""Progress of the visualization stage, and the text selection of the desktop window."""

import inspect
import io
import os
import re
import uuid

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from app import app
from core import desktop, state
from python_scripts import config
from python_scripts.app_model_training import run_model_training
from python_scripts.plotting import plot_shap_summary_graphic as shap_graphic
from python_scripts.preprocessing.progress_tracker import (
    GraphicsProgress,
    ProgressTracker,
    RunCancelled,
    get_result,
    get_tracker,
)
from tests.unit.test_features_2026_12_19 import _request

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "..", "examples")
IRIS = ("iris.csv", [0, 1, 2, 3])


def _graphics_updates(csv_name, features, target, model, client=None, **settings):
    client = client or app.test_client()
    with open(os.path.join(EXAMPLES, csv_name), "rb") as f:
        r = client.post("/upload", data={"file": (f, csv_name)}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    sid = client.get_cookie("digiterra_session").value
    run_id = uuid.uuid4().hex
    tracker = get_tracker(run_id, sid)
    seen = []
    original = tracker.update_stage

    def record(stage, status, progress, message=None):
        if stage == "visualization":
            seen.append((status, progress, message))
        original(stage, status, progress, message)

    tracker.update_stage = record
    token = config.set_session_scope(sid)
    try:
        run_model_training(run_id, _request(features, target, model, **settings), sid, state.get_session_storage)
    finally:
        config.reset_session_scope(token)
    assert "error" not in get_result(run_id), get_result(run_id)
    return seen, tracker.get_progress()["stages"]["visualization"]


@pytest.mark.parametrize(
    "target, model, settings",
    [
        ([4], "Logistic_classifier", {"learningCurve": True}),
        ([], "kmeans", {}),
    ],
)
def test_the_percentage_rises_through_the_figures_and_ends_at_100(target, model, settings):
    seen, at_the_end = _graphics_updates(*IRIS, target, model, **settings)
    values = [progress for _status, progress, _message in seen]
    assert values == sorted(values)
    assert len(set(values)) >= 4
    assert any(20 < value < 80 for value in values)
    assert (at_the_end["status"], at_the_end["progress"]) == ("completed", 100)


def test_the_value_is_the_share_of_the_finished_parts():
    tracker = ProgressTracker(uuid.uuid4().hex)
    tracker.start()
    seen = []
    tracker.update_stage = lambda stage, status, progress, message=None: seen.append((progress, message))
    graphics = GraphicsProgress(tracker, [("First", 1), ("Second", 3)], start=20, end=100)
    graphics.begin("First")
    graphics.begin("Second")
    graphics.within(1, 2, "row")
    assert seen == [(20.0, "First"), (40.0, "Second"), (70.0, "Second: row 1 of 2")]


def test_a_stop_while_the_figures_are_made_closes_the_new_figures_and_the_pdf():
    class Pdf:
        closed = False

        def close(self):
            self.closed = True

    before = plt.figure()
    pdf = Pdf()
    tracker = ProgressTracker(uuid.uuid4().hex)
    tracker.start()
    graphics = GraphicsProgress(tracker, [("First", 1), ("Second", 1)], pdf)
    graphics.begin("First")
    new = plt.figure()
    assert tracker.cancel() is True
    with pytest.raises(RunCancelled):
        graphics.begin("Second")
    assert pdf.closed
    assert before.number in plt.get_fignums()
    assert new.number not in plt.get_fignums()
    plt.close(before)


def test_counting_the_rows_changes_no_shap_value():
    shap = pytest.importorskip("shap")
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 4))
    model = LinearRegression().fit(x, x @ [1.0, 2.0, 0.0, -1.0])

    def values(on_row):
        np.random.seed(0)
        explainer = shap.KernelExplainer(model.predict, x[:10])
        if on_row:
            shap_graphic._count_rows(explainer, 6, on_row)
        return explainer.shap_values(x[:6], silent=True)

    rows = []
    counted = values(lambda done, total: rows.append((done, total)))
    np.testing.assert_array_equal(values(None), counted)
    assert rows == [(i, 6) for i in range(1, 7)]


def test_number_codes_are_told_apart_from_text():
    client = app.test_client()
    table = "sex,site,x\n" + "\n".join(f"{i % 2 + 1},s{i % 3},{i * 0.7}" for i in range(80))
    r = client.post(
        "/upload", data={"file": (io.BytesIO(table.encode()), "codes.csv")}, content_type="multipart/form-data"
    )
    assert r.status_code == 200
    found = client.post("/auto-detect-transformers", json={"indicators": [0, 1, 2]}).get_json()
    assert found["transformer_indices"] == [0, 1]
    assert found["number_code_indices"] == [0]


def test_text_can_be_selected_in_the_desktop_window():
    # pywebview turns text selection off in the page unless the window asks for it.
    assert "text_select=True" in inspect.getsource(desktop)


@pytest.mark.parametrize(
    "csv_name, features, target, model, pictures",
    [
        ("diabetes.csv", list(range(10)), [10], "Linear", 9),
        ("iris.csv", [0, 1, 2, 3], [4], "Logistic_classifier", 7),
        ("iris.csv", [0, 1, 2, 3], [], "kmeans", 4),
    ],
)
def test_every_graphic_of_the_results_is_in_the_graphics_pdf(csv_name, features, target, model, pictures):
    client = app.test_client()
    _graphics_updates(csv_name, features, target, model, client=client)
    pdf = client.get("/download/visualizations.pdf")
    assert pdf.status_code == 200
    pages = len(re.findall(rb"/Type /Page\b", pdf.data))
    assert pages == pictures

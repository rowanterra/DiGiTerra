"""The graphics beside the scores are of the model that has the scores.

Defect of 2026-12-28, present since version 0.2.0. A regression run with feature selection or
outlier handling also fits a comparison model without those settings. The page listed the
graphics of the comparison model beside the scores of the reported model.
"""

import uuid

import numpy as np
import pandas as pd
import pytest

from core import state
from core.flask_app import app
from python_scripts import config
from python_scripts.preprocessing import run_regression_pipeline as pipeline
from tests.unit.test_features_2026_12_19 import _run

SELECTION = {"featureSelectionMethod": "SelectKBest", "featureSelectionK": 2}
OUTLIERS = {"outlierMethod": "IQR", "outlierAction": "remove"}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _frame():
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(rng.normal(size=(90, 4)), columns=["a", "b", "c", "d"])
    frame.loc[:3, "a"] = 9.0
    frame["y"] = 2 * frame["a"] + frame["b"] + 0.3 * rng.normal(size=90)
    frame["z"] = frame["a"] - frame["c"] + 0.3 * rng.normal(size=90)
    return frame


def _of_the_fit(result):
    """The listed graphics that exist for each of the two models."""
    return [v["file"] for v in result["regression_visuals"] if v["file"].startswith(("target_plot", "shap"))]


def _folder(client):
    token = config.set_session_scope(client.get_cookie("digiterra_session").value)
    try:
        return config.VIS_DIR.session_dir()
    finally:
        config.reset_session_scope(token)


@pytest.mark.parametrize("targets", [[4], [4, 5]])
@pytest.mark.parametrize(
    ("mode", "settings"),
    [("advanced", SELECTION), ("advanced", OUTLIERS), ("automl", SELECTION | OUTLIERS)],
    ids=["selection", "outliers", "automl"],
)
def test_the_listed_graphics_are_of_the_reported_model(client, mode, settings, targets):
    result = _run(client, _frame(), [0, 1, 2, 3], targets, "Ridge", modelingMode=mode, **settings)
    expected = ["target_plot_pred_actual_advanced", "target_plot_residuals_advanced", "target_plot_advanced"]
    if len(targets) == 1:
        expected.append("shap_summary_advanced")
    assert _of_the_fit(result) == expected
    folder = _folder(client)
    for number in range(1, len(targets) + 1):
        assert (folder / f"target_plot_pred_actual_{number}_advanced.png").is_file()
    # The page for predictions shows the same graphic beside the predictions.
    store = state.get_session_storage(client.get_cookie("digiterra_session").value)
    assert store["training_visualization"] == "target_plot_pred_actual_1_advanced.png"


@pytest.mark.parametrize("mode", ["simple", "advanced", "automl"])
def test_a_run_without_these_settings_lists_its_only_graphics(client, mode):
    result = _run(client, _frame(), [0, 1, 2, 3], [4], "Ridge", modelingMode=mode)
    assert _of_the_fit(result) == ["target_plot_pred_actual", "target_plot_residuals", "target_plot", "shap_summary"]
    store = state.get_session_storage(client.get_cookie("digiterra_session").value)
    assert store["training_visualization"] == "target_plot_pred_actual_1.png"


def test_the_graphics_of_the_reported_model_are_drawn_from_its_predictions(client, monkeypatch):
    """The title of a comparison graphic names the difference, and the other has the scored values."""
    drawn = {}
    original = pipeline.visualize_predictions

    def record(name, y_train, y_train_pred, y_test, y_test_pred, *args, **kwargs):
        drawn[kwargs["file_suffix"]] = (np.asarray(y_test), np.asarray(y_test_pred), kwargs["label_suffix"])
        return original(name, y_train, y_train_pred, y_test, y_test_pred, *args, **kwargs)

    monkeypatch.setattr(pipeline, "visualize_predictions", record)
    result = _run(client, _frame(), [0, 1, 2, 3], [4], "Ridge", modelingMode="advanced", **SELECTION, **OUTLIERS)

    def rmse(suffix):
        measured, predicted, _ = drawn[suffix]
        return float(np.sqrt(np.mean((measured.ravel() - predicted.ravel()) ** 2)))

    assert rmse("_advanced") == pytest.approx(float(result["valrmse"]), abs=6e-3, rel=6e-3)
    assert rmse("") != pytest.approx(float(result["valrmse"]), abs=6e-3, rel=6e-3)
    assert "without feature selection and outlier removal" in drawn[""][2]
    assert "without" not in drawn["_advanced"][2]

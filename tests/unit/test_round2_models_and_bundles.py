"""Gradient boosting trains, and a bundle of a run with a hyperparameter search loads.

Both failed in every run before these fixes. The fallback count read the estimators_
array of gradient boosting as a truth value. The bundle of a search run contained the
search object, and the loader refuses the types inside that object.
"""

import io
import uuid

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV

from app import app
from python_scripts.models.regression_models.train_radius_neighbors_regressor import fallback_count
from tests.unit.test_features_2026_12_19 import _run


def _frame(rows=120, seed=3):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, 3)), columns=list("abc"))
    frame["y"] = frame.a * 2 + frame.b + rng.normal(scale=0.1, size=rows)
    return frame


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


@pytest.mark.parametrize(
    "model",
    [
        GradientBoostingRegressor(n_estimators=5, random_state=0),
        RandomForestRegressor(n_estimators=5, random_state=0),
        GridSearchCV(Ridge(), {"alpha": [0.1, 1.0]}, cv=3),
    ],
    ids=["gradient boosting array", "forest list", "search"],
)
def test_the_fallback_count_of_a_model_without_the_radius_step_is_zero(model):
    frame = _frame()
    model.fit(frame[list("abc")], frame["y"])
    assert fallback_count(model) == 0


@pytest.mark.parametrize("mode", ["simple", "advanced"])
def test_gradient_boosting_regression_trains_through_the_routes(client, mode):
    result = _run(client, _frame(), [0, 1, 2], [3], "gradient_boosting", modelingMode=mode)
    assert "error" not in result
    assert float(result["valscore"]) > 0.5


def _predict(client, frame):
    answer = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(frame[list("abc")].to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    assert answer.status_code == 200, answer.get_json()
    return np.array(answer.get_json()["predictions_preview"]["Predicted_y"], dtype=float)


@pytest.mark.parametrize(
    "model, settings",
    [
        ("Ridge", {"hyperparameterSearch": "grid", "searchCVFolds": 3}),
        ("Ridge", {"hyperparameterSearch": "randomized", "searchCVFolds": 3, "searchNIter": 5}),
        ("RF", {"hyperparameterSearch": "bayesian", "searchCVFolds": 3, "searchNIter": 5}),
    ],
    ids=["grid", "randomized", "bayesian"],
)
def test_a_bundle_of_a_search_run_loads_and_predicts_the_same_values(client, monkeypatch, model, settings):
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    frame = _frame()
    result = _run(client, frame, [0, 1, 2], [3], model, modelingMode="advanced", **settings)
    assert "error" not in result
    new = frame.iloc[:15]
    before = _predict(client, new)
    exported = client.get("/export-bundle")
    assert exported.status_code == 200, exported.get_data(as_text=True)[:300]
    with app.test_client() as other:
        other.set_cookie("digiterra_session", uuid.uuid4().hex)
        loaded = other.post(
            "/import-bundle",
            data={"bundle": (io.BytesIO(exported.data), "model_bundle.zip")},
            content_type="multipart/form-data",
        )
        assert loaded.status_code == 200, loaded.get_data(as_text=True)[:300]
        after = _predict(other, new)
    assert after == pytest.approx(before, rel=1e-9, abs=1e-9)

"""Each search type runs for each regression and classification model, through the routes.

Four pairs failed in a matrix of 2026-12-22: the logistic classifier with the randomized
and the Bayesian search, and both multilayer perceptrons with the Bayesian search. The
earlier tests ran a search on two models only.
"""

import time
import uuid

import numpy as np
import pandas as pd
import pytest

from app import app
from python_scripts.model_registry import MODEL_REGISTRY
from python_scripts.preprocessing.hyperparameter_search import get_param_grid
from python_scripts.preprocessing.progress_tracker import get_result
from tests.unit.test_every_model_route import OUTPUT_TYPE, _hyperparameters
from tests.unit.test_features_2026_12_19 import _request, _upload

SEARCHES = ("grid", "randomized", "bayesian")
MODELS = sorted((name, kind) for name, (train, kind) in MODEL_REGISTRY.items() if train and kind != "cluster")
PAIRS = [(name, kind, search) for name, kind in MODELS for search in SEARCHES]


THREE_CLASSES = "three classes"


def _frames():
    rng = np.random.default_rng(3)
    # The values are above 0, because three Naive Bayes classifiers need counts.
    frame = pd.DataFrame(rng.uniform(1, 9, size=(90, 3)).round(0), columns=list("abc"))
    regression = frame.assign(y=frame.a * 2 + frame.b + rng.normal(scale=0.3, size=90))
    classes = frame.assign(cls=np.where(regression.y > regression.y.median(), "high", "low"))
    three = frame.assign(cls=pd.qcut(regression.y, 3, labels=["low", "mid", "top"]).astype(str))
    return {"regression": regression, "classification": classes, THREE_CLASSES: three}


FRAMES = _frames()


def test_the_logistic_search_grid_has_no_pair_that_the_estimator_refuses():
    from itertools import product

    from sklearn.linear_model import LogisticRegression

    grid = get_param_grid("Logistic_classifier", "classification")
    frame = FRAMES["classification"]
    for values in product(*grid.values()):
        settings = dict(zip(grid, values, strict=True))
        LogisticRegression(max_iter=50, **settings).fit(frame[list("abc")], frame["cls"])


def _search(frame, name, output_type, search, draws=3, **settings):
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        assert _upload(client, frame).status_code == 200
        prepared = client.post(
            "/preprocess",
            json={
                "indicators": [0, 1, 2],
                "predictors": [3],
                "stratify": 0,
                "outputType": output_type,
                "detectionLimitRule": "half",
            },
        )
        assert prepared.status_code == 200, prepared.get_json()
        request = _request(
            [0, 1, 2],
            [3],
            name,
            modelingMode="advanced",
            hyperparameterSearch=search,
            searchCVFolds=2,
            searchNIter=draws,
            hyperparameters=_hyperparameters(name),
            **settings,
        )
        started = client.post("/process", json=request)
        assert started.status_code in (200, 202), started.get_json()
        run_id = started.get_json()["session_id"]
        result = None
        for _ in range(2400):
            result = get_result(run_id)
            if result is not None:
                break
            time.sleep(0.25)
        assert result is not None, "the run did not finish"
        assert "error" not in result, result.get("error")
        return result


@pytest.mark.parametrize("name, kind, search", PAIRS, ids=[f"{n}-{s}" for n, _k, s in PAIRS])
def test_the_search_finishes_for_the_model(name, kind, search):
    _search(FRAMES[kind], name, OUTPUT_TYPE[kind], search)


@pytest.mark.parametrize("search", SEARCHES)
def test_the_logistic_search_with_three_classes_has_no_solver_for_two(search):
    """liblinear fits two classes only: half of the settings failed, and the Bayesian search stopped."""
    result = _search(FRAMES[THREE_CLASSES], "Logistic_classifier", OUTPUT_TYPE["classification"], search, draws=8)
    codes = [warning["code"] for warning in result["data_checks"]["warnings"]]
    assert "search_settings_left_out" not in codes


def test_the_logistic_search_with_two_classes_keeps_both_solvers():
    from sklearn.linear_model import LogisticRegression

    from python_scripts.preprocessing.hyperparameter_search import apply_hyperparameter_search

    frame = FRAMES["classification"]
    found = apply_hyperparameter_search(
        LogisticRegression(max_iter=50),
        frame[list("abc")],
        frame["cls"],
        "grid",
        cv_folds=2,
        problem_type="classification",
        model_name="Logistic_classifier",
    )
    assert set(found.cv_results_["param_solver"]) == {"liblinear", "saga"}

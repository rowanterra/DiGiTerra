"""Settings of the models that the Advanced form draws from the estimator's parameter list.

The page reads the names from /model-defaults/<name> and sends a changed value as
estimatorParams. Each test trains through the function the /process route calls and
reads the value back from the fitted estimator.
"""

import re
from pathlib import Path

import pytest
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor

from app import app
from tests.unit.test_pipelines import _train

ROOT = Path(__file__).resolve().parents[2]

CASES = [
    ("ARDRegression", "examples/diabetes.csv", list(range(10)), [10], "max_iter", 50),
    ("BayesianRidge", "examples/diabetes.csv", list(range(10)), [10], "alpha_1", 0.5),
    ("ExtraTrees", "examples/diabetes.csv", list(range(10)), [10], "n_estimators", 20),
    ("LassoLars", "examples/diabetes.csv", list(range(10)), [10], "alpha", 0.1),
    ("ExtraTrees_classifier", "examples/iris.csv", [0, 1, 2, 3], [4], "n_estimators", 20),
    ("GaussianNB_classifier", "examples/iris.csv", [0, 1, 2, 3], [4], "var_smoothing", 0.01),
    ("SGD_classifier", "examples/iris.csv", [0, 1, 2, 3], [4], "alpha", 0.01),
    ("dbscan", "examples/iris_clustering.csv", [0, 1, 2, 3], [], "eps", 0.8),
    ("birch", "examples/iris_clustering.csv", [0, 1, 2, 3], [], "n_clusters", 4),
    ("spectral", "examples/iris_clustering.csv", [0, 1, 2, 3], [], "n_clusters", 3),
]


def _page_models():
    source = (ROOT / "static" / "js" / "modeling.js").read_text(encoding="utf-8")
    block = re.search(r"const ESTIMATOR_FIELD_MODELS = \[(.*?)\];", source, re.S).group(1)
    return re.findall(r"'([^']+)'", block)


def _inner(model):
    """The estimator inside a pipeline or a multi-output wrapper."""
    model = model.steps[-1][1] if hasattr(model, "steps") else model
    if isinstance(model, (MultiOutputClassifier, MultiOutputRegressor)):
        model = model.estimator
    return model


def test_the_cases_cover_the_models_the_page_lists():
    # tests/unit/test_addon_boosting.py covers the models of the boosting add-on.
    from python_scripts.models.addon_boosting import ADDON_MODELS

    assert sorted(set(_page_models()) - set(ADDON_MODELS)) == sorted(case[0] for case in CASES)


@pytest.mark.parametrize("name", [case[0] for case in CASES])
def test_the_route_lists_the_parameters_of_each_model(name):
    answer = app.test_client().get(f"/model-defaults/{name}").get_json()
    assert answer["editable"] is True
    assert len(answer["params"]) >= 2


@pytest.mark.parametrize(("name", "csv", "features", "target", "param", "value"), CASES)
def test_a_typed_value_reaches_the_fitted_estimator(name, csv, features, target, param, value):
    store = {}
    _train(store, csv, features, target, name, modelingMode="advanced", estimatorParams={param: value})
    fitted = _inner(store["model"])
    assert fitted.get_params()[param] == value
    default = app.test_client().get(f"/model-defaults/{name}").get_json()
    shown = {p["name"]: p["default"] for p in default["params"]}[param]
    assert shown != value

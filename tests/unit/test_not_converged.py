"""A model that stops at its iteration limit gives a data warning (2026-12-28). Before, only the log had it."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, Lasso, LogisticRegression, Ridge, SGDRegressor
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVC, SVR, NuSVC, NuSVR

from python_scripts.preprocessing.guardrails import iterations_at_the_limit, not_converged_finding
from tests.unit.test_cleaning_agrees import _run, _table

RNG = np.random.default_rng(0)
X = RNG.normal(size=(120, 4))
Y = X @ [1.0, 2.0, -1.0, 0.5] + RNG.normal(size=120)


@pytest.mark.parametrize(
    "model",
    [
        HuberRegressor(max_iter=2),
        HuberRegressor(max_iter=500),
        MLPRegressor(max_iter=3, random_state=0),
        SGDRegressor(max_iter=2, random_state=0),
        SGDRegressor(max_iter=1000, random_state=0),
        LogisticRegression(max_iter=1),
        LogisticRegression(max_iter=500),
        Lasso(alpha=1e-6, max_iter=1),
        GaussianMixture(3, max_iter=1, random_state=0),
        HistGradientBoostingRegressor(max_iter=5),
    ],
    ids=lambda model: f"{type(model).__name__}-{model.max_iter}",
)
def test_the_fitted_model_says_what_the_library_warns_about(model):
    target = (Y > 0).astype(int) if isinstance(model, LogisticRegression) else Y
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, target)
    warned = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    assert iterations_at_the_limit(model) == (model.max_iter if warned else None)


@pytest.mark.filterwarnings("ignore")
def test_the_model_inside_a_search_or_a_wrapper_is_read():
    search = GridSearchCV(HuberRegressor(), {"max_iter": [1]}, cv=2).fit(X, Y)
    assert iterations_at_the_limit(search) == 1
    wrapped = MultiOutputRegressor(HuberRegressor(max_iter=1)).fit(X, np.c_[Y, Y])
    assert iterations_at_the_limit(wrapped) == 1
    assert iterations_at_the_limit(None) is None
    assert iterations_at_the_limit(SimpleNamespace(max_iter=-1, n_iter_=np.array([7]))) is None


def test_the_advice_names_a_scaler_only_when_none_is_selected():
    stopped = SimpleNamespace(max_iter=200, n_iter_=200)
    assert "standard scaler" in not_converged_finding(stopped, "none").message
    assert "scaler" not in not_converged_finding(stopped, "standard").message


@pytest.mark.filterwarnings("ignore")
def test_a_run_has_the_warning():
    result = _run(_table(), ["a", "b"], ["y"], "MLP", hyperparameters={"max_iter": 2})[2]
    codes = {w["code"] for w in result["data_checks"]["warnings"]}
    assert "not_converged" in codes
    result = _run(_table(), ["a", "b"], ["y"], "Ridge")[2]
    assert "not_converged" not in {w["code"] for w in result["data_checks"]["warnings"]}


def test_a_search_of_an_svm_has_a_limit_for_each_fit():

    from python_scripts.preprocessing.guardrails import SVM_SEARCH_ITERATIONS as LIMIT
    from python_scripts.preprocessing.hyperparameter_search import with_a_limit_for_a_search as limited

    for model in (SVC(), SVR(), NuSVC(), NuSVR()):
        assert limited(model, {"C": [1]}).max_iter == LIMIT
        assert model.max_iter == -1, "the model of the caller is left as it is"
    assert limited(MultiOutputRegressor(SVR()), {"estimator__C": [1]}).estimator.max_iter == LIMIT
    assert limited(SVR(max_iter=50), {"C": [1]}).max_iter == 50
    ridge = Ridge()
    assert limited(ridge, {"alpha": [1]}) is ridge


def test_the_limit_changes_no_fit_that_converges_and_the_warning_names_the_scaler():
    from python_scripts.preprocessing.guardrails import SVM_SEARCH_ITERATIONS as LIMIT

    draw = np.random.default_rng(0)
    X = draw.normal(size=(80, 3))
    y = X[:, 0] + draw.normal(size=80)
    plain, limited = (SVR(kernel="linear", C=100, max_iter=n).fit(X, y) for n in (-1, LIMIT))
    assert np.array_equal(plain.predict(X), limited.predict(X))
    assert not_converged_finding(limited, "none") is None
    limited.n_iter_ = LIMIT
    assert "Select the standard scaler" in not_converged_finding(limited, "none").message
    assert "scaler" not in not_converged_finding(limited, "standard").message


def test_each_step_of_a_run_that_searches_has_the_hint(monkeypatch):
    """The comparison model, the search, the folds and the learning curve all search, and all can be slow."""
    from python_scripts.preprocessing import progress_tracker

    monkeypatch.setattr(progress_tracker, "SLOW_SEARCH_SECONDS", 0)
    shown = []
    update = progress_tracker.ProgressTracker.update_stage

    def _update(self, *args, **kwargs):
        update(self, *args, **kwargs)
        shown.append(self.get_progress()["stages"][self.current_stage]["message"])

    monkeypatch.setattr(progress_tracker.ProgressTracker, "update_stage", _update)
    settings = dict(
        hyperparameterSearch="randomized",
        searchNIter=2,
        searchCVFolds=2,
        featureSelectionMethod="SelectKBest",
        featureSelectionK=1,
        crossValidationType="KFold",
        crossValidationFolds=2,
        learningCurve=True,
        modelingMode="advanced",
    )
    for scaler, expected in (("none", True), ("standard", False)):
        shown.clear()
        _run(_table(), ["a", "b"], ["y"], "SVM", scaler=scaler, **settings)
        for start in ("Searching the settings of the comparison model", "Running KFold", "Learning curve: size 1"):
            messages = [m for m in shown if m.startswith(start)]
            assert messages, (start, shown)
            assert all(("standard scaler" in m) == expected for m in messages), (start, messages)
        assert not any("standard scaler" in m for m in shown if m.startswith("Selecting 1"))


def test_the_hint_comes_after_half_a_minute_and_only_for_an_svm_without_a_scaler():
    from python_scripts.preprocessing.hyperparameter_search import note_for_a_slow_search as note
    from python_scripts.preprocessing.progress_tracker import ProgressTracker

    assert note("SVM", "standard") == note("Ridge", "none") == ""
    tracker = ProgressTracker("x")
    tracker.note_a_slow_search(note("SVC_classifier", "none"))
    tracker.update_stage("model_training", "running", 20, "Fitting")
    assert tracker.get_progress()["stages"]["model_training"]["message"] == "Fitting"
    tracker.slow_search_since -= 31
    assert "standard scaler" in tracker.get_progress()["stages"]["model_training"]["message"]
    assert tracker.stages["model_training"]["message"] == "Fitting"


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("model", ["gradient_boosting", "RF", "ExtraTrees", "Bagging", "SVM"])
def test_a_search_with_two_targets_ends_with_a_result(model):
    """An unfitted ensemble has no truth value, and the check for an SVM asked for it (2026-12-29)."""
    frame = _table()
    frame["y2"] = frame["y"] * 2 + 1
    result = _run(
        frame,
        ["a", "b"],
        ["y", "y2"],
        model,
        hyperparameterSearch="randomized",
        searchNIter=2,
        searchCVFolds=2,
        modelingMode="advanced",
    )[2]
    assert not result.get("error"), result.get("error")

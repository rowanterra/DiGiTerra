"""Each fold of a hyperparameter search fits the scalers on its own training rows."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, TimeSeriesSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from python_scripts.preprocessing import hyperparameter_search as search_module
from python_scripts.preprocessing import run_regression_pipeline
from python_scripts.preprocessing.fold_scaling import ScaledInFold
from python_scripts.preprocessing.hyperparameter_search import apply_hyperparameter_search
from python_scripts.preprocessing.splitting import SplitPlan, reset_split_plan, set_split_plan
from python_scripts.preprocessing.utilities import _get_scaler

LINEAR_SCALERS = ("standard", "robust", "minmax")
FOLDS = KFold(n_splits=4, shuffle=True, random_state=3)


def _table(rows=60, seed=0):
    """Skewed columns, so the scaler of a fold differs clearly from the scaler of all rows."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": np.exp(rng.normal(0, 1.5, rows)), "b": rng.normal(50, 9, rows), "c": rng.random(rows)})
    y = np.exp(0.4 * np.log(X["a"]) + 0.05 * (X["b"] - 50) + rng.normal(0, 0.3, rows))
    return X, y.to_numpy()


def _as_the_run_scales(X, y, x_kind, y_kind):
    x_scaler, y_scaler = _get_scaler(x_kind), _get_scaler(y_kind)
    X_s = pd.DataFrame(x_scaler.fit_transform(X), columns=X.columns) if x_scaler else X
    y_2d = np.asarray(y, dtype=float).reshape(len(y), -1)
    y_s = y_scaler.fit_transform(y_2d) if y_scaler else y_2d
    return X_s, (y_s.ravel() if np.ndim(y) == 1 else y_s), y_scaler


def _on_unscaled_rows(model, grid, X, y, x_kind, y_kind, cv, unit):
    """Mean squared error of each setting, with a pipeline of scikit-learn that starts at the unscaled rows.

    unit converts a value to the scale of the run, which is the scale of the search scores.
    """
    out = []
    for value in grid["values"]:
        errors = []
        for train, test in cv:
            regressor = clone(model).set_params(**{grid["name"]: value})
            y_scaler = _get_scaler(y_kind)
            if y_scaler is not None:
                regressor = TransformedTargetRegressor(regressor=regressor, transformer=y_scaler, check_inverse=False)
            pipe = Pipeline([("scale", _get_scaler(x_kind) or "passthrough"), ("model", regressor)])
            pipe.fit(X.iloc[train], y[train])
            errors.append(np.mean((unit(pipe.predict(X.iloc[test])) - unit(y[test])) ** 2))
        out.append(-np.mean(errors))
    return np.array(out)


MODELS = [
    (KNeighborsRegressor(), {"name": "n_neighbors", "values": [1, 4, 9]}),
    (SVR(), {"name": "C", "values": [0.1, 10.0]}),
    (Ridge(), {"name": "alpha", "values": [0.1, 30.0]}),
]


@pytest.mark.parametrize("y_kind", ["none", "standard", "robust", "log:standard", "log:none"])
@pytest.mark.parametrize("x_kind", LINEAR_SCALERS)
@pytest.mark.parametrize("model, grid", MODELS, ids=["knn", "svr", "ridge"])
def test_the_scores_are_those_of_a_scaler_fitted_on_the_fold(model, grid, x_kind, y_kind):
    X, y = _table()
    X_s, y_s, y_scaler = _as_the_run_scales(X, y, x_kind, y_kind)
    found = apply_hyperparameter_search(
        clone(model),
        X_s,
        y_s,
        "grid",
        param_grid={grid["name"]: grid["values"]},
        cv_folds=4,
        seed=3,
        x_scaler=x_kind,
        y_scaler=y_kind,
    )

    def unit(values):
        return y_scaler.transform(np.asarray(values).reshape(-1, 1)).ravel() if y_scaler else values

    expected = _on_unscaled_rows(model, grid, X, y, x_kind, y_kind, list(FOLDS.split(X)), unit)
    # The solver of SVR stops at a tolerance, so its values differ in a later digit.
    assert found.cv_results_["mean_test_score"] == pytest.approx(expected, rel=1e-3 if model.__class__ is SVR else 1e-8)


def test_the_scores_differ_from_a_scaler_fitted_on_every_row():
    X, y = _table()
    X_s, _y, _ = _as_the_run_scales(X, y, "standard", "none")
    grid = {"n_neighbors": [1, 4, 9]}
    found = apply_hyperparameter_search(
        KNeighborsRegressor(), X_s, y, "grid", param_grid=grid, cv_folds=4, seed=3, x_scaler="standard"
    )
    before = GridSearchCV(KNeighborsRegressor(), grid, cv=FOLDS, scoring="neg_mean_squared_error").fit(X_s, y)
    relative = found.cv_results_["mean_test_score"] / before.cv_results_["mean_test_score"] - 1
    assert np.abs(relative).max() > 1e-3


def test_the_quantile_scaler_of_a_fold_is_within_one_rank():
    X, _ = _table()
    x_s = _get_scaler("quantile").fit_transform(X)
    for train, test in FOLDS.split(X):
        in_fold = _get_scaler("quantile").fit(x_s[train]).transform(x_s[test])
        unscaled = _get_scaler("quantile").fit(X.to_numpy()[train]).transform(X.to_numpy()[test])
        assert np.abs(in_fold - unscaled).max() <= 1 / (len(train) - 1) + 1e-9


@pytest.mark.parametrize("search", ["grid", "randomized", "bayesian"])
def test_the_model_of_the_search_is_the_plain_model_on_the_rows_of_the_run(search):
    X, y = _table()
    X_s, y_s, _ = _as_the_run_scales(X, y, "standard", "standard")
    found = apply_hyperparameter_search(
        SVR(),
        X_s,
        y_s,
        search,
        param_grid={"C": [0.1, 1.0, 10.0]},
        cv_folds=4,
        n_iter=3,
        seed=3,
        x_scaler="standard",
        y_scaler="standard",
    )
    assert type(found.best_estimator_) is SVR
    assert set(found.best_params_) == {"C"}
    assert found.refit is True
    alone = SVR(C=found.best_params_["C"]).fit(X_s, y_s)
    assert np.array_equal(found.predict(X_s), alone.predict(X_s))
    assert list(found.feature_names_in_) == list(X.columns)


def test_without_a_scaler_the_search_is_the_one_of_scikit_learn():
    X, y = _table()
    for kind in (None, "none"):
        found = apply_hyperparameter_search(
            Ridge(), X, y, "grid", param_grid={"alpha": [0.1, 1.0]}, cv_folds=4, x_scaler=kind, y_scaler=kind
        )
        assert type(found) is GridSearchCV


def test_several_targets():
    X, y = _table()
    both = np.column_stack([y, X["c"].to_numpy() * 40])
    X_s, y_s, _ = _as_the_run_scales(X, both, "standard", "standard")
    found = apply_hyperparameter_search(
        MultiOutputRegressor(SVR()),
        X_s,
        y_s,
        "grid",
        param_grid={"C": [0.1, 10.0]},
        cv_folds=4,
        x_scaler="standard",
        y_scaler="standard",
    )
    assert set(found.best_params_) == {"estimator__C"}
    assert np.isfinite(found.cv_results_["mean_test_score"]).all()
    assert found.predict(X_s).shape == (60, 2)


@pytest.mark.parametrize(
    "model, grid, scoring",
    [
        (KNeighborsClassifier(), {"n_neighbors": [1, 4, 9]}, "accuracy"),
        (LogisticRegression(), {"C": [0.1, 10.0]}, "roc_auc"),
        (SVC(), {"C": [0.1, 10.0]}, "roc_auc"),
    ],
    ids=["knn", "logistic", "svc"],
)
def test_classification(model, grid, scoring):
    X, y = _table(90)
    labels = (y > np.median(y)).astype(int)
    X_s = pd.DataFrame(StandardScaler().fit_transform(X), columns=X.columns)
    found = apply_hyperparameter_search(
        clone(model),
        X_s,
        labels,
        "grid",
        param_grid=grid,
        cv_folds=4,
        scoring=scoring,
        problem_type="classification",
        x_scaler="standard",
    )
    pipe = Pipeline([("scale", StandardScaler()), ("model", clone(model))])
    expected = GridSearchCV(pipe, {f"model__{k}": v for k, v in grid.items()}, cv=found.cv, scoring=scoring)
    expected.fit(X, labels)
    assert found.cv_results_["mean_test_score"] == pytest.approx(expected.cv_results_["mean_test_score"], abs=1e-6)
    assert list(found.classes_) == [0, 1]


@pytest.mark.parametrize("method", ["group", "time"])
def test_grouped_and_time_ordered_folds(method):
    X, y = _table()
    X_s, y_s, y_scaler = _as_the_run_scales(X, y, "standard", "standard")
    plan = SplitPlan(method=method, column="site")
    groups = np.repeat(np.arange(12), 5)
    if method == "group":
        plan.train_groups = groups
        folds = GroupKFold(n_splits=4, shuffle=True, random_state=3).split(X, groups=groups)
    else:
        folds = TimeSeriesSplit(n_splits=4).split(X)
    model, grid = MODELS[0]
    token = set_split_plan(plan)
    try:
        found = apply_hyperparameter_search(
            clone(model),
            X_s,
            y_s,
            "grid",
            param_grid={grid["name"]: grid["values"]},
            cv_folds=4,
            seed=3,
            x_scaler="standard",
            y_scaler="standard",
        )
    finally:
        reset_split_plan(token)
    expected = _on_unscaled_rows(
        model,
        grid,
        X,
        y,
        "standard",
        "standard",
        list(folds),
        lambda v: y_scaler.transform(np.asarray(v).reshape(-1, 1)).ravel(),
    )
    assert found.cv_results_["mean_test_score"] == pytest.approx(expected, rel=1e-8)


def test_a_clone_inside_cross_validation_scales_in_its_folds_too():
    X, y = _table()
    X_s, y_s, _ = _as_the_run_scales(X, y, "standard", "standard")
    options = dict(param_grid={"n_neighbors": [1, 4]}, cv_folds=4, x_scaler="standard", y_scaler="standard")
    found = apply_hyperparameter_search(KNeighborsRegressor(), X_s, y_s, "grid", **options)
    again = clone(found)
    assert isinstance(again.estimator, ScaledInFold)
    assert again.fit(X_s, y_s).cv_results_["mean_test_score"] == pytest.approx(found.cv_results_["mean_test_score"])


@pytest.mark.parametrize("scaler, wrapped", [("standard", True), ("quantile", True), ("none", False)])
def test_a_run_gives_its_scalers_to_the_search(scaler, wrapped, monkeypatch):
    from tests.unit.test_every_search_route import FRAMES, OUTPUT_TYPE, _search

    seen = []
    real = search_module.apply_hyperparameter_search

    def watched(*args, **options):
        seen.append(options)
        return real(*args, **options)

    monkeypatch.setattr(run_regression_pipeline, "apply_hyperparameter_search", watched)
    _search(FRAMES["regression"], "K-Nearest", OUTPUT_TYPE["regression"], "grid", scaler=scaler)
    assert seen and all(options["x_scaler"] == scaler for options in seen)
    assert all((options["y_scaler"] != "none") is wrapped for options in seen)

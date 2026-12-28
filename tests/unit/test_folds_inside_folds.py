"""The folds that choose settings inside a cross-validation fold follow the split of the run."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LassoCV, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, TimeSeriesSplit, cross_validate, learning_curve
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from python_scripts import helpers
from python_scripts.preprocessing import hyperparameter_search as search
from python_scripts.preprocessing.learning_curve import learning_curve_values
from python_scripts.preprocessing.splitting import SplitPlan

GRID = {"alpha": [0.01, 1.0, 100.0]}


def _table(rows=96, sites=8):
    """The column "row" lets a model state which rows it was fitted on."""
    rng = np.random.default_rng(3)
    site = np.array([f"s{i}" for i in rng.permutation(np.repeat(np.arange(sites), rows // sites))])
    frame = pd.DataFrame({"row": np.arange(rows, dtype=float), "a": rng.normal(size=rows), "site": site})
    frame["time"] = np.arange(rows)
    frame["y"] = frame["a"] + rng.normal(scale=0.3, size=rows)
    return frame


@pytest.fixture
def fits(monkeypatch):
    """(estimator class, rows, inner folds) of each fit of a search or a penalty search."""
    seen = []
    for cls in (GridSearchCV, LassoCV):

        def fit(self, X, y, *args, _real=cls.fit, **kwargs):
            seen.append((np.rint(np.asarray(X)[:, 0]).astype(int), self.cv))
            return _real(self, X, y, *args, **kwargs)

        monkeypatch.setattr(cls, "fit", fit)
    return seen


def _cross_validate(frame, model, plan, monkeypatch, tmp_path, y_scaler="none"):
    monkeypatch.setattr(helpers, "VIS_DIR", tmp_path)
    return helpers.run_cross_validation(
        frame, ["row", "a"], ["y"], model, "none", "KFold", 4, "No", None, 1, "regression", y_scaler, split_plan=plan
    )


@pytest.mark.parametrize("y_scaler", ["none", "standard"])
@pytest.mark.parametrize(
    "model",
    [GridSearchCV(Ridge(), GRID, cv=KFold(5, shuffle=True, random_state=1)), LassoCV()],
    ids=["search", "penalty"],
)
def test_the_inner_folds_of_a_grouped_cross_validation_keep_groups_whole(model, y_scaler, fits, monkeypatch, tmp_path):
    frame = _table()
    _, summary = _cross_validate(
        frame, model, SplitPlan(method="group", column="site"), monkeypatch, tmp_path, y_scaler
    )
    assert np.isfinite(summary["Mean"].astype(float)).all()
    assert len(fits) == 4
    sites = frame["site"].to_numpy()
    for rows, inner in fits:
        assert len(inner) == 5
        for train, test in inner:
            assert not set(sites[rows[train]]) & set(sites[rows[test]])


def test_the_learning_curve_of_a_grouped_run_keeps_groups_whole_in_the_penalty_search(fits):
    frame = _table()
    plan = SplitPlan(method="group", column="site")
    curve = learning_curve_values(
        frame, frame.index, ["row", "a"], ["y"], LassoCV(), "none", "No", None, 1, "regression", split_plan=plan
    )
    assert curve["points"], curve["reason"]
    sites = frame["site"].to_numpy()
    for rows, inner in fits:
        for train, test in inner:
            assert not set(sites[rows[train]]) & set(sites[rows[test]])


def test_the_penalty_search_of_a_time_ordered_cross_validation_is_time_ordered(fits, monkeypatch, tmp_path):
    frame = _table().sample(frac=1, random_state=0)
    _cross_validate(frame, LassoCV(), SplitPlan(method="time", column="time"), monkeypatch, tmp_path)
    assert len(fits) == 4
    for rows, inner in fits:
        assert isinstance(inner, TimeSeriesSplit)
        assert (np.diff(rows) > 0).all()


def test_a_random_run_keeps_the_folds_it_had(fits, monkeypatch, tmp_path):
    _cross_validate(_table(), LassoCV(), None, monkeypatch, tmp_path)
    assert [inner for _, inner in fits] == [None] * 4


def test_scores_without_an_inner_search_equal_scikit_learn():
    frame = _table()
    X, y, groups = frame[["row", "a"]], frame["y"], frame["site"].to_numpy()
    model = make_pipeline(StandardScaler(), Ridge())
    folds = list(GroupKFold(4).split(X, y, groups))
    ours = search.cross_validate_groups(model, X, y, groups, folds, "r2")
    assert np.array_equal(ours["test_score"], cross_validate(model, X, y, scoring="r2", cv=folds)["test_score"])


def test_the_curve_takes_the_same_rows_as_scikit_learn(monkeypatch):
    """A model with no inner search goes through both ways and gives the same curve."""
    frame = _table()
    X, y, groups = frame[["row", "a"]], frame["y"], frame["site"].to_numpy()

    def curve():
        return learning_curve_values(
            frame,
            frame.index,
            ["row", "a"],
            ["y"],
            Ridge(),
            "none",
            "No",
            None,
            1,
            "regression",
            split_plan=SplitPlan(method="group", column="site"),
        )

    plain = curve()
    monkeypatch.setattr(search, "chooses_settings_on_folds", lambda estimator: True)
    by_fold = curve()
    assert plain["points"] == by_fold["points"]
    sizes, _, _ = learning_curve(Ridge(), X, y, groups=groups, cv=GroupKFold(5), train_sizes=[1.0])
    assert plain["points"][-1]["rows"] == sizes[0]


def test_a_model_inside_a_search_is_not_given_folds():
    assert [n for n, _ in search._searches_of(GridSearchCV(LassoCV(), {"eps": [0.1]}))] == ["cv"]
    assert [n for n, _ in search._searches_of(MultiOutputRegressor(LassoCV()))] == ["estimator__cv"]
    assert not search.chooses_settings_on_folds(LinearRegression())
    assert not search.chooses_settings_on_folds(LassoCV(cv=3))


def test_the_title_of_a_simple_graphic_has_the_short_name():
    import inspect

    from python_scripts import app_model_training
    from python_scripts.preprocessing import run_classification_pipeline, run_regression_pipeline

    for module in (app_model_training, run_classification_pipeline, run_regression_pipeline):
        assert "DiGiTerra Simple Modeling" not in inspect.getsource(module)

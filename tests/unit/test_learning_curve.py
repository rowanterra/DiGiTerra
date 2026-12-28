"""Learning curve of a run: values against scikit-learn, the rows used, the sentences, and the routes."""

import io
import uuid

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold, learning_curve
from sklearn.neighbors import KNeighborsRegressor

from app import app
from python_scripts.preprocessing import learning_curve as lc
from python_scripts.preprocessing.splitting import SplitPlan
from tests.unit.test_features_2026_12_19 import _run


def _frame(n=150, features=3, seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, features)), columns=[f"x{i}" for i in range(features)])
    frame["y"] = frame.to_numpy() @ np.arange(1, features + 1) + noise * rng.normal(size=n)
    return frame


def _values(frame, model=None, train=None, problem="regression", **kw):
    names = [c for c in frame.columns if c.startswith("x")]
    return lc.learning_curve_values(
        frame,
        frame.index if train is None else train,
        names,
        ["y"],
        model or LinearRegression(),
        "none",
        "No",
        [],
        7,
        problem,
        **kw,
    )


def test_the_points_are_the_scikit_learn_curve_of_the_training_rows():
    frame = _frame()
    train = frame.index[:120]
    curve = _values(frame, train=train)
    part = frame.loc[train]
    sizes, fit_scores, left_out = learning_curve(
        LinearRegression(),
        part[["x0", "x1", "x2"]],
        part["y"],
        cv=KFold(5, shuffle=True, random_state=7),
        train_sizes=list(lc.FRACTIONS),
        scoring="r2",
        shuffle=True,
        random_state=7,
    )
    assert [p["rows"] for p in curve["points"]] == list(sizes) == [19, 38, 57, 76, 96]
    np.testing.assert_allclose([p["validation"] for p in curve["points"]], left_out.mean(axis=1))
    np.testing.assert_allclose([p["low"] for p in curve["points"]], left_out.min(axis=1))
    np.testing.assert_allclose([p["high"] for p in curve["points"]], left_out.max(axis=1))
    np.testing.assert_allclose([p["spread"] for p in curve["points"]], left_out.std(axis=1, ddof=1))
    np.testing.assert_allclose([p["training"] for p in curve["points"]], fit_scores.mean(axis=1))
    assert curve["folds"] == 5 and curve["training_rows"] == 120 and curve["unit"] == "rows"


def test_no_test_row_enters_the_curve():
    frame = _frame()
    # The test rows have a target that no model of the training rows predicts.
    frame.loc[frame.index[120:], "y"] = 1e6
    with_test = _values(frame, train=frame.index[:120])
    alone = _values(frame.iloc[:120])
    assert with_test["points"] == alone["points"]


def test_many_features_and_few_rows_read_as_a_gain_from_more_rows():
    curve = _values(_frame(n=150, features=40, noise=120.0))
    text = lc.curve_text(curve)
    assert curve["points"][-1]["validation"] > curve["points"][0]["validation"]
    assert text.endswith(lc.RISING) and "rose in 5 of 5 folds" in text
    assert f"With {curve['points'][-1]['rows']} training rows the cross-validated R² is" in text


def test_a_target_without_signal_reads_as_no_clear_gain():
    frame = _frame(n=300)
    frame["y"] = np.random.default_rng(5).normal(size=len(frame))
    text = lc.curve_text(_values(frame, model=KNeighborsRegressor()))
    assert text.endswith(lc.NO_GAIN) and "probably" not in text


def test_a_curve_that_is_flat_reads_as_no_clear_gain():
    text = lc.curve_text(_values(_frame(n=400, noise=0.5)))
    assert "no clear gain" in text


def test_reasons_replace_a_curve_that_the_rows_do_not_allow():
    frame = _frame(n=150)
    frame["when"] = np.arange(len(frame))
    timed = _values(frame, split_plan=SplitPlan(method="time", column="when"))
    assert timed["reason"] == lc.TIME_REASON and timed["points"] == []
    few = _values(_frame(n=29))
    assert "29 training rows" in few["reason"] and "30 or more" in few["reason"]
    assert lc.curve_text(few) == few["reason"]
    frame["site"] = np.where(np.arange(len(frame)) < 75, "A", "B")
    two = _values(frame, split_plan=SplitPlan(method="group", column="site"))
    assert "2 groups" in two["reason"]


def test_a_grouped_run_uses_one_fold_for_each_group_at_most():
    frame = _frame(n=160)
    frame["site"] = np.repeat(list("ABCD"), 40)
    curve = _values(frame, split_plan=SplitPlan(method="group", column="site"))
    assert curve["folds"] == 4 and curve["unit"] == "groups" and curve["group_column"] == "site"
    assert lc.curve_text(curve).endswith(
        "but with fewer than 5 folds the curve does not show whether more rows would raise the score."
    )
    assert len(curve["points"]) == 5


def test_rows_with_a_blank_are_left_out_as_the_pipeline_leaves_them_out():
    frame = _frame(n=150)
    frame.loc[frame.index[:10], "x0"] = np.nan
    frame.loc[frame.index[10:15], "y"] = np.nan
    assert _values(frame)["training_rows"] == 135


def test_a_classification_curve_scores_accuracy_on_stratified_folds():
    frame = _frame(n=200)
    frame["y"] = np.where(frame["y"] > 0, "high", "low")
    curve = _values(frame, model=LogisticRegression(), problem="classification")
    assert curve["score"] == "accuracy" and curve["folds"] == 5 and len(curve["points"]) == 5
    assert all(0.5 < p["validation"] <= 1 for p in curve["points"])
    frame.loc[frame.index[0], "y"] = "single"
    assert "single training row" in _values(frame, model=LogisticRegression(), problem="classification")["reason"]
    frame.loc[frame.index[1:3], "y"] = "single"
    assert _values(frame, model=LogisticRegression(), problem="classification")["folds"] == 3


def test_a_searched_model_keeps_the_settings_of_the_search():
    frame = _frame(n=150)
    search = GridSearchCV(KNeighborsRegressor(), {"n_neighbors": [2, 9]}, cv=3).fit(
        frame[["x0", "x1", "x2"]], frame["y"]
    )
    searched = _values(frame, model=search)
    direct = _values(frame, model=KNeighborsRegressor(n_neighbors=search.best_params_["n_neighbors"]))
    assert searched["points"] == direct["points"]


def test_a_stop_request_ends_the_curve_between_sizes():
    class Stop(BaseException):
        pass

    seen = []

    def step(done, total):
        seen.append((done, total))
        if done == 2:
            raise Stop

    with pytest.raises(Stop):
        _values(_frame(), on_step=step)
    assert seen == [(0, 5), (1, 5), (2, 5)]


def test_the_figure_and_the_sheet_are_written(tmp_path):
    curve = _values(_frame())
    path = lc.plot_curve(curve, tmp_path / lc.CURVE_FILE, "Linear regression")
    assert path.stat().st_size > 5000
    sheet = lc.curve_sheet(curve, 3)["Learning Curve"]
    assert list(sheet["Training rows"]) == [p["rows"] for p in curve["points"]]
    assert sheet["Validation R² (mean of folds)"].iloc[-1] == round(curve["points"][-1]["validation"], 3)
    assert "Note" in lc.curve_sheet(_values(_frame(n=20)))["Learning Curve"].columns
    assert lc.curve_sheet(None) == {}


@pytest.mark.parametrize(
    "value,answer",
    [(True, True), ("true", True), ("Yes", True), ("", False), (None, False), ("false", False), (0, False)],
)
def test_the_request_field_reads_true_and_text(value, answer):
    assert lc.wanted(value) is answer


# --- through the routes -------------------------------------------------------


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def test_a_run_draws_the_curve_on_request_and_the_scores_stay_the_same(client):
    frame = _frame(n=200)
    plain = _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4)
    assert "learning_curve" not in plain
    assert client.get(f"/user-visualizations/{lc.CURVE_FILE}").status_code == 404

    result = _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4, learningCurve=True)
    curve = result["learning_curve"]
    assert curve["file"] == lc.CURVE_FILE and curve["digits"] == 3 and curve["text"].startswith("With 128 training")
    # 160 training rows of the run, and four of five folds of them at the largest size.
    assert curve["training_rows"] == 160 and curve["points"][-1]["rows"] == 128
    for key in ("valscore", "valrmse", "valmae", "trainscore"):
        assert result[key] == plain[key]
    picture = client.get(f"/user-visualizations/{lc.CURVE_FILE}")
    assert picture.status_code == 200 and picture.data[:4] == b"\x89PNG"
    book = client.get("/download/model_performance.xlsx")
    sheet = pd.read_excel(io.BytesIO(book.data), sheet_name="Learning Curve")
    assert list(sheet["Training rows"]) == [p["rows"] for p in curve["points"]]

    # The next run without the request removes the figure of the earlier run.
    again = _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4)
    assert "learning_curve" not in again
    assert client.get(f"/user-visualizations/{lc.CURVE_FILE}").status_code == 404


def test_a_classification_run_draws_the_curve(client):
    frame = _frame(n=200)
    frame["y"] = np.where(frame["y"] > 0, "high", "low")
    result = _run(client, frame, [0, 1, 2], [3], "Logistic_classifier", seedValue=4, learningCurve=True)
    curve = result["learning_curve"]
    assert curve["score_label"] == "accuracy" and len(curve["points"]) == 5 and curve["file"] == lc.CURVE_FILE


def test_a_time_ordered_run_states_the_reason_and_writes_no_figure(client):
    frame = _frame(n=200)
    frame["when"] = np.arange(len(frame))
    result = _run(
        client, frame, [0, 1, 2], [3], "Linear", seedValue=4, learningCurve=True, splitMethod="time", splitColumn=4
    )
    curve = result["learning_curve"]
    assert curve["text"] == lc.TIME_REASON and "file" not in curve
    assert client.get(f"/user-visualizations/{lc.CURVE_FILE}").status_code == 404

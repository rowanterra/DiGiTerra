"""Messages and notes of runs with few rows, and scores without a limit.

The problems were found by a check of pairs of settings on 2026-12-28.
"""

import numpy as np
import pandas as pd
import pytest

from python_scripts.helpers import _build_cv_summary
from python_scripts.preprocessing import holdout_rows as hr
from python_scripts.preprocessing.baseline import classification_baseline
from python_scripts.preprocessing.guardrails import class_not_in_test_set_finding, small_test_set_finding
from tests.unit.test_cleaning_agrees import _run


def _few(rows=9):
    draw = np.random.default_rng(0)
    frame = pd.DataFrame(draw.normal(size=(rows, 3)), columns=list("abc"))
    frame["y"] = draw.normal(size=rows)
    frame["k"] = ["u" if i % 2 else "v" for i in range(rows)]
    return frame


@pytest.mark.parametrize(
    "model, target",
    [
        ("K-Nearest", "y"),
        ("ElasticNetCV", "y"),
        ("KNeighbors_classifier", "k"),
        ("hdbscan", None),
        ("optics", None),
    ],
)
def test_an_error_on_few_training_rows_states_their_number(model, target):
    result = _run(_few(), ["a", "b", "c"], [target] if target else [], model, testSize="0.66")[2]
    assert result["error"].startswith("Only 3 training rows are left after the split and the preprocessing")
    assert "The reason given is: " in result["error"]


def test_a_message_of_digiterra_and_an_error_on_many_rows_stay_as_they_are():
    result = _run(_few(), ["a", "b", "c"], [], "kmeans", testSize="0.66")[2]
    assert result["error"].startswith("The model makes 8 clusters, and only 3 training rows are left")
    settings = dict(testSize="0.2", hyperparameters={"n_neighbors": 500})
    result = _run(_few(120), ["a", "b", "c"], ["y"], "K-Nearest", **settings)[2]
    assert "training rows are left" not in result["error"]


def test_a_fold_without_r2_is_not_a_fold_without_a_fit():
    nan = float("nan")
    results = {
        "fit_time": np.ones(4),
        "test_r2": np.array([0.5, nan, nan, nan]),
        "test_rmse": np.array([-1.0, -2.0, -3.0, nan]),
    }
    summary, _ = _build_cv_summary(results, {"r2": "r2", "rmse": "neg_root_mean_squared_error"})
    counts = {row["Metric"]: row["Mean"] for row in summary.to_dict("records")[2:]}
    assert counts == {
        "Folds without a fit, left out of Mean and Std (of 4 folds)": 1,
        "Folds without R², which needs two or more test rows, left out of its Mean and Std (of 4 folds)": 2,
    }


def test_scores_by_group_keep_a_score_without_a_limit():
    index = pd.RangeIndex(20)
    truth = pd.DataFrame({"y": np.arange(20.0)}, index=index)
    rows = hr.HoldoutRows("regression", truth, truth.assign(y=truth.y.where(truth.y < 10, 1e300)))
    by_group = hr.scores_by_group(rows, pd.Series(["p"] * 10 + ["q"] * 10, index=index), "site")
    scores = {g["group"]: g["scores"] for g in by_group["groups"]}
    assert scores["p"]["r2"] == 1.0
    assert scores["q"]["r2"] == -np.inf and scores["q"]["rmse"] == np.inf
    sheet = hr.holdout_sheets({"scores_by_group": by_group}, 3)["Scores by Group"]
    assert "inf" in sheet.iloc[1].tolist() and "-inf" in sheet.iloc[1].tolist()


def test_a_test_set_of_one_row_has_no_r2_and_a_warning_that_says_why():
    # One large group and one row of its own, so that the grouped split tests on one row.
    frame = _few(40)
    frame["site"] = ["a"] * 13 + ["b"] * 13 + ["c"] * 13 + ["d"]
    settings = dict(splitMethod="group", splitColumn=4, testSize="0.05")
    result = _run(frame.drop(columns="k"), ["a", "b", "c"], ["y"], "Ridge", **settings)[2]
    assert result["test_n"] == 1
    assert result["valscore"] == "N/A"
    messages = [f["message"] for f in result["data_checks"]["warnings"] if f["code"] == "small_test_set"]
    assert messages == [
        "The test set has 1 row, and the run has no test R² because R² needs two or more test rows. "
        "Increase Test Size, or keep more rows."
    ]


@pytest.mark.parametrize(
    "rows, kind, shown",
    [(6, "regression", True), (1, "classification", True), (10, "regression", False), (3, "cluster", False)],
)
def test_the_warning_counts_the_rows_of_the_test_set(rows, kind, shown):
    finding = small_test_set_finding(rows, kind)
    assert (finding is not None) == shown
    if shown:
        assert "fewer than 10 rows is not reliable" in finding.message


def test_ransac_with_more_features_than_training_rows_states_the_reason():
    draw = np.random.default_rng(0)
    frame = pd.DataFrame(draw.normal(size=(60, 50)), columns=[f"x{i}" for i in range(50)])
    frame["y"] = draw.normal(size=60)
    result = _run(frame, [f"x{i}" for i in range(50)], ["y"], "RANSAC", testSize="0.2")[2]
    assert result["error"].startswith("RANSAC draws more rows for each of its trials than the 48 training rows")
    assert "Select fewer features" in result["error"]


def _two_classes(small, rows=200):
    draw = np.random.default_rng(0)
    frame = pd.DataFrame(draw.normal(size=(rows, 3)), columns=list("abc"))
    frame["k"] = ["yes"] * small + ["no"] * (rows - small)
    return frame


def _class_warnings(result):
    return [f for f in result["data_checks"]["warnings"] if f["code"] == "class_not_in_test_set"]


def test_a_class_without_test_rows_gives_a_warning_and_is_in_the_run_record():
    settings = dict(testSize="0.2", stratifyBool=True, stratifyColumn=3, outputType="Classifier")
    result = _run(_two_classes(2), ["a", "b", "c"], ["k"], "RF_classifier", **settings)[2]
    assert result["baseline"]["classes_not_in_test"] == ["yes"]
    (warning,) = _class_warnings(result)
    assert warning["title"] == "Class not tested"
    assert warning["message"] == (
        "The test set has no rows of the class 'yes'. The scores do not show how well the model predicts it. "
        "Increase Test Size, or add rows of this class."
    )


def test_classes_that_all_have_test_rows_give_no_warning():
    settings = dict(testSize="0.2", stratifyBool=True, stratifyColumn=3, outputType="Classifier")
    result = _run(_two_classes(20), ["a", "b", "c"], ["k"], "RF_classifier", **settings)[2]
    assert result["baseline"]["classes_not_in_test"] == []
    assert not _class_warnings(result)


def test_the_warning_names_five_classes_and_counts_the_others():
    baseline = classification_baseline([str(i) for i in range(8)] * 2, ["0"] * 4, 1.0)
    message = class_not_in_test_set_finding(baseline).message
    assert "the classes '1', '2', '3', '4', '5', and 2 more. The scores" in message
    assert "how well the model predicts them" in message and message.endswith("add rows of these classes.")


@pytest.mark.parametrize("baseline", [None, {}, {"kind": "regression"}])
def test_a_run_without_classes_gives_no_class_warning(baseline):
    assert class_not_in_test_set_finding(baseline) is None

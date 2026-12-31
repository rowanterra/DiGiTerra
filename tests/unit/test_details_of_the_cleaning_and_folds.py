"""Details of folds, outlier limits, dates, past values, and blanks that a change of one line would alter."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import (
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_val_score,
)
from sklearn.naive_bayes import GaussianNB

from python_scripts.app_prediction import _score_against_measured, prepare_new_rows
from python_scripts.preprocessing.dates import compact_dates, number_dates
from python_scripts.preprocessing.feature_selection import apply_feature_selection
from python_scripts.preprocessing.holdout_rows import build_holdout_rows, summarize_holdout
from python_scripts.preprocessing.join_tables import _cell_text
from python_scripts.preprocessing.outlier_handling import apply_outlier_handling
from python_scripts.preprocessing.past_values import _window_mean
from tests.unit.test_cleaning_agrees import _run

SEED = 11


def _table(rows=90):
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"a": rng.normal(5, 1, rows), "b": rng.normal(0, 2, rows)})
    frame["y"] = 2 * frame.a + frame.b + rng.normal(0, 1, rows)
    # One class in five rows, so folds that keep the classes in balance differ from folds that do not.
    frame["kind"] = np.where(frame.y > frame.y.quantile(0.8), "high", "low")
    return frame


@pytest.mark.parametrize(
    "name, folds",
    [
        ("KFold", KFold(4, shuffle=True, random_state=SEED)),
        ("RepeatedKFold", RepeatedKFold(n_splits=4, n_repeats=2, random_state=SEED)),
        ("ShuffleSplit", ShuffleSplit(4, test_size=0.2, random_state=SEED)),
        ("StratifiedKFold", StratifiedKFold(4, shuffle=True, random_state=SEED)),
        ("RepeatedStratifiedKFold", RepeatedStratifiedKFold(n_splits=4, n_repeats=2, random_state=SEED)),
        ("StratifiedShuffleSplit", StratifiedShuffleSplit(4, test_size=0.2, random_state=SEED)),
    ],
)
def test_each_kind_of_cross_validation_has_its_own_folds(name, folds):
    frame, classes = _table(), "Stratified" in name
    target, model = ("kind", "GaussianNB_classifier") if classes else ("y", "Linear")
    settings = dict(crossValidationType=name, crossValidationFolds=4, seedValue=SEED, scaler="none")
    result, folder = _run(frame, ["a", "b"], [target], model, **settings)[2:4]
    assert "error" not in result, result
    scores = pd.read_excel(folder / "cross_validation.xlsx", sheet_name="Fold Scores")
    estimator, score = (GaussianNB(), "accuracy") if classes else (LinearRegression(), "r2")
    expected = cross_val_score(estimator, frame[["a", "b"]], frame[target], cv=folds, scoring=score)
    assert scores["Accuracy" if classes else "R²"].to_numpy() == pytest.approx(expected, abs=1e-5)


def test_z_score_capping_puts_both_limits_at_three_standard_deviations():
    values = np.concatenate([np.random.default_rng(0).normal(0, 1, 200), [30.0, -30.0]])
    train = pd.DataFrame({"a": values})
    capped, _, _ = apply_outlier_handling(train, train.copy(), method="ZScore", action="cap")
    mean, deviation = values.mean(), values.std(ddof=1)
    assert capped["a"].max() == pytest.approx(mean + 3 * deviation)
    assert capped["a"].min() == pytest.approx(mean - 3 * deviation)


def test_a_grouped_split_scores_each_group_and_a_random_split_does_not():
    truth = np.arange(12.0)
    rows = build_holdout_rows("regression", truth, truth + 0.5, index=range(12), target_names=["y"])
    table = pd.DataFrame({"site": ["A", "B", "C"] * 4})
    grouped = summarize_holdout(rows, 1, table, split_method="group", split_column="site")
    assert grouped["scores_by_group"]["column"] == "site"
    assert summarize_holdout(rows, 1, table, split_method="random", split_column="site")["scores_by_group"] is None


def test_whole_numbers_are_dates_only_between_1900_and_2100():
    assert compact_dates(pd.Series([20240131, 20240201, 20240301])).dt.month.tolist() == [1, 2, 3]
    assert compact_dates(pd.Series([18000131, 18000201, 18000301])) is None
    assert number_dates(pd.Series([240131, np.nan, 240301, 240401]), "day") == ""
    assert number_dates(pd.Series([240131.5, 240201, 240301, 240401]), "day") == ""


def test_a_mean_over_the_first_readings_is_their_mean():
    times, values = np.array([0.0, 1.0, 2.0, 3.0]), np.array([10.0, 20.0, 60.0, 90.0])
    mean = _window_mean(times, values, np.array([-1.0, 0.0]), np.array([3.0, 3.0]), 2)
    assert mean.tolist() == [30.0, 40.0]
    # A blank reading adds nothing to the sum.
    values[1] = np.nan
    assert _window_mean(times, values, np.array([-1.0]), np.array([3.0]), 2).tolist() == [35.0]


@pytest.mark.parametrize("blank", [None, np.nan, pd.NA, pd.NaT])
def test_each_kind_of_blank_is_no_key_of_a_join(blank):
    assert _cell_text(blank, False) is None


def test_a_blank_in_a_column_that_the_model_does_not_read_keeps_the_row():
    config = {"indicator_names": ["a", "b"], "drop_missing": "indicator", "impute_strategy": "none"}
    file = pd.DataFrame({"a": [1.0, 2.0, np.nan], "b": [1.0, 2.0, 3.0], "note": [np.nan, "x", "y"]})
    left = prepare_new_rows({"inference_config": config}, file, lambda mode: mode)
    assert left.index.tolist() == [0, 1]


def test_the_scores_of_a_predicted_file_with_measured_values():
    file = pd.DataFrame({"y": [1.0, 2.0, 4.0, 9.0], "Predicted_y": [2.0, 2.0, 3.0, 5.0]})
    scores = _score_against_measured(file, ["y"], "regression")
    assert scores["rmse"] == pytest.approx(np.sqrt((1 + 0 + 1 + 16) / 4))
    assert scores["mae"] == pytest.approx((1 + 0 + 1 + 4) / 4)
    assert scores["bias"] == pytest.approx(-1.0)


def test_k_best_reads_a_measured_target_as_numbers():
    # b separates two of the values of y without a trend, and a follows y.
    y = pd.Series(np.repeat([0.0, 1.0, 2.0, 3.0], 10))
    noise = np.random.default_rng(1).normal(0, 0.05, 40)
    train = pd.DataFrame({"a": y + 12 * noise, "b": y.isin([1.0, 2.0]) + noise})
    chosen = apply_feature_selection(train, train, y, "SelectKBest", 1, "regression")[0]
    assert list(chosen.columns) == ["a"]
    # The same numbers as classes: b separates them with less spread.
    chosen = apply_feature_selection(train, train, y, "SelectKBest", 1, "classification")[0]
    assert list(chosen.columns) == ["b"]

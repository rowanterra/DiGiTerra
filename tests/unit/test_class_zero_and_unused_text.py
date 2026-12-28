"""A class 0 is a name for the zero setting, and a column that a run does not use removes no row.

Both problems were found by a check of random settings on 2026-12-28.
"""

import numpy as np
import pandas as pd
import pytest

from python_scripts.helpers import preprocess_data
from tests.unit.test_cleaning_agrees import _run

FOLDS = dict(crossValidationType="KFold", crossValidationFolds=3, modelingMode="advanced")


def _table(n=120):
    rng = np.random.default_rng(8)
    frame = pd.DataFrame(rng.normal(10, 3, (n, 3)), columns=["a", "b", "c"]).round(3)
    frame["y"] = 3 * frame.a - 2 * frame.b + rng.normal(0, 3, n)
    frame["cls"] = (frame.a + rng.normal(0, 1, n) > 10).astype(int)
    frame["rock"] = np.where(rng.random(n) < 0.5, None, "shale")
    frame["wet"] = pd.Series(np.where(rng.random(n) < 0.5, None, True), dtype=object)
    return frame


def _numbers(result):
    curve = [(p["rows"], p["validation"], p["training"]) for p in result["learning_curve"]["points"]]
    folds = [(row["Metric"], row["Mean"]) for row in result["cross_validation_summary"]]
    assert curve and folds
    return curve, folds


@pytest.mark.parametrize("target, model", [("y", "Ridge"), ("cls", "Logistic_classifier")])
def test_a_blank_in_an_unused_text_column_removes_no_row(target, model):
    frame = _table()
    settings = dict(FOLDS, learningCurve=True)
    without = _run(frame, ["a", "b"], [target], model, **settings)[2]
    with_text = _run(frame, ["a", "b", "rock", "wet"], [target], model, **settings)[2]
    assert _numbers(without) == _numbers(with_text)


def test_a_blank_in_an_encoded_text_column_still_removes_the_row():
    frame = _table()
    settings = dict(FOLDS, learningCurve=True, useTransformer="Yes", transformerCols=[list(frame).index("rock")])
    encoded = _run(frame, ["a", "b", "rock"], ["y"], **settings)[2]
    complete = _run(frame[frame.rock.notna()], ["a", "b", "rock"], ["y"], **settings)[2]
    assert _numbers(encoded) == _numbers(complete)


@pytest.mark.parametrize("scope", ["all", "target", "indicatorAndTarget"])
@pytest.mark.parametrize("action", ["mean", "median", "0.01", "drop"])
def test_the_zero_setting_leaves_the_classes_alone(scope, action):
    frame = _table()[["a", "b", "cls"]]
    settings = dict(FOLDS, learningCurve=True)
    plain = _run(frame, ["a", "b"], ["cls"], "Logistic_classifier", **settings)[2]
    ruled = _run(frame, ["a", "b"], ["cls"], "Logistic_classifier", zeroHandle=action, dropZero=scope, **settings)[2]
    assert "error" not in ruled, ruled
    # The features have no zero, so the setting changes nothing.
    assert _numbers(plain) == _numbers(ruled)
    assert "target_zeros_replaced" not in {w["code"] for w in ruled["data_checks"]["warnings"]}


@pytest.mark.parametrize("action", ["mean", "median", 0.01, "drop"])
def test_zeros_of_the_features_and_of_a_measured_target_still_count(action):
    frame = pd.DataFrame({"a": [0.0, 1, 2, 3], "cls": [0, 1, 0, 1]})
    choice = dict(target_cols=["cls"], indicator_cols=["a"], impute_strategy="none", drop_missing="none")
    choice.update(drop_zero="all", zero_handle=action)
    as_class = preprocess_data(frame, class_cols=["cls"], **choice)
    assert not (as_class.a == 0).any() and (as_class.cls == frame.cls.loc[as_class.index]).all()
    assert not (preprocess_data(frame, **choice).cls == 0).any()


def test_the_middle_class_of_a_column_with_a_blank_keeps_its_name():
    frame = _table()[["a", "b"]]
    frame["cls"] = pd.qcut(frame.a, 3, labels=[-1.0, 0.0, 1.0]).astype(float)
    frame.loc[0, "cls"] = np.nan
    settings = dict(FOLDS, learningCurve=True)
    plain = _run(frame, ["a", "b"], ["cls"], "RF_classifier", **settings)[2]
    settings.update(zeroHandle="mean", dropZero="all")
    assert _numbers(plain) == _numbers(_run(frame, ["a", "b"], ["cls"], "RF_classifier", **settings)[2])

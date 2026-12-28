"""False and the category 0 are not zeros of the data.

Defect of 2026-12-28 (also in 0.2.2 and 0.3.0). "Remove rows with zeros" removed each row in
which an encoded feature was False or had the category 0, because False equals 0 in pandas.
"""

import numpy as np
import pandas as pd
import pytest

from python_scripts.helpers import preprocess_data
from tests.unit.test_cleaning_agrees import _predict, _run

SCOPES = ["all", "indicator", "indicatorAndTarget"]


def _table(rows=100):
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"a": rng.normal(10, 1, rows)})
    frame["wet"] = rng.random(rows) < 0.5
    frame["site"] = rng.integers(0, 3, rows)
    frame["y"] = 3 * frame.a + 5 * frame.wet + 2 * frame.site + rng.normal(0, 0.3, rows)
    return frame


def _rows(result):
    assert "error" not in result, result
    return int(result["train_n"]) + int(result["test_n"])


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("action", ["drop", "mean", "0.01"])
def test_the_zero_setting_leaves_encoded_features_alone(scope, action):
    frame = _table()
    features = ["a", "wet", "site"]
    settings = dict(useTransformer="Yes", transformerCols=[1, 2], crossValidationType="KFold", crossValidationFolds=5)
    settings.update(learningCurve=True)
    plain = _run(frame, features, ["y"], **settings)[2]
    client, _, ruled, folder = _run(frame, features, ["y"], dropZero=scope, zeroHandle=action, **settings)
    assert _rows(ruled) == 100
    for key in ("valscore", "trainscore", "cross_validation_summary", "score_ranges", "learning_curve"):
        assert ruled.get(key) == plain.get(key), key
    # Every row of a file gets a prediction, also the rows with False and with the category 0.
    assert _predict(client, folder, frame.drop(columns="y"))[1]["Predicted_y"].notna().sum() == 100


@pytest.mark.parametrize("scope", SCOPES)
def test_a_true_false_feature_with_blanks_loses_only_what_the_blank_rule_removes(scope):
    frame = _table().drop(columns="site")
    frame["wet"] = frame.wet.astype(object)
    frame.loc[:9, "wet"] = None
    settings = dict(useTransformer="Yes", transformerCols=[1], dropMissing="indicator", imputeStrategy="none")
    assert _rows(_run(frame, ["a", "wet"], ["y"], dropZero=scope, zeroHandle="drop", **settings)[2]) == 90


@pytest.mark.parametrize("scope", SCOPES)
def test_a_true_false_column_that_is_not_encoded_removes_no_row(scope):
    frame = _table().drop(columns="site")
    assert _rows(_run(frame, ["a", "wet"], ["y"], dropZero=scope, zeroHandle="drop")[2]) == 100


@pytest.mark.parametrize("scope", SCOPES)
def test_a_measured_zero_still_removes_the_row(scope):
    frame = _table()
    frame.loc[:4, "a"] = 0.0
    settings = dict(useTransformer="Yes", transformerCols=[1, 2])
    result = _run(frame, ["a", "wet", "site"], ["y"], dropZero=scope, zeroHandle="drop", **settings)[2]
    assert _rows(result) == 95
    # The same column of whole numbers counts when it is not encoded.
    kept = preprocess_data(
        frame,
        target_cols=["y"],
        indicator_cols=["a", "site"],
        impute_strategy="none",
        drop_missing="none",
        drop_zero=scope,
        zero_handle="drop",
    )
    assert len(kept) == ((frame.a != 0) & (frame.site != 0)).sum()


def test_only_the_targets_are_read_for_the_scope_target():
    frame = _table()
    frame.loc[:4, "a"] = 0.0
    frame.loc[10:12, "y"] = 0.0
    assert _rows(_run(frame, ["a", "wet"], ["y"], dropZero="target", zeroHandle="drop")[2]) == 97

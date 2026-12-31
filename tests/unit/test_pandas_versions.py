"""Behavior that differs between pandas 2 and pandas 3 and must be the same in the application."""

import numpy as np
import pandas as pd
import pytest

from core.helpers import zeros_in_front_columns
from python_scripts.helpers import preprocess_data
from python_scripts.preprocessing.split_fill import FillPlan
from python_scripts.preprocessing.utilities import class_target, is_text_column, number_column_that_takes


@pytest.mark.parametrize("kind", [object, "string", "category"])
def test_a_text_column_is_text_in_each_type_that_pandas_gives_it(kind):
    column = pd.Series(["007", "7", None], dtype=kind)
    assert is_text_column(column) == (kind != "category")
    if kind != "category":
        assert zeros_in_front_columns(pd.DataFrame({"id": column})) == ["id"]


def test_numbers_are_not_text():
    for values in ([1, 2], [0.5, None], [True, False]):
        assert not is_text_column(pd.Series(values))


@pytest.mark.parametrize("handle, expected", [(0.01, 0.01), ("mean", 2.5), ("median", 2.5)])
def test_a_zero_in_whole_numbers_takes_a_value_with_a_fraction(handle, expected):
    frame = pd.DataFrame({"a": [0, 1, 4], "y": [1.0, 2.0, 3.0]})
    done = preprocess_data(
        frame,
        target_cols=["y"],
        indicator_cols=["a"],
        impute_strategy="none",
        drop_missing="none",
        drop_zero="all",
        zero_handle=handle,
    )
    assert done["a"].tolist() == [expected, 1, 4]
    assert frame["a"].tolist() == [0, 1, 4]


def test_the_zero_fill_of_the_training_rows_takes_a_value_with_a_fraction():
    frame = pd.DataFrame({"a": [0, 1, 4]})
    assert FillPlan(zero_strategy="mean", zero_columns=["a"]).fit(frame).transform(frame)["a"].tolist() == [2.5, 1, 4]


def test_a_whole_value_keeps_the_whole_numbers():
    column = pd.Series([0, 1])
    assert number_column_that_takes(column, 3.0).dtype == column.dtype
    assert number_column_that_takes(column, 0.5).dtype == np.float64


@pytest.mark.parametrize("kind", [object, "str"])
def test_text_classes_with_a_blank_get_numbers_in_each_type(kind):
    classes = class_target(pd.Series(["a", "b", np.nan, "a"], dtype=kind))
    assert pd.api.types.is_numeric_dtype(classes) and classes.nunique() == 3

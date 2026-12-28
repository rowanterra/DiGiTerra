"""Settings of the form that a model reads as typed, few rows in a search, and the fold scores of the workbook."""

import numpy as np
import pandas as pd
import pytest

from python_scripts.estimator_params import planned_estimator
from tests.unit.test_cleaning_agrees import _run


def _table(rows):
    rng = np.random.default_rng(13)
    frame = pd.DataFrame({"a": rng.normal(5, 1, rows), "b": rng.normal(0, 2, rows)})
    frame["y"] = 2 * frame.a + frame.b + rng.normal(0, 0.2, rows)
    frame["site"] = [f"s{i % 4}" for i in range(rows)]
    return frame


@pytest.mark.parametrize("search", ["bayesian", "randomized", "grid"])
@pytest.mark.parametrize("split", [{}, {"splitMethod": "group", "splitColumn": 3}])
def test_a_search_for_neighbors_with_few_rows_ends(search, split):
    settings = dict(hyperparameterSearch=search, searchCVFolds=4, searchNIter=12, crossValidationFolds=3)
    result = _run(_table(18), ["a", "b"], ["y"], "K-Nearest", crossValidationType="KFold", **settings, **split)[2]
    assert "error" not in result, result
    # No setting of the search and no fold of the cross-validation is without a score.
    assert "left out" not in str(result)
    assert not [r for r in result["cross_validation_summary"] if "without a fit" in str(r["Metric"])]


def test_the_fold_scores_have_the_sign_of_the_summary():
    _, _, result, folder = _run(_table(60), ["a", "b"], ["y"], crossValidationType="KFold", crossValidationFolds=4)
    assert "error" not in result, result
    book = pd.read_excel(folder / "cross_validation.xlsx", sheet_name=None)
    mean = book["Summary"].set_index("Metric")["Mean"]
    for name in ("r2", "rmse", "mae"):
        assert book["Fold Scores"][f"test_{name}"].mean() == pytest.approx(mean[name])
    assert (book["Fold Scores"][["test_rmse", "test_mae"]] > 0).all(axis=None)


@pytest.mark.parametrize("field, columns", [("transformerCols", [11]), ("stratifyColumn", 11)])
def test_a_letter_outside_the_file_is_named(field, columns):
    settings = {"transformerCols": {"useTransformer": "Yes"}, "stratifyColumn": {"stratifyBool": True}}[field]
    result = _run(_table(40), ["a", "b"], ["y"], **{field: columns}, **settings)[2]
    assert "column L, which the file does not have" in result["error"]


@pytest.mark.parametrize(
    "model, field, name",
    [
        ("SVC_classifier", "SVCClassWeight", "class_weight"),
        ("Logistic_classifier", "Class_LogisticClassWeight", "class_weight"),
        ("Perceptron", "PerceptronClassWeight", "class_weight"),
    ],
)
def test_class_weights_typed_as_a_dictionary_and_left_blank(model, field, name):
    typed = planned_estimator(model, {field: "{0: 1, 1: 3}"}, True)
    assert typed.get_params()[name] == {0: 1, 1: 3}
    assert planned_estimator(model, {field: ""}, True).get_params()[name] is None
    assert planned_estimator(model, {field: "balanced"}, True).get_params()[name] == "balanced"


def test_the_categories_of_naive_bayes_are_never_fewer_than_the_file_has():
    frame = pd.DataFrame({"code": [0, 1, 2, 3, 4] * 12, "other": [0, 1, 1] * 20})
    frame["kind"] = np.where(frame.code > 2, "high", "low")
    for typed, used in ((1, 5), (9, 9)):
        result = _run(
            frame,
            ["code", "other"],
            ["kind"],
            "CategoricalNB_classifier",
            scaler="none",
            nonreq=True,
            hyperparameters={"min_category_count": typed},
        )
        assert "error" not in result[2], result[2]
        assert result[1]["model"].get_params()["min_categories"] == used


def test_a_search_with_more_folds_than_rows_of_a_class_states_the_number():
    frame = _table(24)
    frame["kind"] = [f"k{i % 12}" for i in range(24)]
    settings = dict(hyperparameterSearch="randomized", searchCVFolds=5, searchNIter=3, testSize=0.5)
    result = _run(frame, ["a", "b"], ["kind"], "RF_classifier", **settings)[2]
    assert "The hyperparameter search uses 5 folds. The largest class has" in result["error"], result["error"]

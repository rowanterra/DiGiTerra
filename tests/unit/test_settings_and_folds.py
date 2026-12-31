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
    for name in ("R²", "RMSE", "MAE"):
        assert book["Fold Scores"][name].mean() == pytest.approx(mean[name])
    assert (book["Fold Scores"][["RMSE", "MAE"]] > 0).all(axis=None)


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


def test_a_blank_hidden_layer_before_a_filled_one_stops_the_run():
    """The third size became the second layer, with no note, before 0.4.0."""
    from python_scripts.model_registry import get_model_kwargs

    sizes = {"hidden_layer_sizes1": "50", "hidden_layer_sizes2": "", "hidden_layer_sizes3": "10"}
    for name in ("MLP", "MLP_classifier"):
        with pytest.raises(ValueError, match="A hidden layer is blank"):
            get_model_kwargs(name, sizes, False, 1)
        assert get_model_kwargs(name, {"hidden_layer_sizes1": "50"}, False, 1)["hidden_layer_sizes"] == (50,)


@pytest.mark.parametrize("text, value", [("2", 2), ("0.5", 0.5), ("sqrt", "sqrt"), ("", None)])
def test_max_features_of_gradient_boosting_takes_a_number(text, value):
    from python_scripts.model_registry import get_model_kwargs

    settings = get_model_kwargs("gradient_boosting", {"GBMaxFeatrues": text}, True, 1)
    assert settings.get("max_features") == value and type(settings.get("max_features")) is type(value)


def test_a_class_of_one_row_in_quadratic_discriminant_analysis_has_a_plain_message():
    import numpy as np
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    from core.files import error_text

    rows = np.random.default_rng(0).normal(size=(11, 2))
    with pytest.raises(Exception) as error:
        QuadraticDiscriminantAnalysis().fit(rows, [0] * 5 + [1] * 5 + [2])
    assert "only one" in error_text(error.value) and "another model" in error_text(error.value)


@pytest.mark.parametrize(
    "name, key, typed, value",
    [
        ("Bagging", "max_samples", "1", 1.0),
        ("Bagging_classifier", "max_features", 1, 1.0),
        ("RF", "max_features", "1", 1.0),
        ("ExtraTrees", "max_features", "1.0", 1.0),
        ("RF", "max_samples", "1", 1.0),
        ("Bagging", "max_features", "2", 2),
        ("RF_classifier", "max_features", "1", 1),
        ("DecisionTree", "max_features", "1", 1),
    ],
)
def test_one_means_all_where_the_field_shows_one_point_zero(name, key, typed, value):
    """JavaScript writes the default 1.0 as 1, which scikit-learn reads as one feature or one row."""
    from python_scripts.estimator_params import planned_estimator

    for form, page in (({key: typed}, None), (None, {key: typed})):
        got = planned_estimator(name, form, estimator_params=page).get_params()[key]
        assert got == value and type(got) is type(value)

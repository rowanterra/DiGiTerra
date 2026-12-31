"""Class names stay as the file has them, and a failed cross-validation keeps the run.

The problems were found by a check of random settings on 2026-12-28.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.files import plain_library_message
from core.helpers import read_table_bounded
from python_scripts.app_prediction import _as_the_model_names_it
from python_scripts.reporting.bundle import render_model_card
from tests.unit.test_class_zero_and_unused_text import FOLDS, _table
from tests.unit.test_cleaning_agrees import _predict, _run

PADDED = np.array(["001", "002", "010"])


def _padded():
    frame = _table()[["a", "b"]]
    frame["k"] = PADDED[(frame.a > 9).astype(int) + (frame.a > 12)]
    return frame


def _read(frame, path):
    frame.to_excel(path, index=False) if path.suffix == ".xlsx" else frame.to_csv(path, index=False)
    return read_table_bounded(str(path), max_cells=0, max_frame_mb=0)


@pytest.mark.parametrize("suffix", [".csv", ".xlsx"])
@pytest.mark.parametrize("blank_in_training", [False, True])
@pytest.mark.parametrize("blank_in_new_rows", [False, True])
def test_padded_classes_are_scored_under_their_names(tmp_path, suffix, blank_in_training, blank_in_new_rows):
    training, rows = _padded(), _padded()
    if blank_in_training:
        training.loc[4, "k"] = None
    if blank_in_new_rows:
        rows.loc[7, "k"] = None
    table = _read(training, tmp_path / f"t{suffix}")
    client, _, result, folder = _run(table, ["a", "b"], ["k"], "Logistic_classifier")
    body, _ = _predict(client, folder, rows)
    check = body["check"]
    text = pd.read_csv(folder / body["results_file"], dtype=str) if "results_file" in body else None
    assert check["labels"] == list(PADDED)
    assert check["n"] == 120 - blank_in_new_rows
    if text is not None:
        assert set(text["Predicted_k"]) <= set(PADDED)
        both = text.dropna(subset=["k"])
        assert check["accuracy"] == pytest.approx((both["Predicted_k"] == both["k"]).mean())
    assert check["accuracy"] > 0.8
    assert set(body["summary"][0]["value_counts"][i]["value"] for i in range(3)) == set(PADDED)


@pytest.mark.parametrize("blank_in_training", [False, True])
@pytest.mark.parametrize("blank_in_new_rows", [False, True])
def test_number_classes_match_with_a_blank_in_either_file(blank_in_training, blank_in_new_rows):
    training, rows = _table()[["a", "b", "cls"]], _table()[["a", "b", "cls"]]
    if blank_in_training:
        training.loc[4, "cls"] = np.nan
    if blank_in_new_rows:
        rows.loc[7, "cls"] = np.nan
    client, _, _, folder = _run(training, ["a", "b"], ["cls"], "Logistic_classifier")
    check = _predict(client, folder, rows)[0]["check"]
    assert len(check["labels"]) == 2 and check["accuracy"] > 0.75


def test_a_padded_name_is_not_a_number():
    assert _as_the_model_names_it("1", ["001", "2"]) == "1"
    assert _as_the_model_names_it("001", ["1"]) == "001"
    assert _as_the_model_names_it("1.0", ["001", "1"]) == "1"
    assert _as_the_model_names_it("1", ["1.0", "0.0"]) == "1.0"
    assert _as_the_model_names_it("clay", ["sand"]) == "clay"


def test_excel_true_and_false_with_a_blank_read_as_in_a_csv_file(tmp_path):
    frame = pd.DataFrame({"wet": [True, False, None, True], "n": [1, 0, None, 1], "all": [True, False, True, True]})
    excel, text = _read(frame, tmp_path / "a.xlsx"), _read(frame, tmp_path / "a.csv")
    assert list(excel.wet.dropna()) == list(text.wet.dropna()) == [True, False, True]
    assert all(isinstance(v, bool) for v in excel.wet.dropna())
    assert excel.n.dtype == float and excel["all"].dtype == bool


def test_a_run_keeps_its_model_when_every_fold_fails():
    frame = _table()[["a", "b"]]
    frame["u"], frame["v"] = frame.a, frame.a * 2
    frame["k"] = np.where(frame.a > 9, "A", "B")
    settings = dict(FOLDS, featureSelectionMethod="SelectKBest", featureSelectionK=1)
    client, store, result, folder = _run(frame, ["a", "u", "v", "b"], ["k"], "QDA_classifier", **settings)
    assert "error" not in result and float(result["accuracy"]) > 0.9
    assert store["model"] is not None and _predict(client, folder, frame)[0]["check"]["accuracy"] > 0.9
    note = {w["code"]: w["message"] for w in result["data_checks"]["warnings"]}["cross_validation_failed"]
    assert "features that repeat each other" in note
    assert not any(part in note for part in ("Traceback", "File ", ".."))
    assert not result.get("cross_validation_summary")
    assert result["run_history"][-1]["cross_validation"].endswith("no scores")
    assert "Cross-validation gave no scores" in (folder / "model_card.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("kind", ["StratifiedKFold", "RepeatedStratifiedKFold", "StratifiedShuffleSplit"])
def test_a_numeric_target_states_plain_folds(kind):
    settings = dict(crossValidationFolds=3, modelingMode="advanced")
    plain = _run(_table(), ["a", "b"], ["y"], crossValidationType="KFold", **settings)[2]
    _, store, result, _ = _run(_table(), ["a", "b"], ["y"], crossValidationType=kind, **settings)
    assert result["cross_validation_summary"] == plain["cross_validation_summary"]
    assert store["last_training_request"]["crossValidationType"] == "KFold"
    assert result["run_history"][-1]["cross_validation"] == "KFold, 3 folds"
    assert "cross_validation_type_changed" in {w["code"] for w in result["data_checks"]["warnings"]}
    assert "cross_validation_type_changed" not in {w["code"] for w in plain["data_checks"]["warnings"]}
    classes = _run(_table(), ["a", "b"], ["cls"], "Logistic_classifier", crossValidationType=kind, **settings)[2]
    assert classes["run_history"][-1]["cross_validation"].startswith(kind)


def test_k_means_with_one_test_row_in_each_cluster_has_no_test_score():
    frame = _table(30)[["a", "b", "c"]]
    frame["site"] = ["s1"] * 27 + ["s2"] * 3
    frame.loc[27:, ["a", "b", "c"]] = [[0, 0, 0], [50, 50, 50], [100, 0, 100]]
    frame.loc[:2, ["a", "b", "c"]] = [[0, 0, 0], [50, 50, 50], [100, 0, 100]]
    settings = dict(splitMethod="group", splitColumn=3, testSize="0.1", n_clusters=3)
    for seed in range(4):
        result = _run(frame, ["a", "b", "c"], [], "kmeans", seedValue=seed, **settings)[2]
        assert "error" not in result, result


@pytest.mark.parametrize("model", ["agglo", "kmeans", "birch"])
def test_few_training_rows_give_clusters_without_a_score(model):
    """Each training row can be a cluster of its own, and the suggestion of a number of clusters stopped the run."""
    frame = pd.DataFrame({"a": [0.0, 10, 20, 30, 1], "b": [0.0, 5, -5, 9, 1]})
    _, store, result, _ = _run(frame, ["a", "b"], [], model, testSize="0.2", hyperparameters={"n_clusters": 4})
    assert "error" not in result, result
    assert store["model"] is not None


def test_messages_of_a_library_are_plain():
    assert "smaller Nu" in plain_library_message("specified nu is infeasible")
    not_finite = "The dual coefficients or intercepts are not finite. The input data may contain large values."
    assert "smaller Nu" in plain_library_message(not_finite)
    assert "Select a scaler" in plain_library_message("array must not contain infs or NaNs")
    assert plain_library_message("The file is empty.") == "The file is empty."
    few = plain_library_message("n_samples=6 should be >= n_clusters=8.")
    assert "8 clusters" in few and "only 6 training rows are left" in few
    for text in (
        "The number of classes has to be greater than one; got 1 class",
        "This solver needs samples of at least 2 classes in the data, but the data contains only one class: 0",
    ):
        assert "Only one class of the target is left in the training rows" in plain_library_message(text)
    card = render_model_card({"metrics": {"valscore": "nan", "valrmse": "1.2"}, "model": {}, "data": {}})
    assert ">nan<" not in card and "not defined" in card


HUBER = "HuberRegressor convergence failed: l-BFGS-b solver terminated with ABNORMAL: "


def test_a_huber_fit_without_a_result_gets_a_plain_message(monkeypatch):
    """Whether the solver stops depends on the computer, so the test raises the error of scikit-learn itself."""
    from sklearn.linear_model import HuberRegressor

    def stop(self, *args, **kwargs):
        raise ValueError(HUBER)

    monkeypatch.setattr(HuberRegressor, "fit", stop)
    for search in ("none", "grid"):
        _, _, result, _ = _run(_table(), ["a", "b"], ["y"], "Huber", hyperparameterSearch=search, searchCVFolds=3)
        assert "Codes for missing values" in result["error"], result["error"]
        assert "l-BFGS" not in result["error"]


@pytest.mark.parametrize("model, name", [("MultinomialNB", "Multinomial"), ("ComplementNB", "Complement")])
@pytest.mark.parametrize("search", ["none", "grid"])
def test_negative_features_of_a_count_model_get_a_plain_message(model, name, search):
    frame = _table()
    frame["a"] = frame["a"] - 100
    settings = {"hyperparameterSearch": search, "searchCVFolds": 3}
    _, _, result, _ = _run(frame, ["a", "b"], ["cls"], f"{model}_classifier", scaler="none", **settings)
    assert result["error"].startswith(f"{name} Naive Bayes takes feature values of 0 or more"), result["error"]
    # The remedy that the message names works with each scaler of the main page.
    for scaler in ("standard", "quantile", "robust"):
        _, _, result, _ = _run(frame, ["a", "b"], ["cls"], f"{model}_classifier", scaler=scaler, **settings)
        assert "error" not in result, result


@pytest.mark.parametrize("model, setting", [("HistGradientBoosting", "loss"), ("RF", "criterion")])
def test_the_poisson_message_names_scalers_of_the_page_that_work(model, setting):
    frame = _table()
    frame["y"] = np.exp(frame["y"] / frame["y"].abs().max())
    settings = {"hyperparameters": {setting: "poisson"}}
    _, _, result, _ = _run(frame, ["a", "b"], ["y"], model, scaler="standard", **settings)
    assert result["error"].startswith(f"The Poisson {setting} takes a target of 0 or more"), result["error"]
    page = Path("templates/index.html").read_text(encoding="utf-8")
    choices = page.split('id="scaler">')[1].split("</select>")[0]
    for scaler in ("none", "quantile"):
        assert scaler.capitalize() in result["error"] and f'value="{scaler}"' in choices
        _, _, result_of_remedy, _ = _run(frame, ["a", "b"], ["y"], model, scaler=scaler, **settings)
        assert "error" not in result_of_remedy, result_of_remedy


@pytest.mark.parametrize("model, target", [("RF", "y"), ("GradientBoosting_classifier", "cls")])
def test_a_value_above_the_limit_of_a_tree_gets_a_plain_message(model, target):
    frame = _table()
    frame.loc[[3, 50], "b"] = 1e90
    _, _, result, _ = _run(frame, ["a", "b"], [target], model, scaler="none")
    assert "too large for this model" in result["error"], result["error"]
    _, _, result, _ = _run(frame, ["a", "b"], [target], model, scaler="standard")
    assert "error" not in result, result


@pytest.mark.parametrize("settings", [{}, {"hyperparameterSearch": "grid", "searchCVFolds": 3}])
def test_a_solver_of_the_quantile_model_without_a_result_gets_a_plain_message(settings):
    frame = _table()
    frame.loc[[3, 50], "b"] = 1e30
    _, _, result, _ = _run(frame, ["a", "b"], ["y"], "Quantile", scaler="none", **settings)
    assert result["error"].startswith("The solver of Quantile Regressor found no result"), result["error"]
    _, _, result, _ = _run(frame, ["a", "b"], ["y"], "Quantile", scaler="standard", **settings)
    assert "error" not in result, result


def test_a_copied_feature_in_quadratic_discriminant_analysis_gets_a_plain_message():
    frame = _table()
    frame["copy"] = frame["a"] * 3
    features = ["a", "b", "copy"]
    _, _, result, _ = _run(frame, features, ["cls"], "QDA_classifier")
    assert "features that repeat each other" in result["error"] and "Reg Param" in result["error"], result["error"]
    settings = {"modelingMode": "advanced", "estimatorParams": {"reg_param": 0.1}}
    _, _, result, _ = _run(frame, features, ["cls"], "QDA_classifier", **settings)
    assert "error" not in result, result

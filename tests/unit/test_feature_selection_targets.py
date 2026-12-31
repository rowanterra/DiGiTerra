"""Feature selection with several targets reads each target, and each one counts equally."""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectKBest, f_regression

from python_scripts.preprocessing.feature_selection import _mean_f_score, apply_feature_selection
from python_scripts.reporting.run_code import build_run_code
from tests.unit.test_cleaning_agrees import _run

METHODS = ["SelectKBest", "RFE", "SelectFromModel"]


def _table(n=120):
    """y follows a, z follows d, and the other columns are noise. y has far larger numbers than z."""
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(rng.normal(size=(n, 6)), columns=list("abcdef"))
    frame["y"] = 10000 * (frame.a + 0.05 * rng.normal(size=n))
    frame["z"] = frame.d + 0.3 * rng.normal(size=n)
    return frame


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("targets", [["y", "z"], ["z", "y"]])
def test_the_feature_of_each_target_is_selected_in_either_order(method, targets):
    frame = _table()
    X = frame[list("abcdef")]
    kept, test, _ = apply_feature_selection(X.iloc[:90], X.iloc[90:], frame[targets].iloc[:90], method, 2)
    assert set(kept.columns) == {"a", "d"} and list(test.columns) == list(kept.columns)


@pytest.mark.parametrize("method", METHODS)
def test_one_target_in_a_table_selects_as_a_column_does(method):
    frame = _table()
    X = frame[list("abcdef")]
    column, _, _ = apply_feature_selection(X, X, frame["y"], method, 3)
    table, _, _ = apply_feature_selection(X, X, frame[["y"]], method, 3)
    assert list(column.columns) == list(table.columns)


def test_the_joint_score_ranks_one_target_as_the_f_test_does():
    frame = _table()
    X = frame[list("abcdef")].to_numpy()
    score = _mean_f_score(X, frame[["y"]].to_numpy())
    assert np.array_equal(np.argsort(score), np.argsort(f_regression(X, frame["y"])[0]))
    squared = np.mean([[np.corrcoef(x, frame[t])[0, 1] ** 2 for x in X.T] for t in ("y", "z")], axis=0)
    np.testing.assert_allclose(_mean_f_score(X, frame[["y", "z"]].to_numpy()), squared, atol=1e-12)
    # A target that is a copy of a feature has an F value without a limit.
    copied = _mean_f_score(X, np.column_stack([X[:, 0], frame["z"]]))
    assert np.isfinite(copied).all() and copied.argmax() == 0
    assert SelectKBest(_mean_f_score, k=2).fit(X, frame[["y", "z"]].to_numpy()).get_support().tolist()[0]


@pytest.mark.parametrize("method", METHODS)
def test_a_run_with_two_targets_scores_both(method):
    settings = dict(featureSelectionMethod=method, featureSelectionK=2, modelingMode="advanced")
    _, store, result, _ = _run(_table(), list("abcdef"), ["y", "z"], **settings)
    assert "error" not in result, result
    assert set(result["feature_selection_info"]["selected_features"]) == {"a", "d"}
    assert float(result["valscore"]) > 0.7


@pytest.mark.parametrize("empty", [None, ""])
@pytest.mark.parametrize("method", METHODS)
def test_an_empty_number_of_features_selects_ten(method, empty):
    rng = np.random.default_rng(5)
    names = [f"x{i}" for i in range(14)]
    frame = pd.DataFrame(rng.normal(size=(90, 14)), columns=names)
    frame["y"] = frame.x0 + frame.x1 + 0.1 * rng.normal(size=90)
    settings = dict(featureSelectionMethod=method, featureSelectionK=empty, modelingMode="advanced")
    _, _, result, folder = _run(frame, names, ["y"], **settings)
    info = result["feature_selection_info"]
    workbooks = [pd.ExcelFile(path) for path in folder.glob("*.xlsx")]
    sheet = next(book.parse("Feature Selection") for book in workbooks if "Feature Selection" in book.sheet_names)
    if method == "SelectFromModel":  # it reads no number, so the results state none
        assert info["k_requested"] is None and "K requested" not in set(sheet["Property"])
        assert 0 < info["selected_count"] < 14
    else:
        assert info["k_requested"] == info["selected_count"] == 10
        assert dict(zip(sheet["Property"], sheet["Value"], strict=True))["K requested"] == 10


@pytest.mark.parametrize("wrong", [0, -3, "many"])
def test_a_number_of_features_below_one_is_refused(wrong):
    settings = dict(featureSelectionMethod="RFE", featureSelectionK=wrong, modelingMode="advanced")
    _, _, result, _ = _run(_table(), list("abcdef"), ["y"], **settings)
    assert "Number of Features (K) must be" in result["error"]
    # Without feature selection the number has no effect.
    settings["featureSelectionMethod"] = "none"
    assert "error" not in _run(_table(), list("abcdef"), ["y"], **settings)[2]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("targets", [["y", "z"], ["z", "y"]])
def test_first_target_only_selects_as_a_run_with_that_target_alone(method, targets):
    settings = dict(featureSelectionMethod=method, featureSelectionK=2, modelingMode="advanced")
    alone = _run(_table(), list("abcdef"), targets[:1], **settings)[2]["feature_selection_info"]
    assert "targets" not in alone
    first = _run(_table(), list("abcdef"), targets, featureSelectionTargets="first", **settings)[2]
    assert first["feature_selection_info"]["selected_features"] == alone["selected_features"]
    assert first["feature_selection_info"]["targets"] == f"First target only ({targets[0]})"
    # The next run in the same process has its own choice again.
    both = _run(_table(), list("abcdef"), targets, **settings)[2]["feature_selection_info"]
    assert both["targets"] == "All targets equally" and set(both["selected_features"]) == {"a", "d"}


@pytest.mark.parametrize(
    "choice, words", [("all", "All targets equally"), ("first", "First target only (y)"), (None, "All targets equally")]
)
def test_the_choice_is_stated_wherever_the_run_is_described(choice, words):
    settings = dict(featureSelectionMethod="SelectKBest", featureSelectionK=2, modelingMode="advanced")
    if choice:
        settings["featureSelectionTargets"] = choice
    client, store, result, folder = _run(_table(), list("abcdef"), ["y", "z"], **settings)
    sheet = pd.read_excel(folder / "model_performance.xlsx", sheet_name="Feature Selection")
    assert dict(zip(sheet["Property"], sheet["Value"], strict=True))["Targets"] == words
    assert words in (folder / "model_card.html").read_text(encoding="utf-8")
    listed = f"SelectKBest, {words[0].lower()}{words[1:]}"
    assert result["run_history"][-1]["feature_selection"] == listed
    assert any(listed in reason for reason in build_run_code(store)["reasons"])


def test_an_unknown_choice_is_refused_and_one_target_has_none():
    settings = dict(featureSelectionMethod="RFE", featureSelectionK=2, modelingMode="advanced")
    refused = _run(_table(), list("abcdef"), ["y", "z"], featureSelectionTargets="second", **settings)[2]
    assert "Targets for Feature Selection must be" in refused["error"]
    one = _run(_table(), list("abcdef"), ["y"], featureSelectionTargets="first", **settings)[2]
    assert "targets" not in one["feature_selection_info"] and one["run_history"][-1]["feature_selection"] == "RFE"

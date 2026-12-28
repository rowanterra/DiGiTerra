"""The model reads the columns that a person selected, and the results name the graphics of the run."""

import numpy as np
import pandas as pd
import pytest

from tests.unit.test_cleaning_agrees import _predict, _run


def _table(rows=90):
    rng = np.random.default_rng(6)
    frame = pd.DataFrame({"a": rng.normal(5, 1, rows), "b": rng.normal(0, 2, rows), "c": rng.normal(0, 1, rows)})
    frame["rock"] = np.where(frame.c > 0, "u", "v")
    frame["y"] = 2 * frame.a + frame.b + 3 * (frame.c > 0) + rng.normal(0, 0.2, rows)
    frame["kind"] = np.where(frame.a + frame.c > 5, "high", "low")
    return frame


def _notes(result):
    return {w["code"]: w for w in result["data_checks"]["warnings"]}


@pytest.mark.parametrize("target, model", [("y", "Ridge"), ("kind", "Logistic_classifier"), (None, "kmeans")])
def test_a_category_column_outside_the_features_stays_out_of_the_model(target, model):
    frame = _table()
    targets = [target] if target else []
    settings = dict(crossValidationType="None" if target is None else "KFold")
    plain = _run(frame, ["a", "b"], targets, model, **settings)[2]
    client, store, result, folder = _run(
        frame, ["a", "b"], targets, model, useTransformer="Yes", transformerCols=[3], **settings
    )
    assert "error" not in result, result
    for key in ("valscore", "accuracy", "train_silhouette", "cross_validation_summary"):
        assert result.get(key) == plain.get(key)
    assert _notes(result)["category_not_a_feature"]["columns"] == ["rock"]
    assert "category_not_a_feature" not in _notes(plain)
    assert store["feature_order"] == ["a", "b"]
    # A file without the column is predicted.
    _predict(client, folder, frame[["a", "b"]])


def test_a_selected_category_column_is_read_and_the_other_one_is_named():
    frame = _table()
    frame["site"] = np.where(frame.b > 0, "n", "s")
    features = ["a", "b", "rock"]
    position = list(frame).index
    one = _run(frame, features, ["y"], useTransformer="Yes", transformerCols=[position("rock")])[2]
    both = _run(frame, features, ["y"], useTransformer="Yes", transformerCols=[position("rock"), position("site")])[2]
    assert one["valscore"] == both["valscore"]
    assert _notes(both)["category_not_a_feature"]["columns"] == ["site"]


def test_a_column_that_is_named_twice_counts_once():
    frame = _table()
    settings = dict(useTransformer="Yes")
    plain = _run(frame, ["a", "rock"], ["y"], transformerCols=[3], **settings)[2]
    twice = _run(frame, ["a", "a", "rock"], ["y", "y"], transformerCols=[3, 3], **settings)[2]
    assert "error" not in twice, twice
    assert twice["valscore"] == plain["valscore"]


def test_the_target_as_a_category_column_is_left_out():
    result = _run(_table(), ["a", "b"], ["y"], useTransformer="Yes", transformerCols=[4])[2]
    assert _notes(result)["category_not_a_feature"]["columns"] == ["y"]


@pytest.mark.parametrize(
    "model, features, settings, missing",
    [
        ("kmeans", ["a", "b"], {}, set()),
        ("dbscan", ["a", "b"], {}, {"cluster_pca_test"}),
        ("kmeans", ["a"], {}, {"cluster_pca_train", "cluster_pca_test"}),
    ],
)
def test_the_result_names_the_graphics_that_the_run_has(model, features, settings, missing):
    _, store, result, folder = _run(_table(), features, [], model, **settings)
    assert "error" not in result, result
    names = {"cluster_pca_train", "cluster_pca_test", "cluster_sizes"}
    assert names - set(result["graphics"]) == missing
    assert all((folder / f"{name}.png").exists() for name in result["graphics"])
    assert (folder / store["training_visualization"]).exists()

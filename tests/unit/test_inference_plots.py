"""Inference plots: feature-space map and predicted against measured values."""

import json

import numpy as np
import pandas as pd

from python_scripts.plotting.plot_feature_map import MAP_FILE, plot_feature_map, project_rows, write_training_map
from python_scripts.plotting.visualize_predictions import plot_inference_pred_vs_actual


def _frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.normal(size=n)})
    y = pd.DataFrame({"t": X["a"] * 2 + rng.normal(scale=0.1, size=n)})
    return X, y


def test_training_map_projects_training_rows_onto_their_own_coordinates(tmp_path):
    X, y = _frame()
    write_training_map(X, y, tmp_path)
    record = json.loads((tmp_path / MAP_FILE).read_text())
    assert record["columns"] == ["a", "b", "c"]
    assert record["target_kind"] == "numeric"
    xy, idx = project_rows(record, X)
    assert np.allclose(xy, np.asarray(record["coords"]))
    assert list(idx) == list(X.index)


def test_training_map_needs_two_numeric_features(tmp_path):
    (tmp_path / MAP_FILE).write_text("{}")
    write_training_map(pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}), None, tmp_path)
    assert not (tmp_path / MAP_FILE).exists()


def test_feature_map_draws_new_rows_and_skips_blank_rows(tmp_path):
    X, y = _frame()
    write_training_map(X, y.assign(t=y["t"].astype(str).str[:1]), tmp_path)
    new = X.head(5).copy()
    new.loc[new.index[0], "b"] = np.nan
    out = plot_feature_map(tmp_path / MAP_FILE, new, pd.Series([False, True, False, False, False]), tmp_path / "m.png")
    assert out is not None and out.exists()
    record = json.loads((tmp_path / MAP_FILE).read_text())
    assert len(project_rows(record, new)[0]) == 4


def test_pred_vs_measured_plot_with_and_without_measured_values(tmp_path):
    rng = np.random.default_rng(1)
    tr, te = rng.normal(size=40), rng.normal(size=10)
    pred = rng.normal(size=8)
    measured = pred + 0.1
    measured[:3] = np.nan
    for name, kw in {
        "blind.png": {},
        "measured.png": {"inference_measured": measured, "inference_lower": pred - 0.5, "inference_upper": pred + 0.5},
    }.items():
        plot_inference_pred_vs_actual(tr, tr, te, te, pred, "t", "", "Model", tmp_path / name, **kw)
        assert (tmp_path / name).stat().st_size > 1000

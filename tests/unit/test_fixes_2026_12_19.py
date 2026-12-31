"""Regression tests for the audit of 2026-12-19.

Each test replays one probe of the audit: a plot that was written wrong, a value the
pipeline changed without a record, or a data file that trained with no finding.
"""

import importlib
import warnings

import numpy as np
import pandas as pd
import pytest

from python_scripts.preprocessing import repairs
from python_scripts.preprocessing.guardrails import overfit_finding, run_guardrails

warnings.filterwarnings("ignore")


def _frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = np.exp(2 * X["a"] + rng.normal(scale=0.3, size=n))
    return rng, X, y


def _codes(report, severity=None):
    return {f.code for f in report.findings if severity is None or f.severity == severity}


def test_monotonic_copy_of_the_target_is_blocked():
    _, X, y = _frame()
    df = X.copy()
    df["leak"] = y**3
    df["y"] = y
    report = run_guardrails(df, ["a", "b", "c", "d", "leak"], ["y"], "regression")
    assert "target_leakage" in _codes(report, "block")
    assert "rank correlation" in report.block_message()


def test_repeated_measurements_are_reported_as_near_duplicates():
    rng, X, _ = _frame()
    base = X.iloc[:30]
    df = pd.concat([base + rng.normal(scale=1e-3, size=base.shape) for _ in range(10)], ignore_index=True)
    df["y"] = np.tile(rng.normal(size=30), 10) + rng.normal(scale=0.01, size=300)
    report = run_guardrails(df, list("abcd"), ["y"], "regression")
    assert "near_duplicate_rows" in _codes(report, "warn")


@pytest.mark.parametrize("name", ["diabetes.csv", "synthetic_regression.csv", "breast_cancer.csv", "wine.csv"])
def test_example_files_have_no_near_duplicate_finding(name):
    df = pd.read_csv(f"examples/{name}")
    cols = list(df.columns)
    task = "regression" if name in ("diabetes.csv", "synthetic_regression.csv") else "classification"
    report = run_guardrails(df, cols[:-1], [cols[-1]], task)
    assert "near_duplicate_rows" not in _codes(report)
    assert _codes(report, "block") == set()


def test_more_features_than_training_rows_is_reported():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(40, 200)), columns=[f"f{i}" for i in range(200)])
    df["y"] = rng.normal(size=40)
    report = run_guardrails(df, [f"f{i}" for i in range(200)], ["y"], "regression")
    assert "more_features_than_rows" in _codes(report, "warn")


def test_skewed_positive_target_is_reported():
    _, X, y = _frame()
    df = X.copy()
    df["y"] = y
    report = run_guardrails(df, list("abcd"), ["y"], "regression")
    assert "skewed_target" in _codes(report, "warn")
    assert _codes(report, "block") == set()


def test_infinite_and_very_large_values_block_and_name_the_column():
    _, X, y = _frame()
    df = X.copy()
    df["y"] = y
    df.loc[3, "a"] = np.inf
    df.loc[4, "b"] = 1e308
    report = run_guardrails(df, list("abcd"), ["y"], "regression")
    finding = next(f for f in report.blocking if f.code == "non_finite_values")
    assert finding.columns == ["a", "b"]
    assert "'a' (1 value)" in finding.message


def test_infinite_value_blocks_a_clustering_run():
    _, X, _ = _frame()
    X.loc[0, "c"] = -np.inf
    report = run_guardrails(X, list("abcd"), [], "cluster")
    assert "non_finite_values" in _codes(report, "block")


def test_overfit_finding_needs_a_regression_gap_above_the_margin():
    assert overfit_finding("0.797", "0.058", "regression").code == "train_test_gap"
    assert overfit_finding("0.90", "0.85", "regression") is None
    assert overfit_finding("0.99", "0.10", "classification") is None
    assert overfit_finding(None, "x", "regression") is None
    assert overfit_finding("-1.107", "-1.441", "regression") is None, "the training rows are not followed either"


def test_repairs_record_keeps_each_message_once():
    record = repairs.start_repairs()
    repairs.note_repair("one")
    repairs.note_repair("one")
    repairs.note_repair("two")
    assert record == ["one", "two"]
    assert repairs.get_repairs() == ["one", "two"]


def test_wide_noise_run_reports_the_gap_and_an_empty_repairs_list():
    from python_scripts.app_model_training import run_model_training
    from python_scripts.preprocessing.progress_tracker import get_result, remove_tracker
    from tests.unit.test_pipelines import BASE

    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(40, 200)), columns=[f"f{i}" for i in range(200)])
    df["y"] = rng.normal(size=40)
    payload = dict(BASE, indicators=list(range(200)), predictors=[200], models="DecisionTree")
    sid = "audit-wide-noise"
    try:
        run_model_training(sid, payload, "store", lambda _sid: {"data": df})
        result = get_result(sid)
    finally:
        remove_tracker(sid)
    assert "error" not in result, result.get("error")
    codes = {f["code"] for f in result["data_checks"]["warnings"]}
    assert {"more_features_than_rows", "train_test_gap"} <= codes
    assert result["data_checks"]["repairs"] == []


def test_partial_dependence_names_every_panel_in_data_units(tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler

    # The package exports the function under the module's name, so the module is fetched by path.
    module = importlib.import_module("python_scripts.plotting.plot_partial_dependence")

    monkeypatch.setattr(module, "VIS_DIR", tmp_path)
    df = pd.read_csv("examples/diabetes_example.csv")
    X, y = df.drop(columns=["progression"]), df["progression"]
    scaler = StandardScaler().fit(X)
    Xs = pd.DataFrame(scaler.transform(X), columns=X.columns)
    model = RandomForestRegressor(n_estimators=10, random_state=0).fit(Xs, y)
    names = ["bmi", "ltg", "bp", "age", "glu"]
    disp = module.plot_partial_dependence(
        model, Xs, features=names, model_name="RF", feature_names=list(X.columns), grid_resolution=10, x_scaler=scaler
    )
    axes = [a for a in np.ravel(disp.axes_) if a is not None]
    assert [a.get_xlabel() for a in axes] == names
    assert all(a.xaxis.label.get_visible() for a in axes)
    # The label of each tick is the bmi at that place, and the bmi values are round.
    places, texts = axes[0].get_xticks(), [t.get_text() for t in axes[0].get_xticklabels()]
    j = list(X.columns).index("bmi")
    in_units = places * scaler.scale_[j] + scaler.mean_[j]
    assert [float(t) for t in texts] == pytest.approx(list(in_units), rel=1e-3) and len(texts) >= 2
    steps = np.diff([float(t) for t in texts])
    assert steps == pytest.approx([steps[0]] * len(steps))
    assert (tmp_path / "partial_dependence.png").stat().st_size > 0


def test_regression_bundle_writes_no_copy_of_the_importance_figure():
    source = open("python_scripts/plotting/bundles.py", encoding="utf-8").read()
    assert "regression_partial_dependence.png" not in source
    assert "pthresh" not in source


def test_scaler_swap_heuristic_is_gone():
    import python_scripts.app_model_training as training

    assert not hasattr(training, "_maybe_fix_swapped_scalers")


def test_partial_dependence_y_axis_is_in_target_units():
    from sklearn.preprocessing import StandardScaler

    module = importlib.import_module("python_scripts.plotting.plot_partial_dependence")
    y = pd.DataFrame({"progression": [25.0, 100.0, 346.0]})
    scaler = StandardScaler().fit(y)
    in_units = module._target_in_data_units(scaler)
    assert in_units([0.0])[0] == pytest.approx(157.0)
    assert module._target_in_data_units(None) is None
    assert module._target_in_data_units(StandardScaler().fit(np.ones((3, 2)) * [[1], [2], [3]])) is None

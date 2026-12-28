"""Baseline comparison: training mean for regression, majority class for classification."""

import numpy as np
import pandas as pd

from python_scripts.preprocessing.baseline import classification_baseline, regression_baseline
from tests.unit.test_pipelines import _train


def test_mean_baseline_scores_near_zero_r2_and_flags_a_weaker_model():
    rng = np.random.default_rng(0)
    y_train = pd.Series(rng.normal(10, 2, size=200))
    y_test = pd.Series(rng.normal(10, 2, size=50))
    info = regression_baseline(y_train, y_test, model_r2=-0.3)
    assert info["metric"] == "R²"
    assert abs(info["baseline_value"]) < 0.2
    assert info["model_beats_baseline"] is False
    assert regression_baseline(y_train, y_test, model_r2=0.8)["model_beats_baseline"] is True


def test_mean_baseline_handles_two_targets():
    y_train = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]})
    y_test = pd.DataFrame({"a": [2.0, 3.0], "b": [20.0, 30.0]})
    info = regression_baseline(y_train, y_test, None)
    assert info["training_mean"] == [2.5, 25.0]
    assert info["model_beats_baseline"] is None


def test_majority_baseline_reports_the_class_share():
    y_train = ["a"] * 70 + ["b"] * 30
    y_test = ["a"] * 7 + ["b"] * 3
    info = classification_baseline(y_train, y_test, model_accuracy=0.7)
    assert info["majority_class"] == "a"
    assert info["baseline_value"] == 0.7
    assert info["baseline_balanced_accuracy"] == 0.5
    assert info["model_beats_baseline"] is False


def test_training_result_includes_the_baseline_for_both_problem_types():
    n = len(pd.read_csv("examples/diabetes.csv").columns)
    result, _ = _train({}, "examples/diabetes.csv", list(range(n - 1)), [n - 1], "Linear")
    base = result["baseline"]
    assert base["kind"] == "regression" and base["model_beats_baseline"] is True
    assert result["data_checks"]["blocking"] == []

    result, _ = _train({}, "examples/iris.csv", [0, 1, 2, 3], [4], "Logistic_classifier")
    base = result["baseline"]
    assert base["kind"] == "classification" and base["model_beats_baseline"] is True


def test_regression_noise_with_an_r2_above_0_is_not_reported_as_higher_than_the_baseline():
    """R² above 0 alone reported a gain for 185 of 1,800 fits on random targets (2026-12-22)."""
    import numpy as np
    from sklearn.metrics import r2_score

    fired = by_old_rule = 0
    for seed in range(300):
        rng = np.random.default_rng(seed)
        y_train, y_test = rng.normal(size=96), rng.normal(size=24)
        # Predictions with no information about the test rows.
        pred = y_train.mean() + rng.normal(scale=0.3, size=24)
        r2 = float(r2_score(y_test, pred))
        info = regression_baseline(y_train, y_test, r2, y_pred=pred)
        by_old_rule += bool(regression_baseline(y_train, y_test, r2)["model_beats_baseline"])
        fired += bool(info["model_beats_baseline"])
        if r2 > max(info["baseline_value"], 0) and not info["model_beats_baseline"]:
            assert "the difference could be chance" in info["verdict"]
            assert "24 test rows" in info["verdict"] and info["p_value"] >= 0.05
    assert by_old_rule > 2 * max(fired, 1)
    assert fired <= 15  # 0.05 of 300


def test_regression_with_signal_is_reported_as_higher_than_the_baseline():
    import numpy as np
    from sklearn.metrics import r2_score

    rng = np.random.default_rng(0)
    x = rng.normal(size=120)
    y = 2 * x + rng.normal(scale=0.5, size=120)
    pred = 2 * x[96:]
    info = regression_baseline(y[:96], y[96:], float(r2_score(y[96:], pred)), y_pred=pred)
    assert info["model_beats_baseline"] is True and info["p_value"] < 0.05 and info["verdict"] is None
    two = regression_baseline(y[:96], y[96:98], 0.9, y_pred=pred[:2])
    assert two["model_beats_baseline"] is False and "2 test rows" in two["verdict"]


def _strong_small(seed, n_test):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=40 + n_test)
    y = 2 * x + rng.normal(size=40 + n_test)
    slope = np.polyfit(x[:40], y[:40], 1)
    return y[:40], y[40:], np.polyval(slope, x[40:])


def test_a_strong_relation_is_accepted_on_eight_test_rows():
    """A paired test of the squared errors called 54 percent of these models chance."""
    from sklearn.metrics import r2_score

    accepted = 0
    for seed in range(200):
        y_train, y_test, y_pred = _strong_small(seed, 8)
        info = regression_baseline(y_train, y_test, float(r2_score(y_test, y_pred)), y_pred=y_pred)
        accepted += bool(info["model_beats_baseline"])
    assert accepted >= 180


def test_noise_is_accepted_at_about_the_test_level_on_eight_test_rows():
    from sklearn.metrics import r2_score

    rng = np.random.default_rng(77)
    accepted = 0
    for _ in range(400):
        y = rng.normal(size=48)
        y_pred = y[:40].mean() + 0.3 * rng.normal(size=8)
        info = regression_baseline(y[:40], y[40:], float(r2_score(y[40:], y_pred)), y_pred=y_pred)
        accepted += bool(info["model_beats_baseline"])
    assert accepted <= 32


def test_a_small_test_set_without_a_shown_relation_is_called_too_small_to_tell():
    y_train = np.arange(40, dtype=float)
    y_test = np.array([10.0, 20.0, 30.0, 22.0, 18.0])
    y_pred = np.array([19.0, 21.0, 22.0, 18.0, 23.0])
    from sklearn.metrics import r2_score

    r2 = float(r2_score(y_test, y_pred))
    assert r2 > 0
    info = regression_baseline(y_train, y_test, r2, y_pred=y_pred)
    assert info["model_beats_baseline"] is False
    assert info["verdict"] == (
        "The test set of 5 test rows is too small to tell whether the model scores higher than the baseline."
    )


def test_the_record_has_the_scores_before_rounding_for_the_page():
    # 0.93345 rounded to 4 decimals and then to 3 gave 0.934 beside 0.933 of the table.
    import numpy as np

    from python_scripts.preprocessing.baseline import classification_baseline, regression_baseline

    info = regression_baseline(np.arange(20.0), np.arange(20.0, 40.0), 0.93345)
    assert info["model_exact"] == 0.93345 and info["model_value"] == round(0.93345, 4)
    assert abs(info["baseline_exact"] - info["baseline_value"]) < 5e-5
    labels = ["a"] * 12 + ["b"] * 9
    cls = classification_baseline(labels, labels, 0.93345)
    assert cls["model_exact"] == 0.93345 and cls["baseline_exact"] == 12 / 21


def test_related_targets_on_noise_are_not_reported_as_higher_than_the_baseline():
    """Fisher's method takes the targets as independent. Measurements of one sample are not,
    and with 4 related targets 15 percent of the cases on noise were reported as a gain."""
    rng = np.random.default_rng(5)
    claims = 0
    for _ in range(600):
        level = rng.normal(size=(40, 1))
        y = level + 0.1 * rng.normal(size=(40, 4))
        pred = 0.3 * rng.normal(size=(40, 1)) + 0.01 * rng.normal(size=(40, 4))
        claims += bool(regression_baseline(y, y, 0.05, y_pred=pred)["model_beats_baseline"])
    assert claims <= 36  # 0.05 of 600, with room for chance


def test_a_target_with_one_value_does_not_hide_the_others():
    rng = np.random.default_rng(6)
    y = rng.normal(size=(40, 2))
    y[:, 1] = 3.0
    pred = y + 0.1 * rng.normal(size=(40, 2))
    assert regression_baseline(y, y, 0.9, y_pred=pred)["model_beats_baseline"] is True
    # A model that predicts one value for the only target that changes states nothing.
    pred[:, 0] = 0.0
    assert regression_baseline(y, y, 0.1, y_pred=pred)["model_beats_baseline"] is False

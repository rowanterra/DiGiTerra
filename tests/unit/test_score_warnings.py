"""Two warnings: a test score close to 1, and a column that looks like repeated samples."""

import uuid

import numpy as np
import pandas as pd
import pytest

from app import app
from python_scripts.preprocessing.guardrails import (
    NEAR_PERFECT_ACCURACY,
    NEAR_PERFECT_R2,
    near_perfect_finding,
    repeated_samples_finding,
)
from tests.unit.test_features_2026_12_19 import _run


def _sites(noise=0.05, integer=False, seed=0, sites=40, rows=5):
    rng = np.random.default_rng(seed)
    number = np.repeat(np.arange(sites), rows)
    n = sites * rows
    return pd.DataFrame(
        {
            "site": number if integer else [f"S{i:03d}" for i in number],
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "y": np.repeat(rng.normal(size=sites), rows) + noise * rng.normal(size=n),
        }
    )


@pytest.mark.parametrize(
    "score, kind, expected",
    [
        (NEAR_PERFECT_R2, "regression", True),
        ("0.949", "regression", False),
        ("1.000", "regression", True),
        (NEAR_PERFECT_ACCURACY, "classification", True),
        ("0.98", "classification", False),
        ("1.0", "cluster", False),
        ("not a number", "regression", False),
        (None, "classification", False),
        (float("nan"), "regression", False),
    ],
)
def test_the_score_warning_follows_the_limit(score, kind, expected):
    finding = near_perfect_finding(score, kind)
    assert (finding is not None) == expected
    if finding is not None:
        assert finding.severity == "warn"
        assert finding.code == "score_near_perfect"
        assert "Check that" in finding.message


def test_the_score_warning_does_not_state_that_a_leak_exists():
    message = near_perfect_finding("0.999", "regression").message
    assert "uncommon" in message
    assert "leak" not in message.lower()


@pytest.mark.parametrize("integer", [False, True])
def test_a_site_column_gets_the_group_column_hint(integer):
    finding = repeated_samples_finding(_sites(integer=integer), ["y"])
    assert finding.code == "repeated_samples"
    assert finding.severity == "warn"
    assert finding.columns == ["site"]
    assert "Group Column" in finding.message


def test_no_hint_with_a_group_or_time_split():
    assert repeated_samples_finding(_sites(), ["y"], "group") is None
    assert repeated_samples_finding(_sites(), ["y"], "time") is None


def test_no_hint_when_the_rows_of_one_value_are_not_alike_in_the_target():
    assert repeated_samples_finding(_sites(noise=3.0), ["y"]) is None


def test_no_hint_for_a_column_with_one_row_per_value_or_a_few_classes():
    frame = _sites()
    frame["site"] = [f"R{i}" for i in range(len(frame))]
    assert repeated_samples_finding(frame, ["y"]) is None
    frame["site"] = np.tile(["x", "y", "z", "w"], len(frame) // 4)
    assert repeated_samples_finding(frame, ["y"]) is None


@pytest.mark.parametrize("name", ["penguins", "iris", "wine", "breast_cancer", "diabetes", "diabetes_example"])
def test_no_hint_on_an_example_file(name):
    from pathlib import Path

    frame = pd.read_csv(Path(__file__).resolve().parents[2] / "examples" / f"{name}.csv")
    assert repeated_samples_finding(frame, [frame.columns[-1]]) is None


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _codes(result):
    return {f["code"] for f in result["data_checks"]["warnings"]}


def test_a_run_with_a_leak_over_two_columns_finishes_with_the_score_warning(client):
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(size=(200, 2)), columns=list("ab"))
    y = 2 * frame.a + frame.b + 0.6 * rng.normal(size=200)
    u = rng.normal(scale=5.0, size=200)
    frame["p"], frame["q"], frame["y"] = y / 2 + u, y / 2 - u, y
    result = _run(client, frame, [0, 1, 2, 3], [4], "Linear")
    assert "error" not in result
    assert float(result["valscore"]) >= NEAR_PERFECT_R2
    assert "score_near_perfect" in _codes(result)
    assert result["data_checks"]["blocking"] == []


def test_a_run_on_site_rows_has_the_hint_and_a_group_split_removes_it(client):
    frame = _sites()
    assert "repeated_samples" in _codes(_run(client, frame, [1, 2], [3], "Linear"))
    grouped = _run(client, frame, [1, 2], [3], "Linear", splitMethod="group", splitColumn=0)
    assert "repeated_samples" not in _codes(grouped)


def test_a_run_with_an_ordinary_score_has_neither_warning(client):
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    frame["y"] = 2 * frame.a + frame.b + 0.6 * rng.normal(size=200)
    codes = _codes(_run(client, frame, [0, 1, 2], [3], "Linear"))
    assert not codes & {"score_near_perfect", "repeated_samples"}


def test_the_decimal_places_of_the_page_do_not_change_the_warnings():
    """With 0 decimal places the rounded R² values were 1 and 0, and the run warned of overfitting."""
    import uuid

    import pandas as pd

    from core import state
    from python_scripts.app_model_training import run_model_training
    from python_scripts.preprocessing.progress_tracker import get_result, get_tracker

    frame = pd.read_csv("examples/diabetes.csv")
    codes = {}
    for places in (0, 3):
        sid = uuid.uuid4().hex
        store = state.get_session_storage(sid)
        store["data"] = frame
        n = len(frame.columns)
        indicators, predictors = list(range(n - 1)), [n - 1]
        store["last_preprocess_request"] = {"indicators": indicators, "predictors": predictors}
        request = {
            "filename": "diabetes.csv",
            "indicators": indicators,
            "predictors": predictors,
            "models": "Ridge",
            "hyperparameters": {},
            "nonreq": False,
            "scaler": "standard",
            "units": "",
            "sigfig": places,
            "seedValue": 42,
            "testSize": "0.20",
            "stratifyBool": False,
            "dropMissing": "none",
            "imputeStrategy": "none",
            "dropZero": "none",
            "quantileBinDict": {"quantile": 0, "bin": 0, "binsLabel": ""},
            "useTransformer": "No",
            "transformerCols": [],
            "crossValidationType": "None",
            "crossValidationFolds": 5,
        }
        run_id = uuid.uuid4().hex
        get_tracker(run_id, sid)
        run_model_training(run_id, request, sid, state.get_session_storage)
        result = get_result(run_id)
        assert "error" not in result, result
        codes[places] = sorted(w["code"] for w in result["data_checks"]["warnings"])
    assert "train_test_gap" not in codes[0]
    assert codes[0] == codes[3]


def test_the_results_state_the_rows_that_the_cleaning_settings_removed():
    import uuid

    import numpy as np
    import pandas as pd

    from core import state
    from python_scripts.app_model_training import run_model_training
    from python_scripts.preprocessing.progress_tracker import get_result, get_tracker

    frame = pd.read_csv("examples/diabetes.csv")
    frame.loc[frame.index[:20], frame.columns[2]] = np.nan
    frame["notes"] = np.nan
    frame.loc[frame.index[-90:], "notes"] = 1.0
    used = {}
    for scope in ("indicatorAndTarget", "all"):
        sid = uuid.uuid4().hex
        store = state.get_session_storage(sid)
        store["data"] = frame
        indicators, predictors = list(range(10)), [10]
        store["last_preprocess_request"] = {"indicators": indicators, "predictors": predictors}
        request = {
            "filename": "diabetes.csv",
            "indicators": indicators,
            "predictors": predictors,
            "models": "Ridge",
            "hyperparameters": {},
            "nonreq": False,
            "scaler": "standard",
            "units": "",
            "sigfig": 3,
            "seedValue": 42,
            "testSize": "0.20",
            "stratifyBool": False,
            "dropMissing": scope,
            "imputeStrategy": "none",
            "dropZero": "none",
            "quantileBinDict": {"quantile": 0, "bin": 0, "binsLabel": ""},
            "useTransformer": "No",
            "transformerCols": [],
            "crossValidationType": "None",
            "crossValidationFolds": 5,
        }
        run_id = uuid.uuid4().hex
        get_tracker(run_id, sid)
        run_model_training(run_id, request, sid, state.get_session_storage)
        result = get_result(run_id)
        assert "error" not in result, result
        checks = result["data_checks"]
        # 20 of 442 rows is a note, and 352 of 442 rows is a warning.
        kind, other = ("warnings", "notes") if scope == "all" else ("notes", "warnings")
        notes = [w["message"] for w in checks[kind] if w["code"] == "rows_removed"]
        assert "rows_removed" not in [w["code"] for w in checks[other]]
        assert len(notes) == 1
        used[scope] = notes[0]
    assert "removed 20 of 442 rows" in used["indicatorAndTarget"]
    assert "and the run used 422 rows" in used["indicatorAndTarget"]
    assert "removed 352 of 442 rows" in used["all"]
    assert "in any column of the file" in used["all"]


@pytest.mark.parametrize("rows", [21, 40, 200])
@pytest.mark.parametrize("integer", [False, True])
def test_a_site_with_more_than_20_rows_gets_the_hint_for_a_measured_target(rows, integer):
    """12 sites of 40 rows scored R² 0.87 with a random split and -0.46 by site, with no warning (2026-12-24)."""
    finding = repeated_samples_finding(_sites(noise=0.3, integer=integer, sites=12, rows=rows), ["y"])
    assert finding is not None and finding.columns == ["site"]


def test_no_hint_above_20_rows_for_a_class_target():
    frame = _sites(sites=12, rows=40)
    frame["y"] = np.where(frame["y"] > 0, "high", "low")
    assert repeated_samples_finding(frame, ["y"]) is None


@pytest.mark.parametrize(
    "name, values, effect",
    [
        ("age", np.arange(20, 60), lambda v: 0.1 * v),
        ("month", np.arange(1, 13), lambda v: 10 * np.cos((v - 7) / 12 * 2 * np.pi)),
        ("depth_cm", np.arange(0, 120, 20), lambda v: v / 20.0),
        ("year", np.arange(2000, 2020), lambda v: 0.3 * (v - 2000)),
    ],
)
def test_no_hint_for_a_whole_number_measurement_that_the_target_follows(name, values, effect):
    rng = np.random.default_rng(3)
    column = rng.choice(values, size=480)
    frame = pd.DataFrame({name: column, "a": rng.normal(size=480), "y": effect(column) + rng.normal(size=480)})
    assert repeated_samples_finding(frame, ["y"]) is None

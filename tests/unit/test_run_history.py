"""The list of the runs of a session: one entry for each finished run, in the result and in a CSV file."""

import io
import time
import uuid

import numpy as np
import pandas as pd
import pytest

from app import app
from python_scripts.reporting import run_history as rh
from tests.unit.test_features_2026_12_19 import _run


def _entry(number=1, **result):
    base = {"valscore": "0.500", "valrmse": "1.000", "valmae": "0.800", "trainscore": "0.600", "split_note": None}
    base.update(result)
    return rh.build_entry(
        number=number,
        model_name="RF",
        problem_type="regression",
        request={"modelingMode": "advanced", "hyperparameterSearch": "random", "crossValidationType": "KFold"},
        result=base,
        filename="water.csv",
        features=["pH", "=SUM(A1)"],
        targets=["Fe"],
        seed=3,
        scaler="standard",
        test_size=0.2,
        train_rows=80,
        test_rows=20,
    )


def test_an_entry_states_the_model_the_settings_and_the_scores():
    entry = _entry(
        score_ranges={"scores": [{"low": 0.2, "high": 0.7}]}, data_checks={"warnings": [1, 2], "forced": True}
    )
    assert entry["model"] == "Random forest" and entry["mode"] == "Advanced"
    assert entry["scores"][0] == {"label": "R² (test)", "value": "0.500"}
    assert entry["score_range"] == "0.200 to 0.700"
    assert entry["hyperparameter_search"] == "random" and entry["cross_validation"] == "KFold, 5 folds"
    assert entry["feature_selection"] == "" and entry["split"] == "Random split."
    assert entry["warnings"] == 2 and entry["trained_past_blocking_check"] is True


def test_the_list_keeps_the_newest_runs_and_numbers_go_on():
    history = []
    for _ in range(rh.MAX_RUNS + 5):
        history = rh.add_entry(history, _entry(number=rh.next_number(history)))
    assert len(history) == rh.MAX_RUNS
    assert history[0]["run"] == 6 and history[-1]["run"] == rh.MAX_RUNS + 5
    assert rh.next_number(history) == rh.MAX_RUNS + 6
    assert len(rh.page_entries(history)) == rh.PAGE_RUNS
    assert "features" not in rh.page_entries(history)[0] and rh.page_entries(history)[0]["feature_count"] == 2


def test_the_file_has_a_column_for_each_score_and_no_formula_cell(tmp_path):
    cluster = rh.build_entry(
        number=2,
        model_name="kmeans",
        problem_type="cluster",
        request={},
        result={"test_silhouette": "0.4", "best_k": 3},
        filename="water.csv",
        features=["pH"],
        targets=[],
        seed=1,
        scaler="none",
        test_size=0.2,
        train_rows=None,
        test_rows=None,
    )
    rh.write_history_file([_entry(), cluster], tmp_path / "h.csv")
    frame = pd.read_csv(tmp_path / "h.csv")
    assert frame["Run"].tolist() == [1, 2]
    assert frame["R² (test)"].tolist()[0] == 0.5 and np.isnan(frame["R² (test)"].tolist()[1])
    assert frame["Silhouette (test)"].tolist()[1] == 0.4
    assert frame.columns[-1] == "Trained past a blocking data check"
    assert not any(str(v).startswith("=") for v in frame.to_numpy().ravel())


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    frame["y"] = frame["a"] * 2 + frame["b"] + rng.normal(size=n)
    return frame


def test_each_finished_run_adds_one_entry_and_the_file_lists_them(client):
    frame = _frame()
    first = _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4)
    assert [r["run"] for r in first["run_history"]] == [1]
    second = _run(client, frame, [0, 1], [3], "Ridge", seedValue=4)
    runs = second["run_history"]
    assert [r["run"] for r in runs] == [1, 2]
    assert [r["model"] for r in runs] == ["Linear regression", "Ridge"]
    assert [r["feature_count"] for r in runs] == [3, 2]
    assert runs[1]["scores"][0] == {"label": "R² (test)", "value": second["valscore"]}
    assert runs[0]["scores"][0]["value"] == first["valscore"]
    assert runs[1]["train_rows"] == 96 and runs[1]["test_rows"] == 24 and runs[1]["seed"] == 4
    low, high = (float(v) for v in runs[1]["score_range"].split(" to "))
    assert low < float(second["valscore"]) < high

    table = pd.read_csv(io.BytesIO(client.get(f"/download/{rh.HISTORY_FILE}").data))
    assert table["Model"].tolist() == ["Linear regression", "Ridge"]
    assert table["Features"].tolist() == ["a, b, c", "a, b"]
    assert table["R² (test)"].tolist() == [float(first["valscore"]), float(second["valscore"])]
    assert client.get("/run-history").get_json()["runs"] == runs


def test_a_run_that_fails_adds_no_entry_and_a_cluster_run_adds_one(client):
    frame = _frame()
    _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4)
    failed = _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4, expect_error=True, testSize="0.2", sigfig="x")
    assert "error" in failed
    assert len(client.get("/run-history").get_json()["runs"]) == 1
    result = _run(client, frame, [0, 1, 2], [3], "kmeans", seedValue=4)
    runs = result["run_history"]
    assert [r["task"] for r in runs] == ["regression", "cluster"]
    assert runs[1]["targets"] == [] and runs[1]["scores"][0]["label"] == "Silhouette (test)"


def test_clear_empties_the_list_and_keeps_the_model(client):
    frame = _frame()
    _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4)
    answer = client.post("/run-history/clear", json={})
    assert answer.get_json() == {"cleared": True, "runs": []}
    assert client.get(f"/download/{rh.HISTORY_FILE}").status_code == 404
    assert client.get("/download/model_performance.xlsx").status_code == 200
    again = _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=5)
    assert [r["run"] for r in again["run_history"]] == [1]


def test_restart_starts_a_session_without_runs(client):
    _run(client, _frame(), [0, 1, 2], [3], "Linear", seedValue=4)
    assert client.post("/restart-session", json={}).get_json()["restarted"] is True
    assert client.get("/run-history").get_json()["runs"] == []


def test_a_new_run_starts_while_the_thread_of_the_ended_run_still_closes(client, monkeypatch):
    """The result is on the page before the slot is free. A new file or a new run got a refusal in between."""
    from core import jobs

    release = jobs.release

    def slow_release(*args, **kwargs):
        time.sleep(1.5)
        release(*args, **kwargs)

    monkeypatch.setattr(jobs, "release", slow_release)
    _run(client, _frame(), [0, 1, 2], [3], "Linear", seedValue=4)
    second = _run(client, _frame(), [0, 1], [3], "Ridge", seedValue=4)
    assert [r["run"] for r in second["run_history"]] == [1, 2]
    # A run that has no result yet is still refused at once.
    monkeypatch.setattr(jobs, "_active", {"browser": "run"})
    began = time.monotonic()
    jobs.let_an_ended_run_free_its_slot("browser", lambda run: False)
    assert time.monotonic() - began < 0.5


def test_the_result_stays_for_a_page_that_connects_again(client, monkeypatch):
    from python_scripts.preprocessing import progress_tracker

    frame = _frame()
    result = _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4)
    first = client.get(f"/progress/{result['session_id']}").get_data(as_text=True)
    again = client.get(f"/progress/{result['session_id']}").get_data(as_text=True)
    assert '"type": "result"' in first and '"type": "result"' in again
    monkeypatch.setattr(progress_tracker, "KEEP_DELIVERED_RESULT_SECONDS", 0.1)
    progress_tracker.remove_tracker_later(result["session_id"])
    time.sleep(1)
    assert progress_tracker.get_result(result["session_id"]) is None

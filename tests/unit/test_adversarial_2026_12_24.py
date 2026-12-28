"""Findings of the adversarial tests of 2026-12-24 on Ubuntu and Windows.

A second upload during a run put the feature ranges of the second file in the record of
the run on the first file. A JSON body that was a list or a number, and a download name
with a null byte, answered 500. A locked run name file ended a run with "[Errno 13]",
and a table of three rows finished with a test R² of "nan".
"""

import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import app
from core import jobs
from python_scripts import config
from python_scripts.preprocessing.guardrails import run_guardrails
from tests.unit.test_held_files import _staged_session
from tests.unit.test_run_control import _csv


@pytest.fixture
def session():
    app.config["TESTING"] = True
    sid = uuid.uuid4().hex
    with app.test_client() as c:
        c.set_cookie("digiterra_session", sid)
        yield c, sid
    jobs.release(sid)


def test_an_upload_during_a_run_is_refused_and_the_table_of_the_run_stays(session):
    client, sid = session
    assert client.post("/upload", data={"file": (_csv(), "one.csv")}).status_code == 200
    jobs.acquire(sid, "run-in-flight")
    answer = client.post("/upload", data={"file": (_csv(), "two.csv")})
    assert answer.status_code == 409
    assert answer.get_json()["error"] == jobs.RUN_IN_PROGRESS_MESSAGE
    assert client.get("/column-types").status_code == 200
    jobs.release(sid, "run-in-flight")
    assert client.post("/upload", data={"file": (_csv(), "two.csv")}).status_code == 200


@pytest.mark.parametrize("route", ["/join/apply", "/past-values"])
def test_a_request_that_replaces_the_table_is_refused_during_a_run(session, route):
    client, sid = session
    assert client.post("/upload", data={"file": (_csv(), "one.csv")}).status_code == 200
    jobs.acquire(sid, "run-in-flight")
    if route == "/join/apply":
        answer = client.post(route, data={"file": (_csv(), "two.csv")})
    else:
        answer = client.post(route, json={"remove": True})
    assert answer.status_code == 409, answer.get_json()
    assert answer.get_json()["error"] == jobs.RUN_IN_PROGRESS_MESSAGE


def test_the_refusal_ends_with_the_run():
    sid = uuid.uuid4().hex
    assert jobs.table_change_refusal(sid) is None
    jobs.acquire(sid, "a")
    assert jobs.table_change_refusal(sid) == jobs.RUN_IN_PROGRESS_MESSAGE
    jobs.release(sid, "a")
    assert jobs.table_change_refusal(sid) is None


# The names are short because pytest puts the name of the test in an environment variable,
# and Windows refuses a variable above 32,767 characters.
@pytest.mark.parametrize(
    "body",
    ["[1, 2]", '"text"', "5", "true", "NaN", "null", "[" * 100_000 + "]" * 100_000],
    ids=["list", "text", "number", "true", "nan", "null", "deep-list"],
)
@pytest.mark.parametrize("route", ["/what-if", "/past-values", "/sample-map", "/process", "/stop-run"])
def test_a_json_body_that_is_not_an_object_gets_400_and_a_sentence(session, route, body):
    client, _ = session
    answer = client.post(route, data=body, content_type="application/json")
    assert answer.status_code == 400, (route, body[:20], answer.status_code)
    assert "JSON object" in answer.get_json()["error"]


def test_a_request_with_no_body_and_a_request_with_an_object_reach_the_route(session):
    client, _ = session
    assert client.post("/stop-run", content_type="application/json").status_code == 200
    assert client.post("/stop-run", json={}).status_code == 200


@pytest.mark.parametrize("name", ["manifest.json%00", "a" * 4000, "..%2f..%2fetc%2fpasswd"])
def test_a_download_name_that_the_file_system_refuses_gets_404(session, name):
    client, _ = session
    answer = client.get("/download/" + name)
    assert answer.status_code == 404
    assert answer.get_json()["error"] == "File not found."


def test_a_locked_run_name_file_gives_the_plain_message_and_the_earlier_files(tmp_path, monkeypatch):
    token, folder = _staged_session(tmp_path, monkeypatch)
    try:
        real = config.write_run_id

        def write(session_dir, run_id):
            if run_id == "second-run":
                raise PermissionError(13, "Permission denied", str(Path(session_dir) / config.RUN_ID_FILE))
            return real(session_dir, run_id)

        monkeypatch.setattr(config, "write_run_id", write)
        with pytest.raises(config.OutputFileHeld) as refused:
            config.commit_output_staging("second-run")
        assert str(refused.value) == config.held_file_message(config.RUN_ID_FILE)
        assert "Errno" not in str(refused.value)
        assert (folder / "scores.xlsx").read_text() == "first"
        assert config.read_run_id(folder) == "first-run"
        assert not [path for path in folder.iterdir() if path.name.startswith(config.STAGING_PREFIX)]
    finally:
        config.reset_session_scope(token)


@pytest.mark.parametrize("rows, blocked", [(3, True), (5, True), (6, False), (40, False)])
def test_a_regression_run_with_one_test_row_is_blocked(rows, blocked):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"x": rng.normal(size=rows), "y": rng.normal(size=rows)})
    report = run_guardrails(frame, ["x"], ["y"], "regression", test_size=0.2)
    assert ("one_test_row" in {f.code for f in report.blocking}) == blocked


def test_a_class_run_with_one_test_row_is_not_blocked_by_the_r2_rule():
    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": ["a", "b", "a"]})
    report = run_guardrails(frame, ["x"], ["y"], "classification", test_size=0.2)
    assert "one_test_row" not in {f.code for f in report.findings}


def test_a_three_row_table_does_not_finish_with_a_nan_score(session):
    from tests.unit.test_features_2026_12_19 import _run

    client, _ = session
    frame = pd.DataFrame({"a": [1.0, 3.0, 2.0], "b": [2.0, 1.0, 5.0], "c": [3.0, 4.0, 1.0], "y": [1.5, 2.5, 3.5]})
    result = _run(client, frame, [0, 1, 2], [3], "Linear", expect_error=True)
    assert "gives 1 test row of 3 rows" in result["error"], result
    assert "valscore" not in result


# --- a run that starts while a file is still being read ------------------------------------


def test_no_run_starts_while_a_request_replaces_the_table():
    sid = uuid.uuid4().hex
    with jobs.changing_table(sid):
        with pytest.raises(jobs.TableChanging) as refused:
            jobs.acquire(sid, "run")
        assert refused.value.reason == jobs.FILE_BEING_READ_MESSAGE
        assert jobs.active_training(sid) is None
    jobs.acquire(sid, "run")
    with pytest.raises(jobs.TableChangeRefused):
        with jobs.changing_table(sid):
            pass
    jobs.release(sid, "run")


def test_two_requests_that_replace_the_table_keep_the_mark_until_the_last_one_ends():
    sid = uuid.uuid4().hex
    with jobs.changing_table(sid):
        with jobs.changing_table(sid):
            pass
        with pytest.raises(jobs.TableChanging):
            jobs.acquire(sid, "run")
    jobs.acquire(sid, "run")
    jobs.release(sid, "run")


def test_the_mark_ends_when_the_request_fails():
    sid = uuid.uuid4().hex
    with pytest.raises(RuntimeError):
        with jobs.changing_table(sid):
            raise RuntimeError("the read failed")
    jobs.acquire(sid, "run")
    jobs.release(sid, "run")


def test_a_run_sent_during_the_read_of_a_second_file_is_refused_with_409(session, monkeypatch):
    """The run kept the name one.csv and its record had the feature ranges of two.csv."""
    import routes.upload as upload_route
    from tests.unit.test_features_2026_12_19 import _request

    client, sid = session
    assert client.post("/upload", data={"file": (_csv(), "one.csv")}).status_code == 200
    body = {"indicators": [0, 1, 2], "predictors": [3], "stratify": 0, "outputType": "Regressor"}
    assert client.post("/preprocess", json=dict(body, detectionLimitRule="half")).status_code == 200
    seen = {}
    real = upload_route.read_table_isolated

    def read(*args, **kwargs):
        # The second file is being read. A run sent now, from another tab, gets the refusal.
        with app.test_client() as other:
            other.set_cookie("digiterra_session", sid)
            answer = other.post("/process", json=_request([0, 1, 2], [3], "Linear"))
            seen["status"], seen["body"] = answer.status_code, answer.get_json()
        return real(*args, **kwargs)

    monkeypatch.setattr(upload_route, "read_table_isolated", read)
    assert client.post("/upload", data={"file": (_csv(), "two.csv")}).status_code == 200
    assert seen["status"] == 409, seen
    assert seen["body"]["error"] == jobs.FILE_BEING_READ_MESSAGE
    assert jobs.active_training(sid) is None


def test_the_result_states_that_the_run_record_was_not_written(session, monkeypatch):
    import python_scripts.app_model_training as training
    from tests.unit.test_features_2026_12_19 import _run
    from tests.unit.test_run_control import _frame

    def refuse(*args, **kwargs):
        raise PermissionError(13, "Permission denied", "manifest.json")

    monkeypatch.setattr(training, "write_run_record", refuse)
    client, _ = session
    result = _run(client, _frame(), [0, 1, 2], [3], "Linear")
    assert "error" not in result
    assert "run record was not written" in result["run_record_note"]
    assert "Errno" not in result["run_record_note"]
    assert "bundle_url" not in result


_PREPROCESS = {"indicators": [0, 1, 2], "predictors": [3], "stratify": 0, "outputType": "Regressor"}


def test_preprocessing_during_a_run_is_refused_and_the_settings_of_the_run_stay(session):
    """Rule half, then rule limit during the run: the result named limit and the model file named half."""
    from core.state import get_session_storage as get_session_storage_for

    client, sid = session
    assert client.post("/upload", data={"file": (_csv(), "one.csv")}).status_code == 200
    assert client.post("/preprocess", json=dict(_PREPROCESS, detectionLimitRule="half")).status_code == 200
    before = dict(get_session_storage_for(sid).get("last_preprocess_request") or {})
    jobs.acquire(sid, "run-in-flight")
    answer = client.post("/preprocess", json=dict(_PREPROCESS, detectionLimitRule="limit"))
    assert answer.status_code == 409, answer.get_json()
    assert answer.get_json()["error"] == jobs.RUN_IN_PROGRESS_MESSAGE
    assert dict(get_session_storage_for(sid).get("last_preprocess_request") or {}) == before
    jobs.release(sid, "run-in-flight")
    assert client.post("/preprocess", json=dict(_PREPROCESS, detectionLimitRule="limit")).status_code == 200


def test_a_shared_model_is_not_opened_during_a_run(session):
    client, sid = session
    jobs.acquire(sid, "run-in-flight")
    answer = client.post("/import-bundle", data={"file": (_csv(), "model.zip")})
    assert answer.status_code == 409, answer.get_json()
    assert answer.get_json()["error"] == jobs.RUN_IN_PROGRESS_MESSAGE


@pytest.fixture
def queue_on(tmp_path, monkeypatch):
    from core import queue

    monkeypatch.setenv("DIGITERRA_QUEUE_PATH", str(tmp_path / "queue.sqlite3"))
    monkeypatch.setenv("DIGITERRA_QUEUE", "1")
    monkeypatch.setenv("DIGITERRA_PROFILE", "desktop")
    queue.reset_for_tests()
    yield queue
    queue.reset_for_tests()


@pytest.mark.parametrize("route", ["/upload", "/preprocess", "/join/apply", "/past-values"])
def test_the_table_and_the_settings_stay_while_a_run_of_the_session_waits(session, queue_on, route):
    """A run that waited trained on the file uploaded during the wait."""
    client, sid = session
    assert client.post("/upload", data={"file": (_csv(), "one.csv")}).status_code == 200
    assert client.post("/preprocess", json=_PREPROCESS).status_code == 200
    queue_on.enqueue("waiting-run", sid, {"model": "Linear"})
    if route in ("/upload", "/join/apply"):
        answer = client.post(route, data={"file": (_csv(), "two.csv")})
    elif route == "/preprocess":
        answer = client.post(route, json=dict(_PREPROCESS, detectionLimitRule="limit"))
    else:
        answer = client.post(route, json={"remove": True})
    assert answer.status_code == 409, answer.get_json()
    assert answer.get_json()["error"] == jobs.RUN_WAITING_MESSAGE
    assert not jobs.table_is_changing(sid)
    # Stop ends the waiting run, and the request passes.
    assert client.post("/stop-run", json={}).status_code == 200
    if route == "/upload":
        assert client.post(route, data={"file": (_csv(), "two.csv")}).status_code == 200


def test_a_run_is_not_put_in_the_queue_while_a_request_replaces_the_table(session, queue_on, monkeypatch):
    import routes.upload as upload_route
    from tests.unit.test_features_2026_12_19 import _request

    client, sid = session
    assert client.post("/upload", data={"file": (_csv(), "one.csv")}).status_code == 200
    assert client.post("/preprocess", json=_PREPROCESS).status_code == 200
    seen = {}
    real = upload_route.read_table_isolated

    def read(*args, **kwargs):
        with app.test_client() as other:
            other.set_cookie("digiterra_session", sid)
            answer = other.post("/process", json=_request([0, 1, 2], [3], "Linear"))
            seen["status"], seen["body"] = answer.status_code, answer.get_json()
        return real(*args, **kwargs)

    monkeypatch.setattr(upload_route, "read_table_isolated", read)
    assert client.post("/upload", data={"file": (_csv(), "two.csv")}).status_code == 200
    assert seen["status"] == 409, seen
    assert not queue_on.session_waiting(sid)


def test_a_session_with_a_run_in_flight_does_not_hold_the_waiting_run_of_another_session(queue_on, monkeypatch):
    """The oldest waiting run belonged to a session that could not start, and the next one never started."""
    import routes.modeling as modeling

    started = []

    class _Thread:
        def __init__(self, target=None, args=(), daemon=None):
            started.append(args)

        def start(self):
            pass

    monkeypatch.setattr(modeling.threading, "Thread", _Thread)
    first, second = uuid.uuid4().hex, uuid.uuid4().hex
    jobs.acquire(first, "run-in-flight")
    try:
        queue_on.enqueue("job-first", first, {})
        queue_on.enqueue("job-second", second, {})
        modeling._start_next_waiting()
        assert [args[0] for args in started] == ["job-second"]
        assert queue_on.get("job-first")["state"] == queue_on.QUEUED
        assert queue_on.get("job-second")["state"] == queue_on.RUNNING
    finally:
        jobs.release(first)
        jobs.release(second)


def test_a_waiting_run_whose_session_is_changing_ends_with_a_sentence_and_the_next_run_starts(queue_on, monkeypatch):
    import routes.modeling as modeling
    from python_scripts.preprocessing.progress_tracker import get_result

    started = []

    class _Thread:
        def __init__(self, target=None, args=(), daemon=None):
            started.append(args)

        def start(self):
            pass

    monkeypatch.setattr(modeling.threading, "Thread", _Thread)
    first, second = uuid.uuid4().hex, uuid.uuid4().hex
    try:
        with jobs.changing_table(first):
            queue_on.enqueue("job-a", first, {})
            queue_on.enqueue("job-b", second, {})
            modeling._start_next_waiting()
        assert [args[0] for args in started] == ["job-b"]
        assert queue_on.get("job-a")["state"] == queue_on.FAILED
        assert get_result("job-a")["error"] == modeling.WAITING_RUN_ENDED_MESSAGE
    finally:
        jobs.release(first)
        jobs.release(second)

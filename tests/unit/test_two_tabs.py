"""Two requests of one session at the same moment, as from two tabs, leave a table that fits its record."""

import io
import threading
import time
import uuid

import numpy as np
import pandas as pd
import pytest

import routes.past_values as past_routes
import routes.upload as upload_routes
from core import jobs, state, table_change
from core.flask_app import app
from python_scripts.app_exploration import _pairplot_file
from python_scripts.preprocessing.past_values import STORE_KEY
from python_scripts.preprocessing.progress_tracker import get_result
from tests.unit.test_features_2026_12_19 import _request


@pytest.fixture
def session():
    app.config["TESTING"] = True
    sid = uuid.uuid4().hex
    frame = pd.DataFrame({"day": range(40), "x": np.arange(40.0), "y": np.arange(40.0) ** 2})
    with app.test_client() as client:
        client.set_cookie("digiterra_session", sid)
        sent = {"file": (io.BytesIO(frame.to_csv(index=False).encode()), "t.csv")}
        assert client.post("/upload", data=sent, content_type="multipart/form-data").status_code == 200
    return sid


def _post(sid, path, answers, **kwargs):
    with app.test_client() as client:
        client.set_cookie("digiterra_session", sid)
        answers.append(client.post(path, **kwargs))


def _together(sid, *requests):
    answers = []
    threads = [threading.Thread(target=_post, args=(sid, path, answers), kwargs=kw) for path, kw in requests]
    for thread in threads:
        thread.start()
        time.sleep(0.05)
    for thread in threads:
        thread.join(60)
    return answers


def _past(columns, steps):
    return "/past-values", {"json": {"timeColumn": "day", "columns": columns, "stepsBack": steps}}


@pytest.fixture
def slow_store(monkeypatch):
    """Widen the time between the table and its record, so requests that overlap show it."""
    admit = past_routes.admit_frame

    def slow(*args, **kwargs):
        out = admit(*args, **kwargs)
        time.sleep(0.3)
        return out

    monkeypatch.setattr(past_routes, "admit_frame", slow)


def test_past_value_columns_of_two_requests_are_all_removed(session, slow_store):
    answers = _together(session, _past(["x"], "1"), _past(["y"], "2"))
    assert [a.status_code for a in answers] == [200, 200]
    store = state.get_session_storage(session)
    added = [c for c in store["data"].columns if c not in ("day", "x", "y")]
    assert added == store[STORE_KEY]["new_columns"]
    _post(session, "/past-values", answers, json={"remove": True})
    assert list(store["data"].columns) == ["day", "x", "y"]
    assert STORE_KEY not in store


def test_a_join_beside_past_values_leaves_a_table_that_fits_the_record(session, slow_store):
    second = pd.DataFrame({"day": range(40), "z": range(40)}).to_csv(index=False).encode()
    form = {"file": (io.BytesIO(second), "s.csv"), "firstColumns": '["day"]', "secondColumns": '["day"]'}
    answers = _together(
        session, _past(["x"], "1"), ("/join/apply", {"data": form, "content_type": "multipart/form-data"})
    )
    assert [a.status_code for a in answers] == [200, 200], [a.get_json() for a in answers]
    store = state.get_session_storage(session)
    record = store.get(STORE_KEY)
    known = {"day", "x", "y", "z"} | set(record["new_columns"] if record else [])
    assert set(store["data"].columns) == known


def test_a_slow_upload_does_not_hold_the_table_of_the_session(session):
    """The lock is taken after the whole request is read."""
    order = []
    lock = table_change.table_and_record_together(session)
    with app.test_request_context("/past-values", method="POST", json={"remove": True}):
        original = table_change._receive_the_request

        def receive():
            order.append(lock.locked())
            original()

        table_change._receive_the_request = receive
        try:
            answers = []
            _post(session, "/past-values", answers, json={"remove": True})
        finally:
            table_change._receive_the_request = original
    assert order[0] is False and answers[0].status_code == 200
    assert not lock.locked()


@pytest.mark.parametrize(
    "one, other",
    [
        (("pH (1)", "y"), ("pH 1", "y")),
        (("a_b", "c"), ("a", "b_c")),
        (("Fe", "y"), ("FE", "y")),
        (("железо", "y"), ("медь", "y")),
        (("n" * 300 + "1", "y"), ("n" * 300 + "2", "y")),
    ],
)
def test_two_pairs_of_columns_have_two_pair_plot_files(one, other):
    first, second = _pairplot_file(*one), _pairplot_file(*other)
    assert first.lower() != second.lower()
    assert _pairplot_file(*one) == first and len(first) < 200


# --- a page whose table was replaced by another tab (2026-12-28) --------------------------


def _file(frame, name="t.csv"):
    sent = {"file": (io.BytesIO(frame.to_csv(index=False).encode()), name)}
    return {"data": sent, "content_type": "multipart/form-data"}


def _numbers(offset=0.0):
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(size=(60, 3)) + offset, columns=["a", "b", "c"])
    frame["y"] = frame["a"] * 2 + rng.normal(size=60) + offset
    return frame


SELECTED = {"indicators": [0, 1, 2], "predictors": [3], "stratify": 0, "outputType": "Regressor"}


@pytest.fixture
def two_tabs():
    """Tab one has a file and its settings. The same client then stands for either tab."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        answer = client.post("/upload", **_file(_numbers()))
        first = {table_change.TABLE_HEADER: answer.headers[table_change.TABLE_HEADER]}
        assert client.post("/preprocess", json=SELECTED, headers=first).status_code == 200
        yield client, first


def _refused(answer):
    body = answer.get_json()
    return answer.status_code == 409 and body["error"] == table_change.TABLE_OF_ANOTHER_TAB_MESSAGE


def _process(client, headers=None):
    return client.post("/process", json=_request([0, 1, 2], [3], "Ridge"), headers=headers or {})


def _finish(client, answer):
    assert answer.status_code == 202, answer.get_json()
    for _ in range(600):
        result = get_result(answer.get_json()["session_id"])
        if result is not None:
            return result
        time.sleep(0.1)
    raise AssertionError("the run did not finish")


def test_a_run_of_a_page_with_an_earlier_table_is_refused(two_tabs):
    client, first = two_tabs
    # Another file with the same name and the same columns: names alone do not show the change.
    answer = client.post("/upload", **_file(_numbers(5.0)))
    second = {table_change.TABLE_HEADER: answer.headers[table_change.TABLE_HEADER]}
    assert client.post("/preprocess", json=SELECTED, headers=second).status_code == 200
    assert _refused(_process(client, first))
    assert jobs.active_training(client.get_cookie("digiterra_session").value) is None
    assert "error" not in _finish(client, _process(client, second))


def test_the_page_that_opened_the_table_runs_on_it(two_tabs):
    client, first = two_tabs
    assert "error" not in _finish(client, _process(client, first))


def test_a_run_from_a_script_names_no_table_and_starts(two_tabs):
    client, _ = two_tabs
    assert "error" not in _finish(client, _process(client))


def test_a_refused_upload_leaves_the_table_of_the_page(two_tabs):
    client, first = two_tabs
    answer = client.post("/upload", data={"file": (io.BytesIO(b""), "empty.csv")}, content_type="multipart/form-data")
    assert answer.status_code == 400 and table_change.TABLE_HEADER not in answer.headers
    assert client.post("/preprocess", json=SELECTED, headers=first).status_code == 200


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/preprocess", SELECTED),
        ("/past-values", {"timeColumn": 0, "columns": [1], "stepsBack": "1"}),
        ("/correlationMatrices", {"colsIgnore": [0]}),
        ("/pairplot", {"colsIgnore": [0]}),
        ("/sample-map", {"colsIgnore": [0]}),
        ("/auto-detect-transformers", {"indicators": [0]}),
        ("/auto-detect-nan-zeros", {"indicators": [0]}),
        ("/join/check", {}),
        ("/join/apply", {}),
    ],
)
def test_each_request_that_names_columns_is_refused_for_an_earlier_table(two_tabs, path, body):
    client, first = two_tabs
    assert client.post("/upload", **_file(_numbers(5.0))).status_code == 200
    assert _refused(client.post(path, json=body, headers=first))


def test_past_values_give_the_page_a_new_table(two_tabs):
    client, first = two_tabs
    frame = _numbers()
    frame.insert(0, "day", range(len(frame)))
    answer = client.post("/upload", **_file(frame))
    opened = {table_change.TABLE_HEADER: answer.headers[table_change.TABLE_HEADER]}
    answer = client.post("/past-values", json={"timeColumn": 0, "columns": [1], "stepsBack": "1"}, headers=opened)
    assert answer.status_code == 200, answer.get_json()
    added = {table_change.TABLE_HEADER: answer.headers[table_change.TABLE_HEADER]}
    assert added != opened
    assert client.post("/preprocess", json=SELECTED, headers=added).status_code == 200
    assert _refused(client.post("/preprocess", json=SELECTED, headers=opened))


@pytest.mark.parametrize("named", [True, False], ids=["page", "script"])
def test_run_pressed_during_the_upload_of_another_tab_does_not_train_the_new_file(two_tabs, monkeypatch, named):
    client, first = two_tabs
    sid = client.get_cookie("digiterra_session").value
    admit = upload_routes.admit_frame

    def slow(*args, **kwargs):
        time.sleep(0.6)
        return admit(*args, **kwargs)

    monkeypatch.setattr(upload_routes, "admit_frame", slow)
    answers = []
    upload = threading.Thread(target=_post, args=(sid, "/upload", answers), kwargs=_file(_numbers(5.0)))
    upload.start()
    time.sleep(0.3)
    during = _process(client, first if named else None)
    upload.join(60)
    assert during.status_code == 409, during.get_json()
    assert answers[0].status_code == 200
    if named:
        assert _refused(_process(client, first))


def test_a_file_that_arrives_after_the_first_check_does_not_get_the_run(two_tabs, monkeypatch):
    """The comparison is made again when the run has its slot."""
    client, first = two_tabs
    acquire = jobs.acquire

    def upload_then_acquire(sid, run_id):
        state.admit_frame(sid, _numbers(5.0))
        acquire(sid, run_id)

    monkeypatch.setattr(jobs, "acquire", upload_then_acquire)
    assert _refused(_process(client, first))
    assert jobs.active_training(client.get_cookie("digiterra_session").value) is None


def test_an_upload_that_stalls_holds_nothing_of_its_session(two_tabs, monkeypatch):
    """The rest of the upload never comes. The session can still train and open another file."""
    client, first = two_tabs
    sid = client.get_cookie("digiterra_session").value
    stalled, go_on = threading.Event(), threading.Event()
    receive = table_change._receive_the_request

    def slow_client():
        if threading.current_thread().name == "stalled":
            stalled.set()
            go_on.wait(60)
        receive()

    monkeypatch.setattr(table_change, "_receive_the_request", slow_client)
    answers = []
    upload = threading.Thread(target=_post, args=(sid, "/upload", answers), kwargs=_file(_numbers(5.0)), name="stalled")
    upload.start()
    try:
        assert stalled.wait(30)
        assert "error" not in _finish(client, _process(client, first))
        assert client.post("/upload", **_file(_numbers(1.0))).status_code == 200
    finally:
        go_on.set()
        upload.join(60)
    assert answers[0].status_code == 200


def test_an_upload_that_ends_during_a_run_is_refused(two_tabs, monkeypatch):
    client, first = two_tabs
    sid = client.get_cookie("digiterra_session").value
    receive = table_change._receive_the_request

    def a_run_starts_during_the_request():
        receive()
        jobs.acquire(sid, "a-run")

    monkeypatch.setattr(table_change, "_receive_the_request", a_run_starts_during_the_request)
    before = state.get_session_storage(sid)["data"]
    try:
        answer = client.post("/upload", **_file(_numbers(5.0)))
    finally:
        jobs.release(sid, "a-run")
    assert answer.status_code == 409 and answer.get_json()["error"] == jobs.RUN_IN_PROGRESS_MESSAGE
    assert state.get_session_storage(sid)["data"] is before


@pytest.mark.parametrize("change", ["upload", "past values"])
def test_a_script_preprocesses_again_after_the_table_has_changed(two_tabs, change):
    """The run trained the new table on the columns at the positions that named the earlier one."""
    client, _ = two_tabs
    if change == "upload":
        assert client.post("/upload", **_file(_numbers(5.0))).status_code == 200
    else:
        frame = _numbers()
        frame.insert(0, "day", range(len(frame)))
        assert client.post("/upload", **_file(frame)).status_code == 200
        assert client.post("/preprocess", json=SELECTED).status_code == 200
        answer = client.post("/past-values", json={"timeColumn": 0, "columns": [1], "stepsBack": "1"})
        assert answer.status_code == 200, answer.get_json()
    answer = _process(client)
    assert answer.status_code == 400
    assert answer.get_json()["error"] == "Run Model Preprocessing before Modeling."
    assert client.post("/preprocess", json=SELECTED).status_code == 200
    assert "error" not in _finish(client, _process(client))


@pytest.mark.parametrize("path", ["/auto-detect-nan-zeros", "/auto-detect-transformers", "/preprocess"])
def test_a_column_that_the_file_does_not_have_is_named_by_its_letter(two_tabs, path):
    client, _ = two_tabs
    answer = client.post(path, json=dict(SELECTED, indicators=[0, 701]))
    assert answer.status_code == 400
    assert "The feature columns include column ZZ, which the file does not have." in answer.get_json()["error"]
    if path != "/auto-detect-transformers":
        answer = client.post(path, json=dict(SELECTED, predictors=[26]))
        assert answer.status_code == 400 and "target columns include column AA" in answer.get_json()["error"]

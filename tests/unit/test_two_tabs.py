"""Two requests of one session at the same moment, as from two tabs, leave a table that fits its record."""

import io
import threading
import time
import uuid

import numpy as np
import pandas as pd
import pytest

import routes.past_values as past_routes
from core import state, table_change
from core.flask_app import app
from python_scripts.app_exploration import _pairplot_file
from python_scripts.preprocessing.past_values import STORE_KEY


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
    assert order == [False] and answers[0].status_code == 200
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

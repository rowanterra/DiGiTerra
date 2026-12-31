"""Stop ends the worker processes of a hyperparameter search, so that the next search does not wait.

Found by the bug hunt of 2026-12-28: after "The run was stopped." the workers of a slow SVM search went on.
"""

import subprocess
import sys
import textwrap
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import app
from core import jobs
from python_scripts.preprocessing import search_workers
from python_scripts.preprocessing.progress_tracker import STOPPED_MESSAGE, RunCancelled, get_result
from tests.unit.test_features_2026_12_19 import _request, _run

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client(monkeypatch):
    # Two worker processes, also on a computer with few cores.
    monkeypatch.setenv("DIGITERRA_JOB_CORES", "2")
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c
        # A fit that a failed test leaves would keep the test program open.
        c.post("/stop-run")


def _slow_table():
    """Columns of about 1e5 without a scaler: an SVM fit on them has no end in sight."""
    draw = np.random.default_rng(0)
    frame = pd.DataFrame(draw.normal(size=(120, 2)) * 1e5, columns=["a", "b"])
    frame["y"] = frame["a"] / 1e4 + draw.normal(size=120)
    return frame


def _workers(run_id):
    run = search_workers._runs.get(run_id)
    return list((getattr(run and run.workers, "_processes", None) or {}).values())


def _until(condition, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


def _start_slow_search(client, kind="randomized"):
    assert "error" not in _run(client, _slow_table(), [0, 1], [2], "Ridge", scaler="none")
    request = _request([0, 1], [2], "SVM")
    request.update(scaler="none", hyperparameterSearch=kind, searchCVFolds=5, searchNIter=20)
    answer = client.post("/process", json=request)
    assert answer.status_code == 202, answer.get_json()
    return answer.get_json()["session_id"]


@pytest.mark.parametrize("kind", ["randomized", "bayesian"])
def test_stop_ends_the_workers_and_the_next_search_starts_at_once(client, kind):
    run_id = _start_slow_search(client, kind)
    assert _until(lambda: _workers(run_id), 60), "the search has worker processes"
    time.sleep(3)
    workers = _workers(run_id)
    assert client.post("/stop-run").get_json()["stopped"] is True
    assert _until(lambda: not any(worker.is_alive() for worker in workers), 10)
    assert _until(lambda: run_id not in jobs._stopping, 10), "the thread of the run has ended"
    assert get_result(run_id)["error"] == STOPPED_MESSAGE
    started = time.monotonic()
    result = _run(client, _slow_table(), [0, 1], [2], "Ridge", scaler="none", hyperparameterSearch="grid")
    assert "error" not in result
    assert time.monotonic() - started < 60


def test_two_searches_at_once_do_not_wait_for_each_other(client):
    """With shared workers, the second search waited behind fits that never end."""
    run_id = _start_slow_search(client)
    assert _until(lambda: _workers(run_id), 60)
    other = app.test_client()
    other.set_cookie("digiterra_session", uuid.uuid4().hex)
    result = _run(other, _slow_table(), [0, 1], [2], "Ridge", scaler="none", hyperparameterSearch="grid")
    assert "error" not in result
    assert get_result(run_id) is None and any(worker.is_alive() for worker in _workers(run_id))
    # The result is there a moment before the thread of the run ends.
    assert _until(lambda: search_workers._idle, 10)
    kept = search_workers._idle[0]
    assert client.post("/stop-run").get_json()["stopped"] is True
    assert _until(lambda: run_id not in jobs._stopping, 10)
    assert search_workers._idle == [kept], "the workers of the finished run stay for the next one"
    result = _run(other, _slow_table(), [0, 1], [2], "Ridge", scaler="none", hyperparameterSearch="grid")
    assert "error" not in result
    assert _until(lambda: search_workers._idle == [kept], 10)


def test_a_search_in_one_process_ends_after_the_fit_in_progress():
    """The built application has no worker processes."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV

    fits = []

    class Counted(Ridge):
        def fit(self, X, y):
            fits.append(1)
            return super().fit(X, y)

    draw = np.random.default_rng(0)
    X, y = draw.normal(size=(40, 2)), draw.normal(size=40)
    search = GridSearchCV(Counted(), {"alpha": [1, 2, 3, 4]}, scoring=search_workers.ScoreUnlessStopped("r2"))
    search_workers.run_starts("one-process", lambda: len(fits) >= 3)
    try:
        with pytest.raises(RunCancelled):
            search.fit(X, y)
    finally:
        search_workers.run_ends("one-process")
    assert len(fits) == 3
    plain = GridSearchCV(Ridge(), {"alpha": [1, 2, 3, 4]}, scoring="r2").fit(X, y)
    assert search.fit(X, y).best_params_ == plain.best_params_
    assert np.array_equal(search.cv_results_["mean_test_score"], plain.cv_results_["mean_test_score"])


def test_the_application_ends_while_a_search_is_in_progress():
    program = textwrap.dedent(
        """
        import threading, time
        import numpy as np
        from sklearn.model_selection import GridSearchCV
        from sklearn.svm import SVR
        from python_scripts.preprocessing import search_workers

        def search():
            search_workers.run_starts("run", lambda: False)
            X = np.random.default_rng(0).normal(size=(120, 2)) * 1e5
            GridSearchCV(SVR(kernel="linear"), {"C": [1, 10, 100, 1000]}, n_jobs=2).fit(X, X[:, 0] / 1e4)

        if __name__ == "__main__":
            threading.Thread(target=search, daemon=True).start()
            time.sleep(8)
            print("closing", flush=True)
            search_workers.close()
        """
    )
    started = time.monotonic()
    done = subprocess.run([sys.executable, "-c", program], cwd=ROOT, capture_output=True, text=True, timeout=90)
    assert "closing" in done.stdout, done.stderr
    assert done.returncode == 0 and time.monotonic() - started < 60


def test_a_worker_is_a_new_process_and_no_copy_of_the_server():
    """A copy holds the table, the port and the locks of the server (2026-12-29)."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV

    draw = np.random.default_rng(0)
    X, y = draw.normal(size=(40, 2)), draw.normal(size=40)
    search_workers.run_starts("new-process", lambda: False)
    try:
        GridSearchCV(Ridge(), {"alpha": [1, 2, 3, 4]}, n_jobs=2).fit(X, y)
        workers = search_workers._runs["new-process"].workers
        assert workers._context.get_start_method() == "loky"
        assert len(workers._processes) == 2
        assert all("loky" in type(process).__module__ for process in workers._processes.values())
    finally:
        search_workers.run_ends("new-process")

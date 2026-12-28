"""Stop, Restart, file names and cookie names (adversarial test of the built app, 2026-12-21).

A stopped run writes nothing into the session, so the model of the last finished run
stays loaded. Restart stops the run and starts a session with no data and no model.
"""

import io
import time
import uuid

import numpy as np
import pandas as pd
import pytest

from app import app
from core import jobs, state
from core.helpers import UPLOAD_NAME_STEM_LENGTH, clean_upload_name, original_upload_name, upload_disk_name
from python_scripts import app_model_training
from python_scripts.app_model_training import StagedStore, run_model_training
from python_scripts.preprocessing import progress_tracker
from python_scripts.preprocessing.progress_tracker import STOPPED_MESSAGE, RunCancelled, get_result, get_tracker
from tests.unit.test_features_2026_12_19 import _request, _run


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _frame(rows=80):
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(rng.normal(size=(rows, 3)), columns=["a", "b", "c"])
    frame["y"] = frame["a"] * 2 + frame["b"] + rng.normal(scale=0.1, size=rows)
    return frame


def _csv(frame=None):
    return io.BytesIO((_frame() if frame is None else frame).to_csv(index=False).encode("utf-8"))


# --- the tracker and the staged store ---------------------------------------------


def test_a_stopped_run_ends_at_its_next_progress_update():
    tracker = progress_tracker.ProgressTracker(uuid.uuid4().hex)
    tracker.start()
    tracker.update_stage("model_training", "running", 10)
    assert tracker.cancel() is True
    assert tracker.get_progress()["cancelled"] is True
    with pytest.raises(RunCancelled):
        tracker.update_stage("model_training", "running", 20)
    # A later failure report does not replace the stop.
    tracker.fail("another message")
    assert tracker.error == STOPPED_MESSAGE


def test_a_stop_after_the_run_began_to_write_results_is_refused():
    tracker = progress_tracker.ProgressTracker(uuid.uuid4().hex)
    tracker.begin_commit()
    assert tracker.cancel() is False
    tracker.update_stage("model_training", "running", 90)
    stopped = progress_tracker.ProgressTracker(uuid.uuid4().hex)
    stopped.cancel()
    with pytest.raises(RunCancelled):
        stopped.begin_commit()


def test_the_staged_store_writes_into_the_session_only_at_commit():
    base = {"data": "frame", "model": "first"}
    staged = StagedStore(base)
    staged["model"] = "second"
    staged["scaler"] = "new"
    assert staged["model"] == "second" and staged.get("scaler") == "new" and staged["data"] == "frame"
    assert "scaler" in staged and set(staged.keys()) == {"data", "model", "scaler"}
    assert base == {"data": "frame", "model": "first"}
    assert staged.commit() is base
    assert base == {"data": "frame", "model": "second", "scaler": "new"}


# --- a stopped run and the session's model -------------------------------------------


def test_a_run_stopped_before_it_writes_leaves_the_finished_model(client, monkeypatch):
    first = _run(client, _frame(), [0, 1, 2], [3], "Ridge")
    assert "error" not in first
    sid = client.get_cookie("digiterra_session").value
    store = state.get_session_storage(sid)
    assert store["model_name"] == "Ridge"
    model_before = store["model"]

    # The second run fits its model and is stopped at the last moment before the results are written.
    run_id = uuid.uuid4().hex
    tracker = get_tracker(run_id, sid)
    original = tracker.begin_commit

    def stop_then_commit():
        tracker.cancel()
        original()

    monkeypatch.setattr(tracker, "begin_commit", stop_then_commit)
    run_model_training(run_id, _request([0, 1, 2], [3], "Linear"), sid, state.get_session_storage)

    result = get_result(run_id)
    assert result == {"error": STOPPED_MESSAGE, "cancelled": True, "session_id": run_id}
    assert store["model_name"] == "Ridge"
    assert store["model"] is model_before


def test_a_run_that_is_not_stopped_replaces_the_model(client):
    _run(client, _frame(), [0, 1, 2], [3], "Ridge")
    sid = client.get_cookie("digiterra_session").value
    run_id = uuid.uuid4().hex
    get_tracker(run_id, sid)
    run_model_training(run_id, _request([0, 1, 2], [3], "Linear"), sid, state.get_session_storage)
    assert "error" not in get_result(run_id)
    assert state.get_session_storage(sid)["model_name"] == "Linear"


# --- the routes -------------------------------------------------------------------


def test_stop_run_answers_when_no_run_is_in_progress(client):
    r = client.post("/stop-run")
    assert r.status_code == 200
    assert r.get_json() == {"stopped": False, "running": False}


def test_stop_run_stops_the_run_and_frees_the_session_for_a_new_one(client):
    client.get("/health")
    sid = client.get_cookie("digiterra_session").value
    run_id = uuid.uuid4().hex
    jobs.acquire(sid, run_id)
    try:
        tracker = get_tracker(run_id, sid)
        r = client.post("/stop-run")
        assert r.get_json() == {"stopped": True, "running": False, "session_id": run_id}
        assert tracker.cancelled is True
        assert get_result(run_id)["cancelled"] is True
        assert jobs.active_training(sid) is None
        # The page can start a new run at once.
        second = uuid.uuid4().hex
        jobs.acquire(sid, second)
        jobs.release(sid, second)
    finally:
        jobs.release(sid, run_id)
    assert run_id not in jobs._stopping


def test_in_the_server_profile_a_stopped_run_counts_toward_the_limit_until_its_thread_ends(monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.setattr(jobs, "MAX_CONCURRENT_TRAINING", 1)
    jobs.acquire("s-one", "r-one")
    jobs.release_stopped("s-one", "r-one")
    with pytest.raises(jobs.SlotUnavailable, match="still finishing"):
        jobs.acquire("s-two", "r-two")
    jobs.release("s-one", "r-one")
    jobs.acquire("s-two", "r-two")
    jobs.release("s-two", "r-two")


def test_in_the_desktop_profile_stop_and_run_again_works_once_and_then_waits(monkeypatch):
    monkeypatch.delenv("DIGITERRA_PROFILE", raising=False)
    monkeypatch.setattr(jobs, "MAX_CONCURRENT_TRAINING", 2)
    stopped = ["r-0", "r-1"]
    try:
        # Stop and Run again works once, and the second stopped run fills the limit.
        for run in stopped:
            jobs.acquire("s-desk", run)
            jobs.release_stopped("s-desk", run)
        with pytest.raises(jobs.SlotUnavailable, match="still finishing"):
            jobs.acquire("s-desk", "r-last")
    finally:
        for run in stopped:
            jobs.release("s-desk", run)
        jobs.release("s-desk", "r-last")
    assert not jobs._stopping


def test_another_session_cannot_stop_the_run(client):
    owner = uuid.uuid4().hex
    run_id = uuid.uuid4().hex
    jobs.acquire(owner, run_id)
    try:
        tracker = get_tracker(run_id, owner)
        assert client.post("/stop-run").get_json()["stopped"] is False
        assert tracker.cancelled is False
    finally:
        jobs.release(owner, run_id)


def test_restart_stops_the_run_and_starts_a_session_with_no_data_and_no_model(client):
    _run(client, _frame(), [0, 1, 2], [3], "Ridge")
    old = client.get_cookie("digiterra_session").value
    assert "model" in state.get_session_storage(old)
    run_id = uuid.uuid4().hex
    jobs.acquire(old, run_id)
    try:
        tracker = get_tracker(run_id, old)
        r = client.post("/restart-session")
        assert r.get_json() == {"restarted": True, "stopped": True}
        assert tracker.cancelled is True
    finally:
        jobs.release(old, run_id)
    new = client.get_cookie("digiterra_session").value
    assert new != old
    assert "model" not in state.get_session_storage(new)
    assert "data" not in state.get_session_storage(new)
    r = client.post("/predict", data={"predictFile": (_csv(), "new.csv")})
    assert r.status_code == 400


def test_restart_keeps_a_session_folder_on_disk(client, tmp_path, monkeypatch):
    from core import session_store

    monkeypatch.setenv("DIGITERRA_SESSION_BACKEND", "disk")
    session_store.reset_backend()
    monkeypatch.setattr(session_store, "_backend", session_store.DiskBackend(tmp_path / "sessions"))
    monkeypatch.setattr(session_store, "_backend_kind", "disk")
    try:
        assert client.post("/upload", data={"file": (_csv(), "kept.csv")}).status_code == 200
        old = client.get_cookie("digiterra_session").value
        assert client.post("/restart-session").status_code == 200
        assert client.get_cookie("digiterra_session").value != old
        assert "data" in session_store.backend().load(old)
    finally:
        session_store.reset_backend()


# --- file names --------------------------------------------------------------------


@pytest.mark.parametrize(
    "given, expected",
    [
        ("日本.csv", "日本.csv"),
        ("données été ü 日本 €.csv", "données_été_ü_日本.csv"),
        ("данные 2024.XLSX", "данные_2024.xlsx"),
        ("C:\\Users\\someone\\table.csv", "table.csv"),
        ("../../etc/passwd.csv", "passwd.csv"),
        ("<img src=x onerror=alert(1)>.csv", "img_srcx_onerroralert1.csv"),
        ("=1+1.csv", "11.csv"),
        (".csv", "file.csv"),
        ("€€€.csv", "file.csv"),
    ],
)
def test_the_shown_file_name_keeps_letters_of_every_script(given, expected):
    assert clean_upload_name(given) == expected


def test_a_long_file_name_is_cut_and_the_copy_on_disk_has_a_generated_name():
    long_name = "x" * 300 + ".csv"
    assert clean_upload_name(long_name) == "x" * UPLOAD_NAME_STEM_LENGTH + ".csv"
    on_disk = upload_disk_name("日本" * 200 + ".CSV")
    assert on_disk.isascii() and on_disk.endswith(".csv") and len(on_disk) == 20


@pytest.mark.parametrize("name", ["日本.csv", "x" * 300 + ".csv", "بيانات.csv"])
def test_upload_and_prediction_read_a_file_with_such_a_name(client, name):
    r = client.post("/upload", data={"file": (_csv(), name)})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["filename"].replace("...", "").endswith(("csv", "x", "日本.csv", "بيانات.csv"))
    r = client.post("/preprocess", json={"indicators": [0, 1, 2], "predictors": [3], "stratify": 0})
    assert r.status_code == 200, r.get_json()
    r = client.post("/process", json=_request([0, 1, 2], [3], "Linear"))
    run_id = r.get_json()["session_id"]
    for _ in range(2400):
        if get_result(run_id) is not None:
            break
        time.sleep(0.25)
    assert "error" not in get_result(run_id)
    r = client.post("/predict", data={"predictFile": (_csv(_frame().drop(columns="y")), name)})
    assert r.status_code == 200, r.get_json()


# --- cookie names ------------------------------------------------------------------


def test_the_desktop_profile_names_its_cookies_after_the_port(monkeypatch):
    monkeypatch.delenv("DIGITERRA_PROFILE", raising=False)
    with app.test_client() as first, app.test_client() as second:
        first.get("/health", base_url="http://127.0.0.1:51217")
        names = {cookie.key for cookie in first._cookies.values()}
        assert "digiterra_session_51217" in names and "digiterra_session" not in names
        assert "digiterra_csrf_51217" in names
        # A browser sends that cookie to another port of 127.0.0.1. The server there does not read it.
        value = first.get_cookie("digiterra_session_51217", domain="127.0.0.1").value
        second.set_cookie("digiterra_session_51217", value, domain="127.0.0.1")
        second.get("/health", base_url="http://127.0.0.1:51827")
        assert second.get_cookie("digiterra_session_51827", domain="127.0.0.1").value != value


def test_a_request_with_no_port_keeps_the_plain_cookie_names(client):
    with app.test_client() as c:
        c.get("/health")
        assert c.get_cookie("digiterra_session") is not None


# --- bundle import -----------------------------------------------------------------


def test_the_page_asks_whether_a_bundle_can_be_loaded_with_a_get(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    monkeypatch.delenv("DIGITERRA_ALLOW_OTHER_BUNDLES", raising=False)
    assert client.get("/import-bundle").get_json() == {"allowed": True, "other_allowed": False}
    monkeypatch.setenv("DIGITERRA_ALLOW_OTHER_BUNDLES", "1")
    assert client.get("/import-bundle").get_json() == {"allowed": True, "other_allowed": True}
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "0")
    r = client.get("/import-bundle")
    assert r.status_code == 200 and r.get_json() == {"allowed": False, "other_allowed": False}


def test_bundle_refusals_in_the_desktop_app_name_no_environment_variable_or_command(monkeypatch):
    from python_scripts.reporting import bundle

    monkeypatch.delenv("DIGITERRA_PROFILE", raising=False)
    with app.test_request_context("/import-bundle", method="POST"):
        assert "DIGITERRA_BUNDLE_KEY" not in bundle._other_installation_advice()
        assert bundle._unsigned_record_advice() == ""
    # The command-line tool has no request, and the server profile has an operator.
    assert "--trust-unsigned" in bundle._unsigned_record_advice()
    assert "DIGITERRA_BUNDLE_KEY" in bundle._other_installation_advice()


def test_the_module_keeps_the_names_the_page_and_the_routes_use():
    assert app_model_training.STOPPED_MESSAGE == "The run was stopped."


# --- the files of a stopped run -----------------------------------------------------


def _folder_state(folder):
    return {
        p.relative_to(folder).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def test_a_run_stopped_late_leaves_the_files_of_the_finished_run(client, monkeypatch):
    from python_scripts import config

    _run(client, _frame(), [0, 1, 2], [3], "Ridge")
    sid = client.get_cookie("digiterra_session").value
    token = config.set_session_scope(sid)
    try:
        folder = config.VIS_DIR.session_dir()
        before = _folder_state(folder)
        assert "model_performance.xlsx" in before

        run_id = uuid.uuid4().hex
        tracker = get_tracker(run_id, sid)
        original = tracker.begin_commit
        seen = {}

        def stop_then_commit():
            # The second run has drawn its plots by now. They are in the staging folder.
            seen["staged"] = [p.name for p in folder.glob(config.STAGING_PREFIX + "*/*")]
            tracker.cancel()
            original()

        monkeypatch.setattr(tracker, "begin_commit", stop_then_commit)
        run_model_training(run_id, _request([0, 1, 2], [3], "Linear"), sid, state.get_session_storage)

        assert get_result(run_id)["cancelled"] is True
        assert "model_performance.xlsx" in seen["staged"]
        assert _folder_state(folder) == before
        assert list(folder.glob(config.STAGING_PREFIX + "*")) == []
    finally:
        config.reset_session_scope(token)


def test_a_finished_run_moves_its_files_into_the_session_folder(client):
    from python_scripts import config

    _run(client, _frame(), [0, 1, 2], [3], "Ridge")
    sid = client.get_cookie("digiterra_session").value
    token = config.set_session_scope(sid)
    try:
        folder = config.VIS_DIR.session_dir()
        before = _folder_state(folder)
        run_id = uuid.uuid4().hex
        get_tracker(run_id, sid)
        run_model_training(run_id, _request([0, 1, 2], [3], "Linear"), sid, state.get_session_storage)
        assert "error" not in get_result(run_id)
        after = _folder_state(folder)
        assert after["model_performance.xlsx"][1] > before["model_performance.xlsx"][1]
        assert list(folder.glob(config.STAGING_PREFIX + "*")) == []
        assert config.VIS_DIR.current() == folder
    finally:
        config.reset_session_scope(token)


def test_a_run_that_fails_removes_its_staged_files(client):
    from python_scripts import config

    _run(client, _frame(), [0, 1, 2], [3], "Ridge")
    sid = client.get_cookie("digiterra_session").value
    token = config.set_session_scope(sid)
    try:
        folder = config.VIS_DIR.session_dir()
        before = _folder_state(folder)
        run_id = uuid.uuid4().hex
        get_tracker(run_id, sid)
        run_model_training(run_id, _request([0, 1, 2], [3], "No such model"), sid, state.get_session_storage)
        assert "error" in get_result(run_id)
        assert _folder_state(folder) == before
        assert list(folder.glob(config.STAGING_PREFIX + "*")) == []
    finally:
        config.reset_session_scope(token)


def test_a_staging_folder_of_a_closed_copy_is_removed_and_an_open_copy_keeps_its_folder(tmp_path, monkeypatch):
    import os
    import subprocess
    import sys

    from python_scripts import config

    monkeypatch.setattr(config.VIS_DIR, "_base", tmp_path)
    monkeypatch.setattr(config, "_VIS_BASE", tmp_path)
    token = config.set_session_scope("abc")
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        folder = config.VIS_DIR.session_dir()

        def staged(pid, process_token):
            path = folder / f"{config.STAGING_PREFIX}{pid}-{process_token}_{'0' * 12}"
            path.mkdir()
            (path / "plot.png").write_bytes(b"x")
            return path

        closed_copy = staged(ended.pid, "aaaaaaaa")
        open_copy = staged(other.pid, "bbbbbbbb")
        earlier_process_with_this_id = staged(os.getpid(), "cccccccc")
        this_process = staged(os.getpid(), config._PROCESS_TOKEN)
        unnamed_old = folder / (config.STAGING_PREFIX + "old")
        unnamed_old.mkdir()
        long_ago = time.time() - config.STALE_STAGING_SECONDS - 60
        os.utime(unnamed_old, (long_ago, long_ago))

        config.begin_output_staging()
        (config.VIS_DIR / "new.png").write_bytes(b"y")
        assert not closed_copy.exists() and not earlier_process_with_this_id.exists() and not unnamed_old.exists()
        assert open_copy.exists() and this_process.exists()
        assert not (folder / "new.png").exists()
        assert config.commit_output_staging() == 1
        assert (folder / "new.png").read_bytes() == b"y"

        # At start, the search covers every session folder.
        left = tmp_path / "othersession" / f"{config.STAGING_PREFIX}{ended.pid}-dddddddd_{'1' * 12}"
        left.mkdir(parents=True)
        assert config.remove_abandoned_staging() == 1
        assert not left.exists() and open_copy.exists()
    finally:
        other.kill()
        other.wait()
        config.discard_output_staging()
        config.reset_session_scope(token)


# --- progress during a run ----------------------------------------------------------


def test_a_classification_run_reports_its_training_and_plot_stages(client):
    frame = _frame(120)
    frame["label"] = np.where(frame["y"] > frame["y"].median(), "high", "low")
    assert (
        client.post(
            "/upload",
            data={"file": (_csv(frame[["a", "b", "c", "label"]]), "c.csv")},
            content_type="multipart/form-data",
        ).status_code
        == 200
    )
    sid = client.get_cookie("digiterra_session").value
    run_id = uuid.uuid4().hex
    tracker = get_tracker(run_id, sid)
    seen = []
    original = tracker.update_stage

    def record(stage, status, progress, message=None):
        seen.append((stage, status, progress))
        original(stage, status, progress, message)

    tracker.update_stage = record
    run_model_training(run_id, _request([0, 1, 2], [3], "Logistic_classifier"), sid, state.get_session_storage)
    assert "error" not in get_result(run_id), get_result(run_id)
    training = [p for stage, status, p in seen if stage == "model_training" and status == "running"]
    assert max(training) >= 70 and len(set(training)) >= 4
    assert ("model_training", "completed", 100) in seen
    graphics = [p for stage, status, p in seen if stage == "visualization" and status == "running"]
    assert len(set(graphics)) >= 5 and graphics == sorted(graphics)
    assert ("visualization", "completed", 100) in seen


def test_progress_reports_the_time_since_the_last_change():
    tracker = progress_tracker.ProgressTracker("p")
    tracker.start()
    assert tracker.get_progress()["seconds_in_step"] == 0
    tracker.update_stage("model_training", "running", 30, "Training")
    tracker.last_change_time -= 40
    assert 40 <= tracker.get_progress()["seconds_in_step"] < 42
    # The same update again is no change, so the time continues.
    tracker.update_stage("model_training", "running", 30, "Training")
    assert tracker.get_progress()["seconds_in_step"] >= 40
    tracker.update_stage("model_training", "running", 70, "Predicting")
    assert tracker.get_progress()["seconds_in_step"] < 2


def test_staged_files_move_when_the_rename_fails_across_drives(tmp_path, monkeypatch):
    import os

    from python_scripts import config

    monkeypatch.setattr(config.VIS_DIR, "_base", tmp_path)
    token = config.set_session_scope("drives")
    try:
        folder = config.VIS_DIR.session_dir()
        (folder / "plot.png").write_bytes(b"earlier")
        config.begin_output_staging()
        (config.VIS_DIR / "plot.png").write_bytes(b"new")
        (config.VIS_DIR / "table.xlsx").write_bytes(b"sheet")
        real_replace = os.replace

        def replace(source, target):
            # Windows answers WinError 17 for a rename from the staging folder to another drive.
            if config.STAGING_PREFIX in str(source):
                raise OSError(17, "The system cannot move the file to a different disk drive")
            return real_replace(source, target)

        monkeypatch.setattr(config.os, "replace", replace)
        assert config.commit_output_staging() == 2
        assert (folder / "plot.png").read_bytes() == b"new"
        assert (folder / "table.xlsx").read_bytes() == b"sheet"
        assert sorted(p.name for p in folder.iterdir()) == [config.RUN_OUTPUTS_FILE, "plot.png", "table.xlsx"]
    finally:
        config.discard_output_staging()
        config.reset_session_scope(token)


def _strict_cp1252_stderr(monkeypatch):
    import io
    import logging
    import sys

    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stderr", stream)
    handler = logging.StreamHandler(stream)
    root = logging.getLogger()
    root.addHandler(handler)
    return root, handler


def test_a_blocked_run_reports_its_error_when_the_console_cannot_write_the_message(monkeypatch):
    """A column named with U+2212 blocked the run, and the log line raised in a Windows-1252 console."""
    import numpy as np
    import pandas as pd

    from tests.unit.test_features_2026_12_19 import _run

    root, handler = _strict_cp1252_stderr(monkeypatch)
    try:
        rng = np.random.default_rng(0)
        frame = pd.DataFrame({"a": rng.normal(size=80), "b\u2212c": 0.0, "二倍": 0.0, "y": rng.normal(size=80)})
        frame["b\u2212c"] = frame["y"]
        frame["二倍"] = frame["y"] * 2
        app.config["TESTING"] = True
        with app.test_client() as client:
            client.set_cookie("digiterra_session", uuid.uuid4().hex)
            result = _run(client, frame, [0, 1, 2], [3], "Linear", expect_error=True)
        assert "b\u2212c" in result["error"]
    finally:
        root.removeHandler(handler)


def test_the_console_streams_write_an_unknown_character_as_an_escape(monkeypatch):
    import io
    import sys

    from core.helpers import make_console_streams_tolerant

    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.setattr(sys, "stdout", None)
    make_console_streams_tolerant()
    stream.write("b\u2212c 二倍")
    stream.flush()
    assert raw.getvalue() == b"b\\u2212c \\u4e8c\\u500d"


def test_a_failure_outside_the_training_function_still_ends_the_progress_stream():
    from python_scripts.preprocessing.progress_tracker import get_result, get_tracker
    from routes.modeling import _report_unreported_failure

    run_id = uuid.uuid4().hex
    get_tracker(run_id)
    _report_unreported_failure(run_id, RuntimeError("b\u2212c"))
    assert get_result(run_id)["error"] == "b\u2212c"


@pytest.mark.parametrize("refuse", ["from another folder", "every rename"])
def test_a_file_moves_over_its_target_when_the_system_refuses_renames(tmp_path, monkeypatch, refuse):
    """Windows answered WinError 17 for the rename inside one folder where AppData is redirected."""
    import os

    from core import files

    source = tmp_path / "staging" / "model_performance.xlsx"
    source.parent.mkdir()
    source.write_bytes(b"new")
    target = tmp_path / "model_performance.xlsx"
    target.write_bytes(b"earlier")
    real_replace = os.replace

    def replace(a, b):
        if refuse == "every rename" or os.path.dirname(a) != os.path.dirname(b):
            raise OSError(17, "The system cannot move the file to a different disk drive")
        return real_replace(a, b)

    monkeypatch.setattr(files.os, "replace", replace)
    files.move_file_over(source, target)
    assert target.read_bytes() == b"new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["model_performance.xlsx", "staging"]
    assert not source.exists()


def test_the_session_store_writes_a_file_when_the_system_refuses_renames(tmp_path, monkeypatch):
    from core import files
    from core.session_store import DiskBackend

    def replace(a, b):
        raise OSError(17, "The system cannot move the file to a different disk drive")

    monkeypatch.setattr(files.os, "replace", replace)
    path = tmp_path / "state.json"
    DiskBackend._write_atomic(path, lambda tmp: tmp.write_text("{}"))
    assert path.read_text() == "{}"
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_a_second_run_removes_the_optional_files_that_only_the_first_run_wrote(client):
    """The feature map needs two numeric features. A later run on one feature has no map."""
    from python_scripts import config
    from python_scripts.plotting.plot_feature_map import MAP_FILE

    _run(client, _frame(), [0, 1, 2], [3], "Ridge")
    sid = client.get_cookie("digiterra_session").value
    token = config.set_session_scope(sid)
    try:
        folder = config.VIS_DIR.session_dir()
        assert (folder / MAP_FILE).is_file()
        (folder / "predictions.csv").write_text("kept", encoding="utf-8")

        run_id = uuid.uuid4().hex
        get_tracker(run_id, sid)
        run_model_training(run_id, _request([0], [3], "Linear"), sid, state.get_session_storage)

        assert "error" not in get_result(run_id)
        assert not (folder / MAP_FILE).exists()
        assert (folder / "model_performance.xlsx").is_file()
        assert (folder / "predictions.csv").read_text(encoding="utf-8") == "kept"
    finally:
        config.reset_session_scope(token)


def test_the_record_of_run_files_cannot_delete_a_file_outside_the_session_folder(tmp_path):
    from python_scripts import config

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("kept", encoding="utf-8")
    (session_dir / config.RUN_OUTPUTS_FILE).write_text('["../outside.txt", 7]', encoding="utf-8")
    config._remove_outputs_of_the_earlier_run(session_dir, ["a.png"])
    assert outside.read_text(encoding="utf-8") == "kept"


def test_a_file_uploaded_during_a_run_does_not_enter_the_record_of_that_run(client, monkeypatch):
    import json

    from python_scripts import config

    _run(client, _frame(), [0, 1, 2], [3], "Ridge")
    sid = client.get_cookie("digiterra_session").value
    session = state.get_session_storage(sid)
    first_file = dict(session["data_fingerprint"])

    run_id = uuid.uuid4().hex
    tracker = get_tracker(run_id, sid)
    original = tracker.begin_commit

    def upload_then_commit():
        # Another file arrives while the run is in progress.
        session["data_fingerprint"] = {"filename": "other.csv", "rows": 5, "columns": 2, "sha256": "0" * 64}
        original()

    monkeypatch.setattr(tracker, "begin_commit", upload_then_commit)
    token = config.set_session_scope(sid)
    try:
        run_model_training(run_id, _request([0, 1, 2], [3], "Linear"), sid, state.get_session_storage)
        assert "error" not in get_result(run_id)
        record = json.loads((config.VIS_DIR.session_dir() / "manifest.json").read_text(encoding="utf-8"))
    finally:
        config.reset_session_scope(token)
    assert record["model"]["name"] == "Linear"
    assert record["data"] == json.loads(json.dumps(first_file, default=str))


def test_two_predictions_of_one_session_at_once_each_answer_with_their_own_rows(client, monkeypatch):
    """A paused request used to read the file that a second request wrote in the pause."""
    import threading

    from python_scripts import app_prediction

    client.post("/upload", data={"file": (_csv(), "t.csv")})
    client.post("/preprocess", json={"indicators": [0, 1, 2], "predictors": [3], "stratify": 0})
    run_id = client.post("/process", json=_request([0, 1, 2], [3], "Linear")).get_json()["session_id"]
    for _ in range(2400):
        if get_result(run_id) is not None:
            break
        time.sleep(0.25)
    session = client.get_cookie("digiterra_session").value
    files = {"a": _frame().drop(columns="y").head(4), "b": _frame().drop(columns="y").tail(4) * 3}

    def ask(name, into):
        with app.test_client() as c:
            c.set_cookie("digiterra_session", session)
            answer = c.post("/predict", data={"predictFile": (_csv(files[name]), f"{name}.csv")})
            assert answer.status_code == 200, answer.get_json()
            body = answer.get_json()
            assert body["results"].endswith(body["results_file"])
            rows = pd.read_csv(io.BytesIO(c.get("/download/" + body["results_file"]).data))
            into[name] = (rows["Predicted_y"].tolist(), body["predictions_preview"])

    alone = {}
    ask("a", alone)
    ask("b", alone)
    assert alone["a"][0] != alone["b"][0]

    real = app_prediction.prediction
    first_wrote, second_done, calls = threading.Event(), threading.Event(), []

    def paused(df, *args, **kwargs):
        calls.append(1)
        out = real(df, *args, **kwargs)
        if len(calls) == 1:
            first_wrote.set()
            second_done.wait(timeout=2)
        return out

    monkeypatch.setattr(app_prediction, "prediction", paused)
    together = {}

    def second():
        ask("b", together)
        second_done.set()

    a = threading.Thread(target=ask, args=("a", together))
    a.start()
    assert first_wrote.wait(timeout=30)
    b = threading.Thread(target=second)
    b.start()
    a.join(60)
    b.join(60)
    assert together["a"] == alone["a"]
    assert together["b"] == alone["b"]


def test_a_move_of_staged_files_that_fails_partway_leaves_the_whole_earlier_set(tmp_path, monkeypatch):
    """The first file was the new one and the second the earlier one after a failed move."""
    from python_scripts import config

    monkeypatch.setattr(config.VIS_DIR, "_base", tmp_path)
    token = config.set_session_scope("partway")
    try:
        folder = config.VIS_DIR.session_dir()
        (folder / "a.txt").write_text("earlier")
        (folder / "b.txt").write_text("earlier")
        config.begin_output_staging()
        (config.VIS_DIR / "a.txt").write_text("new")
        (config.VIS_DIR / "b.txt").write_text("new")
        (config.VIS_DIR / "c.txt").write_text("new")
        real = config._move_staged_file

        def move(source, target):
            if config.STAGING_PREFIX in str(source) and "_earlier" not in str(source) and target.name == "b.txt":
                raise OSError("simulated write failure")
            return real(source, target)

        monkeypatch.setattr(config, "_move_staged_file", move)
        with pytest.raises(OSError, match="simulated"):
            config.commit_output_staging()
        assert {p.name: p.read_text() for p in folder.iterdir() if p.is_file()} == {
            "a.txt": "earlier",
            "b.txt": "earlier",
        }
        assert not [p for p in folder.iterdir() if p.is_dir()]
    finally:
        config.reset_session_scope(token)


def test_a_move_that_fails_puts_back_the_name_of_the_earlier_run(tmp_path, monkeypatch):
    """The folder kept the name of the failed run, so the earlier model could not be exported."""
    from python_scripts import config

    monkeypatch.setattr(config.VIS_DIR, "_base", tmp_path)
    token = config.set_session_scope("name-back")
    try:
        folder = config.VIS_DIR.session_dir()
        config.begin_output_staging()
        (config.VIS_DIR / "a.txt").write_text("first")
        config.commit_output_staging("first-run")
        assert config.read_run_id(folder) == "first-run"

        config.begin_output_staging()
        (config.VIS_DIR / "a.txt").write_text("second")

        def move(source, target):
            raise OSError("simulated write failure")

        monkeypatch.setattr(config, "_move_staged_file", move)
        with pytest.raises(OSError, match="simulated"):
            config.commit_output_staging("second-run")
        assert config.read_run_id(folder) == "first-run"
        assert (folder / "a.txt").read_text() == "first"
    finally:
        config.reset_session_scope(token)


def test_a_file_of_the_earlier_run_that_cannot_be_deleted_does_not_undo_the_run(client, tmp_path, monkeypatch):
    """One failed delete reported the run as failed and left the new files beside the earlier model."""
    from pathlib import Path

    from python_scripts import config

    sid = "f" * 32
    monkeypatch.setattr(config.VIS_DIR, "_base", tmp_path)
    token = config.set_session_scope(sid)
    try:
        folder = config.VIS_DIR.session_dir()
        config.begin_output_staging()
        (config.VIS_DIR / "scores.txt").write_text("first")
        (config.VIS_DIR / "feature_map.png").write_text("first map")
        config.commit_output_staging("first-run")

        config.begin_output_staging()
        (config.VIS_DIR / "scores.txt").write_text("second")
        real = Path.unlink

        def unlink(self, *args, **kwargs):
            if self.name == "feature_map.png":
                raise PermissionError("the file is open in another program")
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", unlink)
        assert config.commit_output_staging("second-run") == 1
        assert (folder / "scores.txt").read_text() == "second"
        assert config.read_run_id(folder) == "second-run"
        assert config.stale_outputs(folder) == ["feature_map.png"]

        # The file of the earlier run is in the folder, and no route serves it.
        client.set_cookie("digiterra_session", sid)
        assert client.get("/user-visualizations/feature_map.png").status_code == 404
        assert client.get("/download/feature_map.png").status_code == 404
        assert client.get("/download/scores.txt").status_code == 200

        # The next run deletes the file once the other program has closed it.
        monkeypatch.setattr(Path, "unlink", real)
        config.set_session_scope(sid)
        config.begin_output_staging()
        (config.VIS_DIR / "scores.txt").write_text("third")
        config.commit_output_staging("third-run")
        assert not (folder / "feature_map.png").exists()
        assert config.stale_outputs(folder) == []
    finally:
        config.reset_session_scope(token)


def test_a_stopped_run_that_does_not_end_gets_a_message_with_the_remedy(monkeypatch):
    # A fit that never returns (a deadlock in compiled code) holds its slot until the process ends.
    monkeypatch.setattr(jobs, "MAX_CONCURRENT_TRAINING", 1)
    jobs.acquire("s-stuck", "r-stuck")
    jobs.release_stopped("s-stuck", "r-stuck")
    try:
        with pytest.raises(jobs.SlotUnavailable, match="still finishing"):
            jobs.acquire("s-other", "r-other")
        jobs._stopping["r-stuck"] -= jobs.STOPPED_RUN_WAIT_SECONDS + 60
        with pytest.raises(jobs.SlotUnavailable, match="has not ended after 6 minutes.*start DiGiTerra again"):
            jobs.acquire("s-other", "r-other")
    finally:
        jobs.release("s-stuck", "r-stuck")
    jobs.acquire("s-other", "r-other")
    jobs.release("s-other", "r-other")
    assert not jobs._stopping


# --- a stopped run that still works while a new run of the session trains ----------


@pytest.mark.parametrize("stopped_run_ends", ["before_the_new_run_writes", "after_the_new_run_wrote"])
def test_a_stopped_run_that_ends_late_leaves_the_results_of_the_new_run(client, stopped_run_ends):
    """A stopped fit goes on to its next progress update (51 to 57 s for TabICL on Windows, 2026-12-24).

    The session starts a new run in that time. The stopped thread writes no model, no
    record and no file, and the removal of its staging folder leaves the folder of the new run.
    """
    import threading

    from python_scripts import config

    _run(client, _frame(), [0, 1, 2], [3], "Ridge")
    sid = client.get_cookie("digiterra_session").value
    store = state.get_session_storage(sid)
    token = config.set_session_scope(sid)
    try:
        folder = config.VIS_DIR.session_dir()
    finally:
        config.reset_session_scope(token)

    def held_run(model):
        run_id = uuid.uuid4().hex
        tracker = get_tracker(run_id, sid)
        original = tracker.begin_commit
        at_the_end, go = threading.Event(), threading.Event()

        def wait_then_commit():
            at_the_end.set()
            assert go.wait(120)
            original()

        tracker.begin_commit = wait_then_commit
        jobs.acquire(sid, run_id)

        def work():
            # The route sets the folder of the session for the thread of a run.
            config.set_session_scope(sid)
            try:
                run_model_training(run_id, _request([0, 1, 2], [3], model), sid, state.get_session_storage)
            finally:
                jobs.release(sid, run_id)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        assert at_the_end.wait(120)
        return run_id, thread, go

    # The first run has its plots in its staging folder and is inside its last step.
    stopped_id, stopped_thread, stopped_go = held_run("Linear")
    assert client.post("/stop-run").get_json()["stopped"] is True
    assert stopped_thread.is_alive()

    new_id, new_thread, new_go = held_run("Lasso")
    staged = sorted(p.parent.name for p in folder.glob(config.STAGING_PREFIX + "*/model_performance.xlsx"))
    assert len(staged) == 2

    def end_the_stopped_run():
        stopped_go.set()
        stopped_thread.join(120)
        assert not stopped_thread.is_alive()
        assert get_result(stopped_id) == {"error": STOPPED_MESSAGE, "cancelled": True, "session_id": stopped_id}

    if stopped_run_ends == "before_the_new_run_writes":
        end_the_stopped_run()
        # The folder of the new run stays, with its files.
        left = [p.parent.name for p in folder.glob(config.STAGING_PREFIX + "*/model_performance.xlsx")]
        assert len(left) == 1
        assert store["model_name"] == "Ridge"

    new_go.set()
    new_thread.join(120)
    assert "error" not in get_result(new_id)
    assert store["model_name"] == "Lasso"
    model_of_the_new_run = store["model"]
    files_of_the_new_run = {
        name: content for name, content in _folder_state(folder).items() if not name.startswith(config.STAGING_PREFIX)
    }
    assert "model_performance.xlsx" in files_of_the_new_run

    if stopped_run_ends == "after_the_new_run_wrote":
        end_the_stopped_run()

    assert store["model_name"] == "Lasso"
    assert store["model"] is model_of_the_new_run
    assert _folder_state(folder) == files_of_the_new_run
    assert list(folder.glob(config.STAGING_PREFIX + "*")) == []
    assert stopped_id not in jobs._stopping


@pytest.mark.parametrize(
    "given, expected",
    [
        ("my data (final).csv", "my data (final).csv"),
        ("C:\\Users\\a\\my data.csv", "my data.csv"),
        ("folder/été 1.csv", "été 1.csv"),
        ("a\nimport os.csv", "aimport os.csv"),
    ],
)
def test_the_original_name_has_no_folder_and_no_control_character(given, expected):
    assert original_upload_name(given) == expected

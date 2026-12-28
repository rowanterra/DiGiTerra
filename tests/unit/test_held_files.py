"""Files of a session that another program has open (Windows check of 2026-12-22).

On Windows a spreadsheet program or a PDF reader locks an open file. A run that wrote
a file with the same name trained to the end and then failed with "[Errno 13]
Permission denied", and a prediction answered 500 when predictions.csv was open.
The tests stand in for the lock by a refused write, because Linux and macOS do not
lock an open file. One test holds a real file and runs on Windows only.
"""

import io
import os
import threading
import time
import uuid
from pathlib import Path

import pandas as pd
import pytest

from app import app
from python_scripts import config, helpers
from python_scripts.preprocessing import run_clustering_pipeline
from python_scripts.preprocessing.progress_tracker import get_result
from tests.unit.test_features_2026_12_19 import _request
from tests.unit.test_run_control import _csv, _frame


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _train(client, model="Linear"):
    run = client.post("/process", json=_request([0, 1, 2], [3], model)).get_json()["session_id"]
    for _ in range(2400):
        if get_result(run) is not None:
            return get_result(run)
        time.sleep(0.25)
    raise AssertionError("the run did not end")


def _prepared(client):
    assert client.post("/upload", data={"file": (_csv(), "t.csv")}).status_code == 200
    assert (
        client.post("/preprocess", json={"indicators": [0, 1, 2], "predictors": [3], "stratify": 0}).status_code == 200
    )


def _session_folder(client) -> Path:
    token = config.set_session_scope(client.get_cookie("digiterra_session").value)
    try:
        return config.VIS_DIR.session_dir()
    finally:
        config.reset_session_scope(token)


def _staging_folders(folder: Path) -> list[Path]:
    return [path for path in folder.iterdir() if path.name.startswith(config.STAGING_PREFIX)]


def _hold(monkeypatch, *names):
    real = config.file_is_held
    monkeypatch.setattr(config, "file_is_held", lambda path: Path(path).name in names or real(path))


def test_a_file_that_is_not_open_elsewhere_is_not_held(tmp_path):
    path = tmp_path / "scores.xlsx"
    path.write_bytes(b"x")
    assert config.file_is_held(path) is False
    assert config.file_is_held(tmp_path / "absent.xlsx") is False
    assert path.read_bytes() == b"x"


@pytest.mark.skipif(os.name != "nt", reason="Windows locks a file that another program has open")
def test_a_file_that_another_handle_shares_for_reading_only_is_held(tmp_path):
    import ctypes
    from ctypes import wintypes

    path = tmp_path / "visualizations.pdf"
    path.write_bytes(b"first")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL
    handle = kernel.CreateFileW(str(path), 0x80000000, 0x1, None, 3, 0x80, None)
    assert handle not in (None, wintypes.HANDLE(-1).value), ctypes.get_last_error()
    try:
        assert config.file_is_held(path) is True
    finally:
        kernel.CloseHandle(handle)
    assert config.file_is_held(path) is False
    assert path.read_bytes() == b"first"


def test_a_run_stops_before_the_fit_when_a_file_of_the_earlier_run_is_open(client, monkeypatch):
    from sklearn.linear_model import LinearRegression

    _prepared(client)
    first = _train(client)
    assert "error" not in first, first
    folder = _session_folder(client)
    written = sorted(path.name for path in folder.iterdir() if path.is_file() and path.suffix in (".xlsx", ".pdf"))
    assert written, sorted(path.name for path in folder.iterdir())
    held = written[0]
    before = (folder / held).read_bytes()
    earlier_run = config.read_run_id(folder)

    _hold(monkeypatch, held)
    reached = []
    real_fit = LinearRegression.fit

    def fit(self, *args, **kwargs):
        reached.append(1)
        return real_fit(self, *args, **kwargs)

    monkeypatch.setattr(LinearRegression, "fit", fit)
    second = _train(client)
    assert second["error"] == config.held_file_message(held)
    assert "Errno" not in second["error"] and "Close the file" in second["error"]
    # The check runs before the fit.
    assert reached == []
    assert (folder / held).read_bytes() == before
    assert config.read_run_id(folder) == earlier_run
    # The result of a run is there a moment before its thread removes the folder.
    limit = time.monotonic() + 30
    while time.monotonic() < limit and _staging_folders(folder):
        time.sleep(0.05)
    assert not _staging_folders(folder)

    monkeypatch.setattr(config, "file_is_held", lambda path: False)
    third = _train(client)
    assert "error" not in third, third
    assert reached
    assert config.read_run_id(folder) != earlier_run


def _staged_session(tmp_path, monkeypatch):
    monkeypatch.setattr(config.VIS_DIR, "_base", tmp_path)
    token = config.set_session_scope("e" * 32)
    folder = config.VIS_DIR.session_dir()
    config.begin_output_staging()
    (config.VIS_DIR / "scores.xlsx").write_text("first")
    (config.VIS_DIR / "plot.png").write_text("first plot")
    config.commit_output_staging("first-run")
    config.begin_output_staging()
    (config.VIS_DIR / "scores.xlsx").write_text("second")
    (config.VIS_DIR / "plot.png").write_text("second plot")
    return token, folder


def test_a_file_opened_during_the_run_ends_the_run_with_the_plain_message(tmp_path, monkeypatch):
    token, folder = _staged_session(tmp_path, monkeypatch)
    try:
        monkeypatch.setattr(config, "HELD_FILE_WAIT_SECONDS", 0.6)
        _hold(monkeypatch, "scores.xlsx")
        started = time.monotonic()
        with pytest.raises(config.OutputFileHeld) as refused:
            config.commit_output_staging("second-run")
        assert time.monotonic() - started >= 0.5
        assert str(refused.value) == config.held_file_message("scores.xlsx")
        # No file moved, so the folder has the whole set and the name of the earlier run.
        assert (folder / "scores.xlsx").read_text() == "first"
        assert (folder / "plot.png").read_text() == "first plot"
        assert config.read_run_id(folder) == "first-run"
        assert not [path for path in folder.iterdir() if path.name.startswith(config.STAGING_PREFIX)]
    finally:
        config.reset_session_scope(token)


def test_a_file_that_is_held_for_a_moment_does_not_end_the_run(tmp_path, monkeypatch):
    token, folder = _staged_session(tmp_path, monkeypatch)
    try:
        release = time.monotonic() + 0.6
        monkeypatch.setattr(
            config, "file_is_held", lambda path: Path(path).name == "plot.png" and time.monotonic() < release
        )
        assert config.commit_output_staging("second-run") == 2
        assert time.monotonic() >= release
        assert (folder / "scores.xlsx").read_text() == "second"
        assert (folder / "plot.png").read_text() == "second plot"
        assert config.read_run_id(folder) == "second-run"
    finally:
        config.reset_session_scope(token)


def test_a_refused_write_during_the_move_gives_the_plain_message_and_the_earlier_files(tmp_path, monkeypatch):
    token, folder = _staged_session(tmp_path, monkeypatch)
    try:
        real = config._move_staged_file

        def move(source, target):
            if Path(target).parent == folder and Path(target).name == "scores.xlsx":
                raise PermissionError(13, "Permission denied", str(target))
            return real(source, target)

        monkeypatch.setattr(config, "_move_staged_file", move)
        with pytest.raises(config.OutputFileHeld) as refused:
            config.commit_output_staging("second-run")
        assert str(refused.value) == config.held_file_message("scores.xlsx")
        assert "Errno" not in str(refused.value)
        assert (folder / "scores.xlsx").read_text() == "first"
        assert (folder / "plot.png").read_text() == "first plot"
        assert config.read_run_id(folder) == "first-run"
    finally:
        config.reset_session_scope(token)


def _predict(client, frame):
    answer = client.post("/predict", data={"predictFile": (_csv(frame), "new.csv")})
    assert answer.status_code == 200, answer.get_json()
    body = answer.get_json()
    rows = pd.read_csv(io.BytesIO(client.get("/download/" + body["results_file"]).data))
    return body, rows


def test_a_prediction_succeeds_when_the_shared_predictions_file_is_open(client, monkeypatch):
    _prepared(client)
    assert "error" not in _train(client)
    new = _frame().drop(columns="y")
    _, first = _predict(client, new.head(12))
    assert len(first) == 12
    shared = pd.read_csv(io.BytesIO(client.get("/download/predictions.csv").data))
    assert len(shared) == 12

    def refused(own, target):
        raise PermissionError(13, "Permission denied", str(target))

    monkeypatch.setattr(helpers, "_update_shared_predictions", refused)
    body, second = _predict(client, new.tail(5) * 3)
    assert len(second) == 5
    assert len(body["predictions_preview"]["Predicted_y"]) == 5
    assert second["Predicted_y"].tolist() != first["Predicted_y"].head(5).tolist()
    # The shared copy on disk has the 12 rows of the earlier request, so no route serves it.
    assert len(pd.read_csv(_session_folder(client) / "predictions.csv")) == 12
    assert client.get("/download/predictions.csv").status_code == 404
    assert client.get("/download/predictions.xlsx").status_code == 404
    assert client.get("/download/predictions.xlsx?file=" + body["results_file"]).status_code == 200

    monkeypatch.undo()
    _, third = _predict(client, new.head(7))
    shared = pd.read_csv(io.BytesIO(client.get("/download/predictions.csv").data))
    assert len(third) == 7 and len(shared) == 7


def test_the_result_offers_no_graphics_pdf_when_the_pdf_on_disk_is_from_an_earlier_run(client, monkeypatch):
    """The flag read the disk only, so the page showed a button for a file that answers 404."""
    _prepared(client)
    first = _train(client)
    folder = _session_folder(client)
    assert first.get("graphics_pdf") is True and (folder / "visualizations.pdf").is_file(), first.get("graphics_pdf")

    real = Path.unlink
    lock = threading.Lock()

    def unlink(self, *args, **kwargs):
        with lock:
            if self.name == "visualizations.pdf":
                raise PermissionError(13, "Permission denied", str(self))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    # The second run draws no graphic, so the PDF on disk stays the one of the first run.
    monkeypatch.setattr(run_clustering_pipeline, "export_plots", lambda *args, **kwargs: None)
    assert (
        client.post("/preprocess", json={"indicators": [0, 1, 2], "predictors": [], "stratify": 0}).status_code == 200
    )
    run = client.post("/process", json=_request([0, 1, 2], [], "kmeans")).get_json()
    second = None
    for _ in range(2400):
        second = get_result(run["session_id"])
        if second is not None:
            break
        time.sleep(0.25)
    assert second is not None and "error" not in second, second
    assert (folder / "visualizations.pdf").is_file()
    assert "visualizations.pdf" in config.stale_outputs(folder)
    assert second["graphics_pdf"] is False
    assert client.get("/user-visualizations/visualizations.pdf").status_code == 404

"""Work that overlaps in one process gives the graphics of the same work done alone."""

import io
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from app import app
from core import state
from core.files import copy_beside_then_replace, error_text, windows_name_problem
from python_scripts import config
from python_scripts.app_model_training import run_model_training
from python_scripts.plotting import plot_shap_summary_graphic as shap_graphic
from python_scripts.plotting import plot_style
from python_scripts.preprocessing.progress_tracker import get_result, get_tracker
from tests.unit.test_features_2026_12_19 import _request

ROOT = Path(__file__).resolve().parents[2]
DIABETES = ("diabetes.csv", list(range(10)), [10], "Linear")
IRIS = ("iris.csv", [0, 1, 2, 3], [4], "Logistic_classifier")
CLUSTERS = ("iris.csv", [0, 1, 2, 3], [], "kmeans")


def _session(csv_name):
    client = app.test_client()
    with open(ROOT / "examples" / csv_name, "rb") as f:
        r = client.post("/upload", data={"file": (f, csv_name)}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    return client, client.get_cookie("digiterra_session").value


def _train(sid, features, target, model, run_id, **settings):
    get_tracker(run_id, sid)
    token = config.set_session_scope(sid)
    try:
        run_model_training(run_id, _request(features, target, model, **settings), sid, state.get_session_storage)
    finally:
        config.reset_session_scope(token)
    assert "error" not in get_result(run_id), get_result(run_id)


def _files(sid):
    """The pictures and PDF files of a session. A run number in a name and the PDF date are left out."""
    token = config.set_session_scope(sid)
    try:
        folder = config.VIS_DIR.current()
    finally:
        config.reset_session_scope(token)
    out = {}
    for path in sorted(folder.iterdir()):
        name = re.sub(r"_\d{12,}(?=\.png$)", "", path.name)
        if path.suffix == ".png":
            out[name] = path.read_bytes()
        elif path.suffix == ".pdf":
            out[name] = re.sub(rb"/CreationDate \(.*?\)", b"", path.read_bytes())
    return out


def _explore(client):
    for path, body in (
        ("/correlationMatrices", {"colsIgnore": "all"}),
        ("/sample-map", {"colsIgnore": "all", "method": "pca"}),
    ):
        r = client.post(path, json=body)
        assert r.status_code == 200, r.get_json()


def _together(*jobs):
    errors = []
    start = threading.Barrier(len(jobs))

    def run(job):
        try:
            start.wait(30)
            job()
        except BaseException as error:  # noqa: BLE001 - raised again in the test
            errors.append(error)

    threads = [threading.Thread(target=run, args=(job,)) for job in jobs]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(300)
    if errors:
        raise errors[0]


def _assert_same_files(found, alone):
    assert sorted(found) == sorted(alone)
    assert [name for name in alone if found[name] != alone[name]] == []


@pytest.fixture(scope="module")
def alone():
    """The files of each run with nothing else at work, and of Data Exploration of the diabetes table."""
    out = {}
    for work in (DIABETES, IRIS):
        client, sid = _session(work[0])
        _train(sid, *work[1:], f"alone-{work[3]}-{time.time_ns()}")
        out[work[3]] = _files(sid)
    client, sid = _session(DIABETES[0])
    _explore(client)
    out["explore"] = _files(sid)
    return out


def test_evaluate_and_a_map_during_a_run_change_no_graphic_of_the_session(alone):
    client, sid = _session(DIABETES[0])
    ended = threading.Event()

    def explore():
        rounds = 0
        while not ended.is_set() or not rounds:
            _explore(client)
            rounds += 1

    def train():
        try:
            _train(sid, *DIABETES[1:], f"one-session-{time.time_ns()}")
        finally:
            ended.set()

    _together(explore, train)
    assert len(alone["Linear"]) > 8 and len(alone["explore"]) >= 4
    _assert_same_files(_files(sid), {**alone["explore"], **alone["Linear"]})


def test_runs_of_two_sessions_at_the_same_time_keep_their_own_graphics(alone):
    sessions = [(_session(work[0])[1], work) for work in (DIABETES, IRIS)]
    for _turn in range(2):
        _together(
            *(
                lambda sid=sid, work=work: _train(sid, *work[1:], f"two-{work[3]}-{time.time_ns()}")
                for sid, work in sessions
            )
        )
        for sid, work in sessions:
            _assert_same_files(_files(sid), alone[work[3]])


def test_a_run_started_right_after_a_stop_has_whole_graphics(alone):
    _client, sid = _session(DIABETES[0])
    for turn in range(4):
        first = f"stopped-{time.time_ns()}"
        tracker = get_tracker(first, sid)
        drawing = threading.Event()
        original = tracker.update_stage

        def update(stage, status, progress, message=None, original=original, drawing=drawing, turn=turn):
            original(stage, status, progress, message)
            if stage == "visualization" and progress > 5 * turn:
                drawing.set()

        tracker.update_stage = update

        def stopped(run_id=first):
            token = config.set_session_scope(sid)
            try:
                run_model_training(run_id, _request(*DIABETES[1:]), sid, state.get_session_storage)
            finally:
                config.reset_session_scope(token)

        thread = threading.Thread(target=stopped)
        thread.start()
        assert drawing.wait(120)
        assert tracker.cancel() is True
        _train(sid, *DIABETES[1:], f"next-{time.time_ns()}")
        thread.join(120)
        assert get_result(first)["cancelled"] is True
        _assert_same_files(_files(sid), alone["Linear"])


@pytest.mark.parametrize(
    "work, settings",
    [
        (DIABETES, {"learningCurve": True}),
        ((*DIABETES[:3], "RF"), {}),
        ((*DIABETES[:3], "K-Nearest"), {}),
        (IRIS, {}),
        ((*IRIS[:3], "RF_classifier"), {}),
        (CLUSTERS, {}),
    ],
)
def test_every_figure_of_a_run_is_drawn_in_a_drawing_step(monkeypatch, work, settings):
    outside = []
    original = plt.figure

    def figure(*args, **kwargs):
        if not plot_style.drawing_here():
            outside.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(plt, "figure", figure)
    client, sid = _session(work[0])
    _explore(client)
    r = client.post("/pairplot", json={"colsIgnore": "all", "x": "bmi", "y": "bp"}) if work[0] == DIABETES[0] else None
    assert r is None or r.status_code == 200, r.get_json()
    _train(sid, *work[1:], f"guard-{work[3]}-{time.time_ns()}", **settings)
    assert outside == []
    assert plt.get_fignums() == []


def test_no_source_line_takes_the_figures_of_other_work():
    for path in (ROOT / "python_scripts").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert 'plt.close("all")' not in text, path
        assert "np.random.seed(" not in text, path


def test_a_slow_shap_computation_does_not_hold_the_drawing_step(monkeypatch):
    seen = []
    original = shap_graphic.shap.KernelExplainer.shap_values

    def shap_values(self, *args, **kwargs):
        seen.append(plot_style.drawing_here())
        return original(self, *args, **kwargs)

    monkeypatch.setattr(shap_graphic.shap.KernelExplainer, "shap_values", shap_values)
    _client, sid = _session(IRIS[0])
    _train(sid, *IRIS[1:], f"shap-{time.time_ns()}")
    assert seen and not any(seen)


def test_a_drawing_step_closes_its_figures_and_restores_the_style_after_an_error():
    size = plt.rcParams["font.size"]
    with pytest.raises(ZeroDivisionError), plot_style.drawing():
        plt.figure()
        plt.rcParams["font.size"] = 33
        raise ZeroDivisionError
    assert plt.get_fignums() == []
    assert plt.rcParams["font.size"] == size
    assert not plot_style.drawing_here()


def test_the_random_generator_of_the_shap_method_is_apart_for_each_thread():
    kernel = shap_graphic._shap_kernel
    shap_graphic._own_random.generator = np.random.RandomState(4)
    try:
        other = []
        thread = threading.Thread(target=lambda: other.append(kernel.np.random))
        thread.start()
        thread.join()
        assert other == [np.random]
        assert kernel.np.random.randint(1000) == np.random.RandomState(4).randint(1000)
        assert kernel.np.array is np.array
    finally:
        del shap_graphic._own_random.generator


def test_a_save_on_a_full_disk_keeps_the_earlier_file(tmp_path, monkeypatch):
    source, target = tmp_path / "new.pdf", tmp_path / "saved.pdf"
    source.write_bytes(b"new" * 100)
    target.write_bytes(b"earlier")

    def full(_source, destination):
        Path(destination).write_bytes(b"ne")
        raise OSError(28, "No space left on device", str(destination))

    with monkeypatch.context() as patch:
        patch.setattr("core.files.shutil.copyfile", full)
        with pytest.raises(OSError):
            copy_beside_then_replace(source, target)
    assert target.read_bytes() == b"earlier"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.pdf", "saved.pdf"]
    copy_beside_then_replace(source, target)
    assert target.read_bytes() == source.read_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.pdf", "saved.pdf"]


@pytest.mark.parametrize("number", [13, 28, 30, 5])
def test_an_error_text_has_no_path_of_the_server(number):
    path = os.path.join(str(config.VIS_DIR.base), "abc", "visualizations.pdf")
    text = error_text(OSError(number, "Reason", path))
    assert "output folder" in text and os.sep not in text and "abc" not in text
    assert error_text(ValueError("a sentence")) == "a sentence"


def test_exploration_in_a_folder_without_write_access_shows_no_path(monkeypatch):
    client, _sid = _session(IRIS[0])

    def refuse(*_args, **_kwargs):
        raise OSError(30, "Read-only file system", os.path.join(str(config.VIS_DIR.base), "abc"))

    monkeypatch.setattr("routes.exploration.ensure_user_vis_dir", refuse)
    r = client.post("/sample-map", json={"colsIgnore": "all"})
    assert r.status_code == 400
    assert "output folder" in r.get_json()["error"] and os.sep not in r.get_json()["error"]


@pytest.mark.parametrize("route", ["/sample-map", "/correlationMatrices"])
def test_an_unusual_list_of_columns_gets_an_answer(route):
    client, _sid = _session(IRIS[0])
    for columns in (None, 1, "0", [[0]], [0, 99], [0.5, 1], [True, False], {}):
        r = client.post(route, json={"colsIgnore": columns, "method": "pca"})
        assert r.status_code == 400 and r.get_json()["error"], columns
    assert client.post(route, json={"method": "pca"}).status_code == 400
    assert client.post(route, json={"colsIgnore": [0, 0, 1, 1], "method": "pca"}).status_code == 200


def test_a_deeply_nested_list_of_a_join_gets_an_answer():
    client, _sid = _session(IRIS[0])
    for text in ("[" * 100_000 + "]" * 100_000, json.dumps([["a"]]), "{}"):
        for route in ("/join/check", "/join/apply"):
            with open(ROOT / "examples" / IRIS[0], "rb") as f:
                body = {"file": (f, "second.csv"), "firstColumns": text, "secondColumns": text}
                r = client.post(route, data=body, content_type="multipart/form-data")
            assert r.status_code == 400 and r.get_json()["error"], route


def test_a_save_over_a_read_only_file_is_refused(tmp_path):
    source, target = tmp_path / "new.pdf", tmp_path / "saved.pdf"
    source.write_bytes(b"new")
    target.write_bytes(b"earlier")
    target.chmod(0o444)
    with pytest.raises(PermissionError):
        copy_beside_then_replace(source, target)
    assert target.read_bytes() == b"earlier"
    target.chmod(0o644)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.pdf", "saved.pdf"]


@pytest.mark.parametrize("fails_at", [None, "keep", "copy", "put back"])
def test_a_refused_rename_never_loses_the_earlier_file(tmp_path, monkeypatch, fails_at):
    source, target = tmp_path / "new.pdf", tmp_path / "saved.pdf"
    source.write_bytes(b"new")
    target.write_bytes(b"earlier")
    original = shutil.copyfile

    def copyfile(start, end):
        start, end = Path(start), Path(end)
        step = "partial" if end.suffix == ".part" else "copy" if start.suffix == ".part" else None
        step = step or ("keep" if start == target else "put back")
        if fails_at == step or (fails_at == "put back" and step == "copy"):
            end.write_bytes(b"ne")
            raise OSError(28, "No space left on device", str(end))
        return original(start, end)

    def replace(*_args):
        raise OSError(17, "The system cannot move the file to a different disk drive")

    monkeypatch.setattr("core.files.shutil.copyfile", copyfile)
    monkeypatch.setattr("core.files.os.replace", replace)
    if fails_at is None:
        copy_beside_then_replace(source, target)
        assert target.read_bytes() == b"new"
    else:
        with pytest.raises(OSError):
            copy_beside_then_replace(source, target)
        others = [p for p in tmp_path.iterdir() if p != source]
        assert b"earlier" in [p.read_bytes() for p in others]
        assert fails_at == "put back" or others == [target]


def test_names_that_windows_does_not_save_are_found():
    for name in ("CON.zip", "aux.pdf", "NUL", "com1.tar.gz", "LPT\u00b2.csv", "con .txt", "a.zip:hidden"):
        assert windows_name_problem(name), name
    for name in ("console.zip", "auxiliary.pdf", "com10.csv", "a.con", "results.pdf", ".hidden"):
        assert windows_name_problem(name) is None, name


ODD_NAMES = ["$\\undefined$", "price $a$ b$", "bell\x07x", "x" * 490]


def _odd_session(name):
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", name])
    table["kind"] = [f"{name}1", f"{name}2"] * 30
    table["y" + name] = table["a"] * 2 + rng.normal(size=60)
    client = app.test_client()
    file = (io.BytesIO(table.to_csv(index=False).encode()), "odd.csv")
    assert client.post("/upload", data={"file": file}, content_type="multipart/form-data").status_code == 200
    return client, client.get_cookie("digiterra_session").value


@pytest.mark.parametrize("name", ODD_NAMES)
def test_data_exploration_draws_every_column_name(name):
    client, _sid = _odd_session(name)
    for path, body in (
        ("/correlationMatrices", {}),
        ("/pairplot", {"x": "a", "y": name}),
        ("/sample-map", {"colorBy": name}),
        ("/sample-map", {"colorBy": "kind"}),
    ):
        r = client.post(path, json={"colsIgnore": "all", **body})
        assert r.status_code == 200, r.get_json()
        image = r.get_json().get("pairplot_image")
        assert image is None or client.get(image).status_code == 200


@pytest.mark.parametrize("name", ODD_NAMES)
def test_a_run_draws_every_column_name_and_class_name(name):
    _client, sid = _odd_session(name)
    _train(sid, [0, 1, 2], [4], "RF", f"odd-{time.time_ns()}")
    _train(sid, [0, 1, 2], [3], "Logistic_classifier", f"odd-{time.time_ns()}")
    _train(sid, [0, 1, 2], [], "kmeans", f"odd-{time.time_ns()}")


def test_text_with_dollar_signs_is_drawn_as_written():
    with plot_style.drawing():
        figure = plt.figure()
        assert figure.text(0, 0, "$K_d$").get_parse_math() is False

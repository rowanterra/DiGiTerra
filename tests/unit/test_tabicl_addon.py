"""TabICL 2, the pretrained model of the optional install (requirements/nn.txt).

The first tests run on every installation. The tests marked needs_tabicl need the
tabicl package and PyTorch. The tests marked needs_weights also read the weights
files: they run when the files are on the computer, or when
DIGITERRA_TEST_TABICL_DOWNLOAD is 1, and are skipped otherwise.
"""

import io
import json
import os
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from python_scripts.nn import INSTALL_COMMAND
from python_scripts.nn import tabicl_models as tm
from python_scripts.nn.trainers import (
    NN_MODEL_INFO,
    TABICL_MODELS,
    estimator_module,
    registry_entries,
    search_grid,
    small_table_message,
    tabicl_message,
)

ROOT = Path(__file__).resolve().parents[2]
_INSTALLED = tm.tabicl_installed()
_WEIGHTS = _INSTALLED and (
    os.environ.get("DIGITERRA_TEST_TABICL_DOWNLOAD") == "1"
    or all(tm.weights_on_this_computer(task) for task in tm.WEIGHTS_FILES)
)
needs_tabicl = pytest.mark.skipif(not _INSTALLED, reason="tabicl is not installed (requirements/nn.txt)")
needs_weights = pytest.mark.skipif(not _WEIGHTS, reason="the TabICL weights files are not on this computer")

# A child process in which `import tabicl` fails, as on an installation with PyTorch alone.
_NO_TABICL = textwrap.dedent(
    """
    import importlib.abc, json, sys

    class NoTabICL(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "tabicl" or name.startswith("tabicl."):
                raise ModuleNotFoundError("No module named 'tabicl'", name="tabicl")
            return None

    sys.meta_path.insert(0, NoTabICL())
    from app import app
    from python_scripts.model_registry import NN_MODELS
    listed = app.test_client().get("/nn-models").get_json()
    print(json.dumps({
        "networks": sorted(NN_MODELS),
        "listed": sorted(m["name"] for m in listed["models"]),
        "loaded": sorted(m for m in sys.modules if m in ("tabicl", "huggingface_hub", "torch")),
    }))
    """
)


def _frame(rows=160, seed=3):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, 3)), columns=list("abc"))
    frame["y"] = frame.a * 2 + np.sin(frame.b) + rng.normal(scale=0.1, size=rows)
    return frame


def _xy(rows=160):
    frame = _frame(rows)
    return frame[list("abc")].to_numpy(copy=True), frame["y"].to_numpy(copy=True)


# --- on every installation ---------------------------------------------------------


def test_without_tabicl_the_two_models_are_not_offered_and_nothing_is_imported():
    out = subprocess.run(
        [sys.executable, "-c", _NO_TABICL], cwd=ROOT, capture_output=True, text=True, timeout=300, check=False
    )
    assert out.returncode == 0, out.stderr[-2000:]
    state = json.loads(out.stdout.strip().splitlines()[-1])
    assert not set(state["networks"]) & TABICL_MODELS
    assert not set(state["listed"]) & TABICL_MODELS
    assert state["loaded"] == []


def test_registry_entries_leave_tabicl_out_when_the_package_is_missing(monkeypatch):
    monkeypatch.setattr("python_scripts.nn.trainers.torch_installed", lambda: True)
    monkeypatch.setattr("python_scripts.nn.trainers.tabicl_installed", lambda: False)
    assert set(registry_entries()) == set(NN_MODEL_INFO) - TABICL_MODELS
    monkeypatch.setattr("python_scripts.nn.trainers.tabicl_installed", lambda: True)
    assert set(registry_entries()) == set(NN_MODEL_INFO)


def test_the_run_note_states_the_training_rows_and_the_weights_file():
    assert tabicl_message("TorchMLP", 500) is None
    assert tabicl_message("TabICL", None) is None
    assert small_table_message("TabICL", 96) is None
    text = tabicl_message("TabICL", 128)
    assert "128 training rows" in text and "model file contains these rows" in text and "114 MB" in text
    assert "110 MB" in tabicl_message("TabICL_classifier", 40)


def test_the_names_modules_and_search_grid_of_the_two_models():
    assert {"TabICL", "TabICL_classifier"} == TABICL_MODELS
    assert estimator_module("TabICL") == "python_scripts.nn.tabicl_models"
    assert estimator_module("TorchMLP") == "python_scripts.nn.estimators"
    assert search_grid("TabICL_classifier") == {"n_estimators": [4, 8, 16]}
    assert "learning_rate" in search_grid("TorchMLP")


def test_the_model_file_allows_the_two_tabicl_types_and_no_type_of_the_tabicl_package():
    from python_scripts.reporting import artifact

    assert set(tm.ESTIMATOR_TYPES) <= set(artifact.NN_TRUSTED_TYPES) <= artifact.TRUSTED_TYPES
    assert not [t for t in artifact.TRUSTED_TYPES if t.startswith(("tabicl", "torch", "huggingface"))]


def test_the_weights_are_fixed_to_one_revision_and_two_hashes():
    assert len(tm.WEIGHTS_REVISION) == 40
    for task in ("regression", "classification"):
        name, digest, size = tm.WEIGHTS_FILES[task]
        assert name.endswith(".ckpt") and len(digest) == 64 and size > 100_000_000
        assert tm.weights_url(task) == f"https://huggingface.co/jingang/TabICL/resolve/{tm.WEIGHTS_REVISION}/{name}"


def test_a_weights_file_with_other_content_is_not_read(tmp_path, monkeypatch):
    name = tm.WEIGHTS_FILES["regression"][0]
    (tmp_path / name).write_bytes(b"not the weights")
    monkeypatch.setenv(tm.WEIGHTS_FOLDER_VARIABLE, str(tmp_path))
    with pytest.raises(RuntimeError, match="does not have the expected content"):
        tm.weights_file("regression")
    assert tm.weights_on_this_computer("regression") is True
    assert tm.weights_on_this_computer("classification") is False
    with pytest.raises(RuntimeError, match="has no file tabicl-classifier"):
        tm.weights_file("classification")


@pytest.mark.parametrize("value", [0, 33, 2.5, True, "8"])
def test_a_number_of_passes_outside_1_to_32_stops_the_fit_with_the_setting_name(value):
    X, y = _xy(40)
    with pytest.raises(ValueError, match="n_estimators"):
        tm.PretrainedTabICLRegressor(n_estimators=value).fit(X, y)


@pytest.mark.parametrize("rows, columns", [(tm.MAX_TRAINING_ROWS + 1, 2), (2001, 50)])
def test_a_table_above_the_row_or_cell_limit_stops_the_fit_with_both_counts(rows, columns):
    X = np.zeros((rows, columns))
    with pytest.raises(ValueError) as stopped:
        tm.PretrainedTabICLRegressor().fit(X, np.zeros(rows))
    text = str(stopped.value)
    assert f"{rows:,} training rows" in text and f"{rows * columns:,} cells" in text
    assert "5,000 training rows" in text and "100,000 training cells" in text


def test_a_blank_in_the_features_stops_the_fit():
    X, y = _xy(40)
    X[3, 1] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        tm.PretrainedTabICLRegressor().fit(X, y)


# --- with the tabicl package -------------------------------------------------------


@needs_tabicl
def test_with_the_download_off_a_missing_weights_file_gives_the_address_and_the_folder_variable(monkeypatch):
    import huggingface_hub

    def not_cached(*args, **kwargs):
        assert kwargs.get("local_files_only") is True, "a download was asked for"
        raise FileNotFoundError("not in the cache")

    monkeypatch.delenv(tm.WEIGHTS_FOLDER_VARIABLE, raising=False)
    monkeypatch.setenv(tm.DOWNLOAD_VARIABLE, "0")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", not_cached)
    with pytest.raises(RuntimeError) as stopped:
        tm.weights_file("classification")
    text = str(stopped.value)
    assert tm.weights_url("classification") in text and tm.WEIGHTS_FOLDER_VARIABLE in text
    assert tm.weights_on_this_computer("classification") is False


@needs_tabicl
def test_a_failed_download_gives_a_message_and_asks_for_the_fixed_revision(monkeypatch):
    import huggingface_hub

    asked = []

    def offline(repository, name, **kwargs):
        asked.append((repository, name, kwargs.get("revision"), bool(kwargs.get("local_files_only"))))
        raise OSError("no connection")

    monkeypatch.delenv(tm.WEIGHTS_FOLDER_VARIABLE, raising=False)
    monkeypatch.delenv(tm.DOWNLOAD_VARIABLE, raising=False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(RuntimeError, match="the download from huggingface.co failed"):
        tm.weights_file("regression")
    name = tm.WEIGHTS_FILES["regression"][0]
    assert asked == [
        ("jingang/TabICL", name, tm.WEIGHTS_REVISION, True),
        ("jingang/TabICL", name, tm.WEIGHTS_REVISION, False),
    ]


def _stored(model, X, y):
    """A model with the state of a fit, written by hand, so that no weights file is read."""
    name, digest, _size = tm.WEIGHTS_FILES[model._task]
    model.X_train_, model.y_train_ = np.ascontiguousarray(X), np.ascontiguousarray(y)
    model.n_features_in_ = X.shape[1]
    model.weights_file_, model.weights_sha256_ = name, digest
    return model


@needs_tabicl
@pytest.mark.parametrize("damage", ["not finite", "columns", "rows", "weights", "codes", "passes"])
def test_a_model_file_with_rows_that_do_not_fit_the_settings_is_refused(damage):
    from python_scripts.reporting import artifact

    X, y = _xy(60)
    if damage == "codes":
        model = _stored(tm.PretrainedTabICLClassifier(), X, (y > 0).astype(np.int64))
        model.classes_ = np.array(["high", "low"])
        model.y_train_[0] = 7
    else:
        model = _stored(tm.PretrainedTabICLRegressor(), X, y)
    if damage == "not finite":
        model.X_train_[2, 0] = np.inf
    elif damage == "columns":
        model.n_features_in_ = 5
    elif damage == "rows":
        model.y_train_ = model.y_train_[:-1].copy()
    elif damage == "weights":
        model.weights_sha256_ = "0" * 64
    elif damage == "passes":
        model.n_estimators = 500
    with pytest.raises(artifact.ArtifactError, match="could not be read"):
        artifact.loads(artifact.dumps({"model": model}))


@needs_tabicl
def test_a_model_file_opens_without_a_read_of_the_weights_and_states_its_training_rows(monkeypatch):
    import skops.io as sio

    from python_scripts.reporting import artifact

    def no_weights(task):
        raise AssertionError("the weights file was asked for")

    monkeypatch.setattr(tm, "weights_file", no_weights)
    X, y = _xy(60)
    data = artifact.dumps({"model": _stored(tm.PretrainedTabICLRegressor(n_estimators=4), X, y)})
    assert sio.get_untrusted_types(data=data) == ["python_scripts.nn.tabicl_models.PretrainedTabICLRegressor"]
    assert artifact.untrusted_types(data) == []
    loaded = artifact.loads(data)
    assert np.array_equal(loaded["model"].X_train_, X) and loaded["model"].n_estimators == 4
    held = artifact.training_rows_held(loaded)
    assert held["rows"] == 60 and held["where"] == "PretrainedTabICLRegressor.X_train_"


@needs_tabicl
def test_a_tabicl_file_opened_without_the_package_names_the_install_command(monkeypatch):
    from python_scripts.reporting import artifact

    X, y = _xy(60)
    data = artifact.dumps({"model": _stored(tm.PretrainedTabICLRegressor(), X, y)})

    def missing():
        raise RuntimeError(f"needs the tabicl package. Run `{INSTALL_COMMAND}`")

    monkeypatch.setattr(tm, "require_tabicl", missing)
    with pytest.raises(artifact.ArtifactError, match="requirements/nn.txt"):
        artifact.loads(data)


# --- with the weights files --------------------------------------------------------


@needs_weights
def test_one_seed_gives_the_same_predictions_and_a_reloaded_model_too():
    from python_scripts.reporting import artifact

    X, y = _xy()
    first = tm.PretrainedTabICLRegressor(n_estimators=2, random_state=5).fit(X[:120], y[:120])
    second = tm.PretrainedTabICLRegressor(n_estimators=2, random_state=5).fit(X[:120], y[:120])
    predicted = first.predict(X[120:])
    assert predicted.shape == (40,)
    assert np.corrcoef(predicted, y[120:])[0, 1] > 0.95
    assert np.array_equal(predicted, second.predict(X[120:]))
    assert first.weights_sha256_ == tm.WEIGHTS_FILES["regression"][1]
    data = artifact.dumps({"model": first})
    assert len(data) < 200_000, "the weights are not in the model file"
    loaded = artifact.loads(data)["model"]
    assert np.array_equal(loaded.predict(X[120:]), predicted)


@needs_weights
def test_two_targets_give_two_columns():
    X, y = _xy(80)
    Y = np.column_stack([y, -3 * y])
    model = tm.PretrainedTabICLRegressor(n_estimators=1, random_state=0).fit(X[:60], Y[:60])
    predicted = model.predict(X[60:])
    assert predicted.shape == (20, 2)
    assert np.corrcoef(predicted[:, 0], predicted[:, 1])[0, 1] < -0.9


@needs_weights
def test_the_classifier_returns_the_labels_and_probabilities_in_the_order_of_the_classes():
    from python_scripts.reporting import artifact

    X, y = _xy()
    labels = np.where(y > 1, "high", np.where(y < -1, "low", "mid"))
    model = tm.PretrainedTabICLClassifier(n_estimators=2, random_state=1).fit(X[:120], labels[:120])
    assert list(model.classes_) == ["high", "low", "mid"]
    proba = model.predict_proba(X[120:])
    assert proba.shape == (40, 3) and np.allclose(proba.sum(axis=1), 1, atol=1e-5)
    predicted = model.predict(X[120:])
    assert np.array_equal(predicted, model.classes_[proba.argmax(axis=1)])
    assert (predicted == labels[120:]).mean() > 0.8
    loaded = artifact.loads(artifact.dumps({"model": model}))["model"]
    assert np.array_equal(loaded.predict_proba(X[120:]), proba)


@pytest.fixture
def client():
    from app import app

    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _predict(client, frame):
    answer = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(frame[list("abc")].to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    assert answer.status_code == 200, answer.get_json()
    return np.array(answer.get_json()["predictions_preview"]["Predicted_y"], dtype=float)


@needs_tabicl
def test_the_routes_list_tabicl_for_the_advanced_form_with_its_note_and_one_setting(client):
    listed = {m["name"]: m for m in client.get("/nn-models").get_json()["models"]}
    assert listed["TabICL"]["pretrained"] is True and listed["TabICL"]["label"] == "TabICL 2 (pretrained)"
    assert listed["TabICL_classifier"]["task"] == "classification"
    assert listed["TorchMLP"]["pretrained"] is False
    guided = client.get("/models").get_json()
    assert not {m["name"] for task in guided.values() for m in task} & TABICL_MODELS
    defaults = client.get("/model-defaults/TabICL").get_json()
    assert "pretrained model" in defaults["note"] and "huggingface.co" in defaults["note"]
    by_name = {p["name"]: p for p in defaults["params"]}
    assert set(by_name) == {"n_estimators", "random_state"}
    assert by_name["n_estimators"]["default"] == 8 and "From 1 to 32" in by_name["n_estimators"]["help"]
    assert client.get("/model-defaults/TorchMLP").get_json()["note"] is None


@needs_weights
def test_a_tabicl_run_has_the_records_of_a_run_the_note_and_a_bundle_that_predicts_the_same(client, monkeypatch):
    from app import app
    from tests.unit.test_features_2026_12_19 import _run

    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    # The SHAP plot calls the model about 130 times and is left out of this test.
    monkeypatch.setenv("DIGITERRA_SHAP_MAX_SECONDS", "1")
    frame = _frame()
    result = _run(client, frame, [0, 1, 2], [3], "TabICL", modelingMode="advanced", estimatorParams={"n_estimators": 2})
    assert float(result["valscore"]) > 0.9
    assert result["model_params"]["n_estimators"] == 2
    codes = {w["code"]: w["message"] for w in result["data_checks"]["warnings"]}
    assert "128 training rows" in codes["tabicl_training_rows"]
    assert "network_small_table" not in codes
    shared = client.get("/share-info").get_json()
    assert shared["training_rows_in_model"]["rows"] == 128
    new = frame.iloc[:15]
    before = _predict(client, new)
    exported = client.get("/export-bundle")
    assert exported.status_code == 200, exported.get_data(as_text=True)[:300]
    with app.test_client() as other:
        other.set_cookie("digiterra_session", uuid.uuid4().hex)
        loaded = other.post(
            "/import-bundle",
            data={"bundle": (io.BytesIO(exported.data), "model_bundle.zip")},
            content_type="multipart/form-data",
        )
        assert loaded.status_code == 200, loaded.get_data(as_text=True)[:300]
        after = _predict(other, new)
    assert after == pytest.approx(before, rel=1e-9, abs=1e-9)


@needs_weights
def test_a_setting_that_tabicl_does_not_have_stops_the_run_with_its_name(client):
    from tests.unit.test_features_2026_12_19 import _run

    answer = _run(
        client,
        _frame(),
        [0, 1, 2],
        [3],
        "TabICL",
        expect_error=True,
        modelingMode="advanced",
        estimatorParams={"learning_rate": 0.1},
    )
    assert "learning_rate" in json.dumps(answer)


# --- the SHAP plot of a model with a slow prediction ----------------------------------


class _Clock:
    """A clock that the test moves, in place of the clock of the computer.

    The estimate is the difference of two timed calls. With real waits, a loaded macOS
    runner changed that difference, and the test failed there on two commits (GitHub,
    2026-12-24). With this clock the time of a call is the time that the model states.
    """

    def __init__(self):
        self.now = 0.0

    def perf_counter(self):
        return self.now


class _Slow:
    """A model whose prediction takes a fixed time for each row, like a pretrained model."""

    def __init__(self, seconds_each_row, clock):
        self.seconds_each_row = seconds_each_row
        self.clock = clock
        self.rows_asked = []

    def predict(self, X):
        self.rows_asked.append(len(X))
        self.clock.now += self.seconds_each_row * len(X)
        return np.asarray(X)[:, 0] * 2.0


def _simulated_clock(monkeypatch):
    from python_scripts.plotting import plot_shap_summary_graphic as shap_plot

    clock = _Clock()
    monkeypatch.setattr(shap_plot, "time", clock)
    return clock


def test_the_shap_plot_of_a_slow_model_is_left_out_before_the_trial_row(monkeypatch):
    from python_scripts.plotting import plot_shap_summary_graphic as shap_plot

    X = np.random.default_rng(0).normal(size=(150, 10))
    names = [f"c{i}" for i in range(10)]
    # 2 ms for each row: the 102,200 rows of the trial take 204.4 seconds.
    slow = _Slow(0.002, _simulated_clock(monkeypatch))
    assert shap_plot._seconds_of_the_trial_row(slow, X, 100, 10) == pytest.approx(204.4)
    monkeypatch.setenv("DIGITERRA_SHAP_MAX_SECONDS", "5")

    def no_trial(explainer, rows):
        raise AssertionError("the trial row was run")

    monkeypatch.setattr(shap_plot, "_estimated_seconds", no_trial)
    slow.rows_asked.clear()
    assert shap_plot.plot_shap_summary(slow, X, names, "Slow", None, file_suffix="_slow_model") == (None, None)
    note = shap_plot.VIS_DIR / "shap_summary_slow_model.png"
    assert note.is_file()
    note.unlink()
    # The explainer reads the background rows once, and the estimate asks for 16 and 64 rows twice.
    assert max(slow.rows_asked) <= 100


def test_the_estimate_of_a_fast_model_is_below_the_limit_and_the_trial_decides(monkeypatch):
    from python_scripts.plotting import plot_shap_summary_graphic as shap_plot

    X = np.random.default_rng(0).normal(size=(150, 10))
    clock = _simulated_clock(monkeypatch)
    # 10 microseconds for each row: 1.022 seconds for the rows of the trial.
    assert shap_plot._seconds_of_the_trial_row(_Slow(0.00001, clock), X, 100, 10) == pytest.approx(1.022)
    assert shap_plot._seconds_of_the_trial_row(_Slow(0.0, clock), X, 100, 10) == 0.0
    assert shap_plot._seconds_of_the_trial_row(_Slow(0.0, clock), X[:1], 100, 10) == 0.0

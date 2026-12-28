"""The optional neural network models (requirements-nn.txt).

The first tests run on every installation and state what holds without PyTorch: the
registry has its 69 models and no module imports torch. The other tests need PyTorch
and are skipped without it.
"""

import io
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from python_scripts.nn import INSTALL_COMMAND, torch_installed
from python_scripts.nn.trainers import NN_MODEL_INFO, SMALL_TABLE_ROWS, registry_entries, small_table_message

ROOT = Path(__file__).resolve().parents[2]
needs_torch = pytest.mark.skipif(not torch_installed(), reason="PyTorch is not installed (requirements-nn.txt)")

# A child process in which `import torch` fails, as on an installation without the add-on.
_NO_TORCH = textwrap.dedent(
    """
    import importlib.abc, json, sys

    class NoTorch(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "torch" or name.startswith("torch."):
                raise ModuleNotFoundError("No module named 'torch'", name="torch")
            return None

    sys.meta_path.insert(0, NoTorch())
    from app import app
    from python_scripts.model_registry import ADDON_MODELS_INSTALLED, MODEL_REGISTRY, NN_MODELS
    client = app.test_client()
    listed = client.get("/nn-models").get_json()
    print(json.dumps({
        # The models of the boosting add-on are counted apart (requirements-boost.txt).
        "models": len(MODEL_REGISTRY) - len(ADDON_MODELS_INSTALLED),
        "networks": sorted(NN_MODELS),
        "listed": listed,
        "torch_loaded": "torch" in sys.modules,
    }))
    """
)


def test_without_pytorch_the_registry_has_the_69_models_and_nothing_imports_torch():
    out = subprocess.run(
        [sys.executable, "-c", _NO_TORCH], cwd=ROOT, capture_output=True, text=True, timeout=300, check=False
    )
    assert out.returncode == 0, out.stderr[-2000:]
    import json

    state = json.loads(out.stdout.strip().splitlines()[-1])
    assert state["models"] == 69
    assert state["networks"] == []
    assert state["torch_loaded"] is False
    assert state["listed"]["installed"] is False
    assert state["listed"]["models"] == []
    assert state["listed"]["install_command"] == INSTALL_COMMAND


def test_starting_the_application_does_not_import_torch():
    """PyTorch is imported when a network is fitted or opened, and not when DiGiTerra starts."""
    code = "import sys; from app import app; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == "False"


def test_registry_entries_are_empty_without_pytorch(monkeypatch):
    monkeypatch.setattr("python_scripts.nn.trainers.torch_installed", lambda: False)
    assert registry_entries() == {}


def test_the_small_table_message_is_for_networks_below_the_row_limit():
    assert small_table_message("RF", 50) is None
    assert small_table_message("TorchMLP", SMALL_TABLE_ROWS) is None
    assert small_table_message("TorchMLP", None) is None
    text = small_table_message("TorchResNet_classifier", 96)
    assert "96 training rows" in text and "Random Forest" in text


def test_the_model_file_allows_the_four_network_types_the_two_tabicl_types_and_no_torch_type():
    from python_scripts.reporting import artifact

    assert len(artifact.NN_TRUSTED_TYPES) == 6
    assert {t.rsplit(".", 1)[1] for t in artifact.NN_TRUSTED_TYPES} == {info[1] for info in NN_MODEL_INFO.values()}
    assert set(artifact.NN_TRUSTED_TYPES) <= artifact.TRUSTED_TYPES
    assert not [t for t in artifact.TRUSTED_TYPES if t.startswith("torch")]


# --- with PyTorch ---------------------------------------------------------------


def _frame(rows=160, seed=3):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(rows, 3)), columns=list("abc"))
    frame["y"] = frame.a * 2 + np.sin(frame.b) + rng.normal(scale=0.1, size=rows)
    return frame


def _estimators():
    from python_scripts.nn import estimators

    return estimators


@needs_torch
@pytest.mark.parametrize("name", ["TorchMLPRegressor", "TorchResNetRegressor"])
def test_the_same_seed_gives_the_same_regression_network(name):
    frame = _frame()
    X, y = frame[list("abc")].to_numpy(), frame["y"].to_numpy()
    cls = getattr(_estimators(), name)
    first = cls(random_state=7, max_epochs=40).fit(X, y)
    second = cls(random_state=7, max_epochs=40).fit(X, y)
    other = cls(random_state=8, max_epochs=40).fit(X, y)
    assert np.array_equal(first.predict(X), second.predict(X))
    assert not np.array_equal(first.predict(X), other.predict(X))
    assert first.score(X, y) > 0.8
    assert first.validation_rows_ == 24 and first.best_epoch_ <= first.n_epochs_ <= 40


@needs_torch
@pytest.mark.parametrize("name", ["TorchMLPClassifier", "TorchResNetClassifier"])
def test_the_classifier_returns_the_labels_and_probabilities_that_sum_to_one(name):
    frame = _frame()
    X = frame[list("abc")].to_numpy()
    y = np.where(frame["y"] > 0.5, "high", np.where(frame["y"] < -0.5, "low", "mid"))
    model = getattr(_estimators(), name)(random_state=1, max_epochs=60).fit(X, y)
    assert list(model.classes_) == ["high", "low", "mid"]
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 3) and np.allclose(proba.sum(axis=1), 1.0)
    assert set(model.predict(X)) <= {"high", "low", "mid"}
    assert model.score(X, y) > 0.7


@needs_torch
def test_a_regression_network_takes_two_targets_and_a_small_table():
    frame = _frame(rows=12)
    X = frame[list("abc")].to_numpy()
    y = np.column_stack([frame["y"], -frame["y"]])
    model = _estimators().TorchMLPRegressor(random_state=0, max_epochs=5).fit(X, y)
    assert model.predict(X).shape == (12, 2)
    # Below 20 rows there are no validation rows, and the fit runs for max_epochs.
    assert model.validation_rows_ == 0 and model.n_epochs_ == 5


@needs_torch
@pytest.mark.parametrize(
    "setting, value",
    [("n_layers", 0), ("dropout", 1.0), ("learning_rate", 0), ("batch_size", "large"), ("validation_fraction", 0)],
)
def test_a_setting_outside_its_range_stops_the_fit_with_its_name(setting, value):
    frame = _frame(rows=40)
    with pytest.raises(ValueError, match=setting):
        _estimators().TorchMLPRegressor(**{setting: value}).fit(frame[list("abc")].to_numpy(), frame["y"].to_numpy())


@needs_torch
def test_the_model_file_of_a_network_names_one_type_and_reads_back_to_the_same_predictions():
    import skops.io as sio

    from python_scripts.reporting import artifact

    frame = _frame()
    X, y = frame[list("abc")].to_numpy(), frame["y"].to_numpy()
    model = _estimators().TorchResNetRegressor(random_state=2, max_epochs=20).fit(X, y)
    model.predict(X)  # builds the network that is kept off the file
    data = artifact.dumps({"model": model})
    assert sio.get_untrusted_types(data=data) == ["python_scripts.nn.estimators.TorchResNetRegressor"]
    assert artifact.untrusted_types(data) == []
    loaded = artifact.loads(data)["model"]
    assert np.array_equal(loaded.predict(X), model.predict(X))


@needs_torch
@pytest.mark.parametrize("damage", ["shape", "missing", "not finite", "scale"])
def test_a_model_file_with_arrays_that_do_not_fit_the_settings_is_refused(damage):
    from python_scripts.reporting import artifact

    frame = _frame(rows=60)
    X, y = frame[list("abc")].to_numpy(), frame["y"].to_numpy()
    model = _estimators().TorchMLPRegressor(random_state=2, max_epochs=5).fit(X, y)
    first = next(iter(model.weights_))
    if damage == "shape":
        model.weights_[first] = np.zeros((2, 2), dtype=np.float32)
    elif damage == "missing":
        del model.weights_[first]
    elif damage == "not finite":
        model.weights_[first] = np.full_like(model.weights_[first], np.nan)
    else:
        model.x_scale_ = np.ones(7, dtype=np.float32)
    with pytest.raises(artifact.ArtifactError, match="network"):
        artifact.loads(artifact.dumps({"model": model}))


@needs_torch
def test_a_network_file_opened_without_pytorch_names_the_install_command(monkeypatch):
    from python_scripts.reporting import artifact

    frame = _frame(rows=60)
    model = _estimators().TorchMLPRegressor(random_state=2, max_epochs=5)
    model.fit(frame[list("abc")].to_numpy(), frame["y"].to_numpy())
    data = artifact.dumps({"model": model})

    def missing():
        raise RuntimeError(f"needs PyTorch. Run `{INSTALL_COMMAND}`")

    monkeypatch.setattr("python_scripts.nn.estimators.require_torch", missing)
    with pytest.raises(artifact.ArtifactError, match="requirements-nn.txt"):
        artifact.loads(data)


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


@needs_torch
def test_the_registry_and_the_routes_list_the_networks_for_the_advanced_form_only(client):
    from python_scripts.model_registry import ADDON_MODELS_INSTALLED, MODEL_REGISTRY, NN_MODELS
    from python_scripts.nn.tabicl_models import tabicl_installed
    from python_scripts.nn.trainers import TABICL_MODELS

    # The two TabICL models are listed when the tabicl package is installed too.
    offered = set(NN_MODEL_INFO) if tabicl_installed() else set(NN_MODEL_INFO) - TABICL_MODELS
    assert set(NN_MODELS) == offered
    assert len(MODEL_REGISTRY) - len(ADDON_MODELS_INSTALLED) == 69 + len(offered)
    listed = client.get("/nn-models").get_json()
    assert listed["installed"] is True
    assert {m["name"] for m in listed["models"]} == offered
    guided = client.get("/models").get_json()
    assert not {m["name"] for task in guided.values() for m in task} & set(NN_MODEL_INFO)
    defaults = client.get("/model-defaults/TorchMLP").get_json()
    assert defaults["editable"] and defaults["library"] == "DiGiTerra"
    by_name = {p["name"]: p for p in defaults["params"]}
    assert by_name["random_state"]["default"] == "run seed"
    assert by_name["layer_width"]["default"] == 128 and "help" in by_name["dropout"]


@needs_torch
def test_a_network_run_has_the_records_of_a_run_the_warning_and_a_bundle_that_predicts_the_same(client, monkeypatch):
    from app import app
    from tests.unit.test_features_2026_12_19 import _run

    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    frame = _frame()
    result = _run(
        client,
        frame,
        [0, 1, 2],
        [3],
        "TorchMLP",
        modelingMode="advanced",
        estimatorParams={"max_epochs": 60, "layer_width": 32},
    )
    assert float(result["valscore"]) > 0.7
    codes = {w["code"]: w["message"] for w in result["data_checks"]["warnings"]}
    assert "128 training rows" in codes["network_small_table"]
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


@needs_torch
def test_two_runs_of_a_network_with_one_seed_give_the_same_test_score(client):
    from tests.unit.test_features_2026_12_19 import _run

    frame = _frame()
    kw = dict(modelingMode="advanced", estimatorParams={"max_epochs": 30})
    first = _run(client, frame, [0, 1, 2], [3], "TorchResNet", **kw)
    second = _run(client, frame, [0, 1, 2], [3], "TorchResNet", **kw)
    assert first["valscore"] == second["valscore"]


@needs_torch
def test_a_setting_that_the_network_does_not_have_stops_the_run_with_its_name(client):
    from tests.unit.test_features_2026_12_19 import _run

    result = _run(
        client, _frame(), [0, 1, 2], [3], "TorchMLP", expect_error=True, estimatorParams={"hidden_layer_sizes": "(5,)"}
    )
    assert "hidden_layer_sizes" in str(result.get("error", result))

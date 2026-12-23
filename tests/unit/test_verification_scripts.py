"""The two scripts that the paper cites train the same models with the same settings.

scripts/check_artifact_roundtrip.py sent one dictionary of values to every model. After
typed settings began to reach the estimators, seven models refused a value of another
model, and the script counted 62 of 69 at version 0.3.0 while its exit code was 0
(found 2026-12-23). scripts/train_every_model.py fills only the keys of each model.
"""

import importlib
import os

import pytest

from python_scripts.model_registry import MODEL_REGISTRY

# The seven models that the script did not train at version 0.3.0.
REFUSED_AT_0_3_0 = ["Ridge", "Quantile", "MLP", "MLP_classifier", "SGD", "Logistic_classifier", "gradient_boosting"]


@pytest.fixture(scope="module")
def scripts():
    # Each script sets environment defaults and the working directory for a run from the
    # command line. The import puts both back, so later tests see no change.
    environment, folder = dict(os.environ), os.getcwd()
    try:
        return (
            importlib.import_module("scripts.train_every_model"),
            importlib.import_module("scripts.check_artifact_roundtrip"),
        )
    finally:
        os.chdir(folder)
        for key in set(os.environ) - set(environment):
            del os.environ[key]


def test_the_round_trip_script_takes_its_settings_from_the_every_model_script(scripts):
    sweep, round_trip = scripts
    assert round_trip.hyperparameters_for is sweep.hyperparameters_for
    assert not hasattr(round_trip, "FILLS")


def test_the_filled_settings_of_a_model_are_keys_of_that_model(scripts):
    sweep, _ = scripts
    from python_scripts.model_registry import _model_kwargs

    for name in MODEL_REGISTRY:
        filled, names = sweep.hyperparameters_for(name)
        assert set(filled) <= set(_model_kwargs(name, {}, False, 42)), name
        assert names == sorted(filled)


@pytest.mark.parametrize("name", REFUSED_AT_0_3_0)
def test_the_round_trip_script_trains_and_reloads_a_model_that_it_refused(scripts, name):
    _, round_trip = scripts
    row = round_trip.check(name, MODEL_REGISTRY[name][1])
    assert row["status"] == "ok", row


def test_a_model_that_does_not_train_fails_the_round_trip_script(scripts, monkeypatch, capsys):
    _, round_trip = scripts
    monkeypatch.setattr(
        round_trip, "check", lambda name, task: {"model": name, "task": task, "status": "train_failed", "detail": "x"}
    )
    monkeypatch.setattr("sys.argv", ["check_artifact_roundtrip.py", "--only", "Linear"])
    assert round_trip.main() == 1
    assert "not trained" in capsys.readouterr().out

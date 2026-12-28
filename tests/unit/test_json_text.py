"""The page can read every answer: JSON has no infinite and no missing number (2026-12-28)."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from app import app
from core.json_text import dumps, readable
from routes.main import _progress_events
from tests.unit.test_cleaning_agrees import _run


def _strict(text):
    """json.loads as a browser reads it."""

    def refuse(name):
        raise AssertionError(f"{name} is not JSON")

    return json.loads(text, parse_constant=refuse)


VALUE = {"a": math.inf, "b": [-math.inf, math.nan, 1.5], "c": np.float64("inf"), "d": {"e": (1, math.nan)}, "f": "x"}
READ = {"a": "inf", "b": ["-inf", None, 1.5], "c": "inf", "d": {"e": [1, None]}, "f": "x"}


def test_an_infinite_number_is_text_and_a_missing_number_is_null():
    assert readable(VALUE) == READ
    assert _strict(dumps(VALUE)) == READ
    with app.app_context():
        assert _strict(app.json.dumps(VALUE)) == READ


def test_the_progress_stream_has_no_infinite_number(monkeypatch):
    class Tracker:
        def get_progress(self):
            return {"overall_progress": 100, "eta": math.inf}

    monkeypatch.setattr("routes.main.get_result", lambda _s: {"model_params": {"max_eps": math.inf, "x": math.nan}})
    monkeypatch.setattr("routes.main.remove_tracker_later", lambda _s: None)
    import time

    events = [_strict(e.removeprefix("data: ")) for e in _progress_events(Tracker(), "s", time.time())]
    assert events[-1]["data"] == {"model_params": {"max_eps": "inf", "x": None}}


@pytest.mark.parametrize("model, name", [("RANSAC", "max_skips"), ("optics", "max_eps")])
def test_a_run_with_an_infinite_setting_has_a_readable_result(model, name):
    rng = np.random.default_rng(2)
    frame = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    frame["y"] = 2 * frame["a"] - frame["b"] + rng.normal(scale=0.1, size=80)
    cluster = model == "optics"
    _, store, result, _ = _run(frame, ["a", "b", "c"], [] if cluster else ["y"], model)
    assert _strict(json.dumps(result))["model_params"][name] == "inf"
    # The fitted model keeps the number itself.
    fitted = store["model"]
    fitted = fitted.estimator if name not in fitted.get_params(deep=False) else fitted
    assert fitted.get_params(deep=False)[name] == math.inf

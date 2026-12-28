"""Notes on what a run did with a doubtful date and with a search setting that has no score."""

import uuid

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from core.flask_app import app
from python_scripts.preprocessing.dates import read_dates
from tests.unit.test_features_2026_12_19 import _run, _upload

DAYS = pd.date_range("2024-01-01", periods=120)
DAY_FIRST = list(DAYS.strftime("%d/%m/%Y"))
MONTH_FIRST = list(DAYS.strftime("%m/%d/%Y"))
# 5 March, written 03/05/2024 in a column with the day first.
ONE_EXCHANGED = DAY_FIRST[:64] + [MONTH_FIRST[64]] + DAY_FIRST[65:]
# From 1 to 12 April the dates have the month first, and no cell shows the change.
ORDER_CHANGES = DAY_FIRST[:91] + MONTH_FIRST[91:103]


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _note(cells):
    return read_dates(pd.Series(cells), "date")[1]


@pytest.mark.parametrize(
    ("cells", "sample", "order"),
    [
        (ONE_EXCHANGED, "03/05/2024", "month"),
        (ONE_EXCHANGED[::-1], "03/05/2024", "month"),
        ([f"{cell} 14:00" for cell in ONE_EXCHANGED], "03/05/2024 14:00", "month"),
        (MONTH_FIRST[:64] + [DAY_FIRST[64]] + MONTH_FIRST[65:], "05/03/2024", "day"),
        (ORDER_CHANGES, "04/01/2024", "month"),
        (ONE_EXCHANGED[:10] + [None] + ONE_EXCHANGED[11:], "03/05/2024", "month"),
    ],
    ids=["one", "newest first", "with a time", "month first", "order changes", "blank"],
)
def test_a_date_that_fits_the_rows_only_in_the_other_order_has_a_note(cells, sample, order):
    note = _note(cells)
    assert f"such as '{sample}', have the {order} first, unlike the other dates." in note
    assert note.count(".") == 1


def test_the_dates_are_read_as_before():
    read, _, used = read_dates(pd.Series(ONE_EXCHANGED), "date")
    assert used == "day_first" and read.iloc[64] == pd.Timestamp("2024-05-03", tz="UTC")


@pytest.mark.parametrize(
    "cells",
    [
        DAY_FIRST,
        MONTH_FIRST,
        DAY_FIRST + DAY_FIRST,
        list(np.random.default_rng(0).permutation(DAY_FIRST)),
        DAY_FIRST[:20] + [DAY_FIRST[80]] + DAY_FIRST[20:80] + DAY_FIRST[81:],
        list(DAYS.strftime("%Y-%m-%d")),
    ],
    ids=["sorted", "month first", "two sites", "unsorted", "one row moved", "year first"],
)
def test_other_tables_have_no_note(cells):
    assert _note(cells) == ""


def _table(cells):
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({"date": cells, "x": rng.normal(size=len(cells))})
    frame["y"] = np.cumsum(rng.normal(size=len(cells)))
    return frame


def test_the_time_split_and_the_past_values_state_the_note(client):
    result = _run(client, _table(ONE_EXCHANGED), [1], [2], "Linear", splitMethod="time", splitColumn=0)
    assert "'03/05/2024', have the month first" in result["split_note"]
    answer = client.post("/past-values", json={"timeColumn": "date", "columns": ["y"], "stepsBack": "1"})
    assert answer.status_code == 200
    assert "'03/05/2024', have the month first" in answer.get_json()["past_values_note"]


def test_the_refusal_of_shared_times_names_the_likely_cause(client):
    assert _upload(client, _table(ORDER_CHANGES)).status_code == 200
    answer = client.post("/past-values", json={"timeColumn": "date", "columns": ["y"], "stepsBack": "1"})
    assert answer.status_code == 400
    assert "rows share a time" in answer.get_json()["error"]
    assert "'04/01/2024', have the month first" in answer.get_json()["error"]


def test_a_search_setting_without_a_score_is_in_the_result_and_in_the_record(client, monkeypatch):
    monkeypatch.setattr("python_scripts.preprocessing.hyperparameter_search.job_n_jobs", lambda *a, **k: 1)
    fit = Ridge.fit
    refused = []

    def fit_or_fail(self, X, y, sample_weight=None):
        if not refused:
            refused.append(self.alpha)
            raise RuntimeError("the worker ended")
        return fit(self, X, y, sample_weight)

    monkeypatch.setattr(Ridge, "fit", fit_or_fail)
    frame = _table(DAY_FIRST).drop(columns="date")
    frame["w"] = np.random.default_rng(1).normal(size=len(frame))
    settings = {"modelingMode": "advanced", "hyperparameterSearch": "grid", "searchCVFolds": 3}
    result = _run(client, frame, [0, 2], [1], "Ridge", **settings)
    stated = [f["message"] for f in result["data_checks"]["warnings"] if f["code"] == "search_settings_left_out"]
    assert len(stated) == 1 and stated[0].startswith("The hyperparameter search left out 1 of ")
    record = client.get("/download/manifest.json")
    assert record.status_code == 200 and stated[0] in record.get_data(as_text=True)

    # The next run has no such search, so it has no such sentence.
    again = _run(client, frame, [0, 2], [1], "Ridge", **settings)
    assert "search_settings_left_out" not in [f["code"] for f in again["data_checks"]["warnings"]]

"""Data Exploration: the action for blanks reaches the statistics, the correlation, and the pairplot."""

import io
import uuid

import numpy as np
import pandas as pd
import pytest

from app import app
from tests.unit.test_features_2026_12_19 import _upload


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


FRAME = pd.DataFrame({"a": [1.0, 2, 3, np.nan, 5, 6], "b": [2.0, 1, 4, 3, 6, 5]})


def _stats(client, **kw):
    r = client.post("/correlationMatrices", json={"colsIgnore": "all", **kw})
    assert r.status_code == 200, r.get_json()
    return {row["column"]: row for row in r.get_json()["descriptive_stats"]}


@pytest.mark.parametrize(
    "strategy, value",
    [("mean", 3.4), ("median", 3.0), ("0", 0.0), ("0.01", 0.01)],
)
@pytest.mark.parametrize("scope", ["all", "indicator"])
def test_fill_for_blanks_reaches_the_statistics(client, strategy, value, scope):
    assert _upload(client, FRAME).status_code == 200
    stats = _stats(client, dropMissing=scope, imputeStrategy=strategy)
    expected = FRAME.a.fillna(value)
    assert stats["a"]["n"] == 6
    assert stats["a"]["mean"] == pytest.approx(expected.mean(), abs=1e-6)
    assert stats["a"]["min"] == pytest.approx(expected.min(), abs=1e-6)
    workbook = pd.read_excel(io.BytesIO(client.get("/download/correlation_matrices.xlsx").data), sheet_name=None)
    pearson = workbook["Pearson Correlation"].set_index("Unnamed: 0")
    assert pearson.loc["a", "b"] == pytest.approx(expected.corr(FRAME.b), abs=1e-9)


def test_no_action_and_row_removal_are_unchanged(client):
    assert _upload(client, FRAME).status_code == 200
    stats = _stats(client)
    assert stats["a"]["n"] == 5 and stats["b"]["n"] == 6
    stats = _stats(client, dropMissing="all", imputeStrategy="none")
    assert stats["a"]["n"] == 5 and stats["b"]["n"] == 5


def test_pairplot_takes_the_fill(client):
    assert _upload(client, FRAME).status_code == 200
    r = client.post(
        "/pairplot",
        json={"colsIgnore": "all", "x": "a", "y": "b", "dropMissing": "all", "imputeStrategy": "mean"},
    )
    assert r.status_code == 200, r.get_json()

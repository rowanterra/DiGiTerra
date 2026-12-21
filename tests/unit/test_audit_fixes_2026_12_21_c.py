"""Session record on disk compared with memory, and numeric column headers (audit of 2026-12-21, third round)."""

import io
import logging
import time
import uuid

import numpy as np
import pandas as pd
import pytest

from app import app
from core import session_store
from tests.unit.test_features_2026_12_19 import _request, get_result


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _year_headers(n=200):
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=[2019, 2020, 2021])
    df["y"] = 2 * df[2019] - df[2020] + rng.normal(scale=0.2, size=n)
    df.loc[::7, 2020] = np.nan
    return df


def _xlsx(frame):
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False)
    buffer.seek(0)
    return buffer


def _predict_with(client, tmp_path, monkeypatch, kind):
    monkeypatch.setenv("DIGITERRA_SESSION_BACKEND", kind)
    session_store.reset_backend()
    if kind == "disk":
        monkeypatch.setattr(session_store, "_backend", session_store.DiskBackend(tmp_path))
        monkeypatch.setattr(session_store, "_backend_kind", "disk")
    r = client.post("/upload", data={"file": (_xlsx(_year_headers()), "x.xlsx")}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    body = {"indicators": [0, 1, 2], "predictors": [3], "stratify": 0, "outputType": "Regressor"}
    assert client.post("/preprocess", json=body).status_code == 200
    request = _request([0, 1, 2], [3], "Linear", imputeStrategy="mean", dropMissing="indicator", filename="x.xlsx")
    r = client.post("/process", json=request)
    assert r.status_code in (200, 202), r.get_json()
    sid = r.get_json()["session_id"]
    for _ in range(480):
        result = get_result(sid)
        if result is not None:
            break
        time.sleep(0.25)
    assert result is not None and "error" not in result, result
    new = pd.DataFrame({2019: [0.1, 0.2], 2020: [np.nan, 0.5], 2021: [0.3, 0.1]})
    r = client.post("/predict", data={"predictFile": (_xlsx(new), "new.xlsx")}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    session_store.reset_backend()
    return r.get_json()["predictions_preview"]["Predicted_y"]


def test_number_headers_train_and_predict_the_same_on_disk_and_in_memory(client, tmp_path, monkeypatch):
    in_memory = _predict_with(client, tmp_path, monkeypatch, "memory")
    client.set_cookie("digiterra_session", "b" * 32)
    on_disk = _predict_with(client, tmp_path, monkeypatch, "disk")
    assert len(in_memory) == 2
    np.testing.assert_allclose(on_disk, in_memory, rtol=1e-12)


def test_disk_record_keeps_the_row_labels_of_the_frame(tmp_path):
    backend = session_store.DiskBackend(tmp_path)
    frame = pd.DataFrame({"a": [10, 20]}, index=[7, 9])
    backend.save("abc", {"data": frame})
    pd.testing.assert_frame_equal(backend.load("abc")["data"], frame)
    plain = pd.DataFrame({"a": [1.5, 2.5, 3.5]})
    backend.save("abd", {"data": plain})
    pd.testing.assert_frame_equal(backend.load("abd")["data"], plain)


def test_disk_record_logs_a_value_it_does_not_keep(tmp_path, caplog):
    backend = session_store.DiskBackend(tmp_path)
    with caplog.at_level(logging.WARNING, logger=session_store.logger.name):
        backend.save("abc", {"kept": {"a": 1}, "selected": {1, 2}})
    assert backend.load("abc") == {"kept": {"a": 1}}
    assert "selected" in caplog.text and "not kept" in caplog.text

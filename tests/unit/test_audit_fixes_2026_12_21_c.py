"""Session record on disk compared with memory, and numeric column headers (audit of 2026-12-21, third round)."""

import io
import logging
import os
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
    for _ in range(2400):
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


# --- one save is one generation --------------------------------------------------


def test_a_reader_during_a_save_gets_the_old_save_whole_and_then_the_new_one(tmp_path):
    backend = session_store.DiskBackend(tmp_path)
    backend.save("abc", {"version": "old", "data": pd.DataFrame({"a": [1]})})
    seen = []
    write = backend._write_atomic

    def watched(path, writer):
        if path.name == session_store.META_NAME:
            # The new frame is on disk and the new record is not. A reader gets the old save.
            seen.append(backend.load("abc"))
        write(path, writer)

    backend._write_atomic = watched
    backend.save("abc", {"version": "new", "data": pd.DataFrame({"a": [1, 2]})})
    assert seen[0]["version"] == "old" and seen[0]["data"]["a"].tolist() == [1]
    after = backend.load("abc")
    assert after["version"] == "new" and after["data"]["a"].tolist() == [1, 2]
    names = sorted(p.name for p in (tmp_path / "abc").iterdir())
    assert len([n for n in names if n.startswith("data.")]) == 1, names


def test_a_failed_write_leaves_the_file_of_the_last_save(tmp_path):
    backend = session_store.DiskBackend(tmp_path)
    target = tmp_path / "record.json"
    target.write_text("complete", encoding="utf-8")

    def half_then_fail(path):
        path.write_text("ha", encoding="utf-8")
        raise OSError("disk full")

    with pytest.raises(OSError):
        backend._write_atomic(target, half_then_fail)
    assert target.read_text(encoding="utf-8") == "complete"
    assert [p.name for p in tmp_path.iterdir() if ".tmp" in p.name] == []


def test_a_record_written_before_generations_is_still_read(tmp_path):
    folder = tmp_path / "abc"
    folder.mkdir()
    (folder / session_store.META_NAME).write_text('{"marker": "kept"}', encoding="utf-8")
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(folder / session_store.FRAME_NAME, index=False)
    loaded = session_store.DiskBackend(tmp_path).load("abc")
    assert loaded["marker"] == "kept" and loaded["data"]["a"].tolist() == [1, 2, 3]


# --- upload limits and exports ----------------------------------------------------


def test_an_excel_column_with_an_empty_header_counts_toward_the_cell_limit(tmp_path):
    import openpyxl

    from core.helpers import FrameTooLarge, read_table_bounded

    book = openpyxl.Workbook()
    sheet = book.active
    for row in (["a", None, "c"], [1, 2, 3], [4, 5, 6]):
        sheet.append(row)
    path = tmp_path / "x.xlsx"
    book.save(path)
    with pytest.raises(FrameTooLarge):
        read_table_bounded(path, max_cells=4, max_frame_mb=1)
    assert read_table_bounded(path, max_cells=6, max_frame_mb=1).shape == (2, 3)


def test_a_nul_byte_after_the_first_sample_is_refused(tmp_path):
    from core.helpers import read_table_bounded

    path = tmp_path / "n.csv"
    path.write_bytes(b"a\n" + b"x" * 65536 + b"\nabc\x00def\n")
    with pytest.raises(ValueError, match="binary data"):
        read_table_bounded(path)


def test_exploration_workbook_writes_a_formula_like_column_name_as_text(tmp_path):
    import openpyxl

    from core.helpers import with_prefix
    from python_scripts.app_exploration import handle_corr

    store = {"data": pd.DataFrame({"=1+1": [1, 2, 3, 4], "b": [2, 4, 3, 5]})}
    body, status = handle_corr(store, {"colsIgnore": "all"}, tmp_path, with_prefix)
    assert status == 200, body
    book = openpyxl.load_workbook(tmp_path / "correlation_matrices.xlsx")
    cells = [c for sheet in book for row in sheet.iter_rows() for c in row]
    assert not [c.coordinate for c in cells if c.data_type == "f"]
    assert [c.value for c in cells if isinstance(c.value, str) and "1+1" in c.value]


# --- help text ---------------------------------------------------------------------


def test_every_help_entry_of_the_main_page_names_a_control():
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    source = (root / "static/js/app.js").read_text(encoding="utf-8")
    start = source.index("const HELP = {")
    keys = re.findall(r"^\s+([A-Za-z_]\w*):\s*'", source[start : source.index("};", start)], re.M)
    pages = "".join(
        (root / name).read_text(encoding="utf-8")
        for name in ("templates/index.html", "static/js/preprocess.js", "static/js/modeling.js")
    )
    assert len(keys) > 10
    assert [k for k in keys if f'id="{k}"' not in pages and f"'{k}'" not in pages] == []


# --- one session cannot read another session ---------------------------------------


def _second_client():
    other = app.test_client()
    other.set_cookie("digiterra_session", uuid.uuid4().hex)
    return other


def test_a_second_session_cannot_download_or_read_the_files_of_the_first(client):
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [2.0, 4.0, 3.0, 5.0]})
    data = {"file": (io.BytesIO(frame.to_csv(index=False).encode()), "x.csv")}
    assert client.post("/upload", data=data, content_type="multipart/form-data").status_code == 200
    r = client.post("/correlationMatrices", json={"colsIgnore": "all"})
    assert r.status_code == 200, r.get_json()
    assert client.get("/download/correlation_matrices.xlsx").status_code == 200
    first = client.get_cookie("digiterra_session").value
    other = _second_client()
    assert other.get("/download/correlation_matrices.xlsx").status_code == 404
    for path in (
        f"/download/../{first}/correlation_matrices.xlsx",
        f"/download/%2e%2e/{first}/correlation_matrices.xlsx",
        f"/user-visualizations/../{first}/correlation_matrices.xlsx",
        f"/download/{first}/correlation_matrices.xlsx",
    ):
        assert other.get(path).status_code in (400, 404), path
    # The second session has no data, so its own requests find none of the first session's rows.
    assert other.post("/correlationMatrices", json={"colsIgnore": "all"}).status_code == 400
    assert other.post("/preprocess", json={"indicators": [0], "predictors": [1]}).status_code == 400


def test_a_run_answers_only_the_session_that_started_it(client):
    frame = _year_headers()
    assert (
        client.post("/upload", data={"file": (_xlsx(frame), "x.xlsx")}, content_type="multipart/form-data").status_code
        == 200
    )
    body = {"indicators": [0, 1, 2], "predictors": [3], "stratify": 0, "outputType": "Regressor"}
    assert client.post("/preprocess", json=body).status_code == 200
    request = _request([0, 1, 2], [3], "Linear", imputeStrategy="mean", dropMissing="indicator", filename="x.xlsx")
    run = client.post("/process", json=request).get_json()["session_id"]
    assert _second_client().get(f"/progress/{run}").status_code == 404
    for _ in range(2400):
        if get_result(run) is not None:
            break
        time.sleep(0.25)


def test_desktop_save_reads_the_folder_of_its_own_session_only(tmp_path):
    from core.desktop import resolve_download_source

    for name in ("mine", "theirs"):
        (tmp_path / name).mkdir()
    (tmp_path / "theirs" / "predictions.csv").write_text("other", encoding="utf-8")
    assert resolve_download_source(tmp_path, "predictions.csv", session="mine") is None
    (tmp_path / "mine" / "predictions.csv").write_text("own", encoding="utf-8")
    newer = time.time() + 600
    os.utime(tmp_path / "theirs" / "predictions.csv", (newer, newer))
    found = resolve_download_source(tmp_path, "predictions.csv", session="mine")
    assert found is not None and found.read_text(encoding="utf-8") == "own"


# --- second report: limits and exports -------------------------------------------


def test_a_file_of_new_rows_is_checked_against_the_total_memory_limit(client, monkeypatch):
    from core import state

    frame = pd.DataFrame({"a": np.arange(40000.0), "b": np.arange(40000.0)})
    monkeypatch.setattr(state, "MAX_TOTAL_FRAME_MB", 0.0001)
    data = {"predictFile": (io.BytesIO(frame.to_csv(index=False).encode()), "new.csv")}
    r = client.post("/predict", data=data, content_type="multipart/form-data")
    assert r.status_code == 429, r.get_json()


def test_additional_information_workbook_keeps_text_as_text_and_numbers_as_written(client):
    import openpyxl

    rows = [["tab", "\t=1+1"], ["minus", "-5"], ["formula", "=2+2"]]
    r = client.post("/downloadAdditionalInfo", json={"table_data": rows})
    assert r.status_code == 200, r.get_json()
    got = client.get("/download/" + r.get_json()["filename"])
    book = openpyxl.load_workbook(io.BytesIO(got.data))
    values = {row[0].value: row[1] for row in book.active.iter_rows(min_row=2)}
    assert values["tab"].value.startswith("'") and values["formula"].value.startswith("'")
    assert values["minus"].value == "-5"
    assert not [c for c in values.values() if c.data_type == "f"]


def test_performance_workbook_options_write_text_as_text():
    from python_scripts.helpers import _WORKBOOK_OPTIONS

    assert _WORKBOOK_OPTIONS["strings_to_formulas"] is False

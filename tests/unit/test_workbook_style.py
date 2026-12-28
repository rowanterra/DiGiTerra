"""The look and the labels of the Excel files that DiGiTerra writes."""

import io
import uuid

import numpy as np
import openpyxl
import pandas as pd
import pytest

from app import app
from python_scripts import config
from python_scripts.helpers import (
    _class_score_name,
    _fold_table,
    _score_name,
    write_cross_validation_results,
    write_to_excelClassifier,
)
from python_scripts.reporting.workbook_style import FONT_NAME, FONT_SIZE, SETTINGS_SHEETS, style_workbook


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _assert_look(book, settings_sheets=()):
    for sheet in book.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                assert (cell.font.name, cell.font.sz) == (FONT_NAME, FONT_SIZE), (sheet.title, cell.coordinate)
        named = sheet["A1"] if sheet["A1"].value is not None else sheet["B1"]
        assert named.font.b and named.fill.fgColor.rgb == "FFEDEDED", sheet.title
        if sheet.title in settings_sheets:
            assert sheet.freeze_panes == "B1"
        else:
            assert sheet.freeze_panes == ("A2" if sheet["A1"].value is not None else "B2"), sheet.title


def _saved(book):
    buffer = io.BytesIO()
    book.save(buffer)
    return openpyxl.load_workbook(io.BytesIO(buffer.getvalue()))


def _values(book):
    return {s.title: [[(c.value, type(c.value), c.number_format) for c in r] for r in s.iter_rows()] for s in book}


def test_the_look_changes_no_value_and_no_number_format():
    frame = pd.DataFrame(
        {
            "name": ["a", None, "word " * 40],
            "x": [1.23456789012345e-18, -2.5, 1e300],
            "n": [1, 2, 3],
            "ok": [True, False, True],
            "day": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"]),
        }
    )
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="Table", index=False)
        frame[["x", "n"]].corr().to_excel(writer, sheet_name="Matrix")
        pd.DataFrame().to_excel(writer, sheet_name="Empty", index=False)
    before = openpyxl.load_workbook(io.BytesIO(buffer.getvalue()))
    book = openpyxl.load_workbook(io.BytesIO(buffer.getvalue()))
    style_workbook(book)
    once = _saved(book)
    assert _values(once) == _values(before)
    del once["Empty"]
    _assert_look(once)
    assert once["Table"]["A4"].alignment.wrap_text and once["Table"]["B4"].alignment.vertical == "top"
    # An empty cell and a new cell have the font of the file too.
    assert once["Table"]["A3"].font.name == FONT_NAME and once["Table"]["Z99"].font.name == FONT_NAME
    # The workbook of a run gets the look twice, before and after its last sheets are added.
    style_workbook(once)
    twice = _saved(once)
    _assert_look(twice)
    assert [d.width for d in twice["Table"].column_dimensions.values()] == [
        d.width for d in once["Table"].column_dimensions.values()
    ]


def test_score_names_keep_the_class_as_written():
    assert _score_name("roc_auc_macro") == "ROC AUC (macro)" and _score_name("r2") == "R²"
    assert _score_name("some other text") == "some other text"
    assert _class_score_name("roc_auc_class_wet-2a") == "ROC AUC, wet-2a"
    assert _class_score_name("ap_class_low_pH_class_1") == "Average precision, low_pH_class_1"


def test_fold_scores_keep_their_values_under_plain_names():
    folds = pd.DataFrame({"fit_time": [0.1], "test_r2": [0.5], "test_rmse": [2.0], "test_f1_weighted": [0.9]})
    named = _fold_table(folds)
    assert list(named.columns) == ["Fit time (s)", "R²", "RMSE", "F1 (weighted)"]
    assert named.to_numpy().tolist() == folds.to_numpy().tolist()


@pytest.fixture
def folder():
    token = config.set_session_scope(uuid.uuid4().hex)
    try:
        path = config.VIS_DIR.current()
        path.mkdir(parents=True, exist_ok=True)
        yield path
    finally:
        config.reset_session_scope(token)


def test_the_cross_validation_workbook_has_the_look(folder):
    summary = pd.DataFrame({"Metric": ["r2"], "Mean": [0.123456789], "Std": [0.01]})
    path = write_cross_validation_results(summary, pd.DataFrame({"test_r2": [0.1, 0.2]}), "KFold", 2)
    book = openpyxl.load_workbook(path)
    _assert_look(book)
    assert [c.value for c in book["Summary"][2]] == ["R²", 0.123456789, 0.01]
    assert summary["Metric"].tolist() == ["r2"]  # The page reads this table.


def test_the_results_workbook_of_a_classification_run(folder):
    from python_scripts.helpers import fit_xlsx_column_widths

    scores = {"precision": 1.0, "recall": 0.5, "f1-score": 0.75, "support": 2}
    report = {"wet-2a": scores, "DRY_1": scores, "accuracy": 0.5, "macro avg": scores}
    extra = {
        "precision_macro": 1.0,
        "roc_auc_weighted": 0.5,
        "per_class": {"f1_class_wet-2a": 0.75},
        "per_class_roc_auc": {"roc_auc_class_DRY_1": 0.5},
        "per_class_ap": {"ap_class_DRY_1": 0.5},
    }
    write_to_excelClassifier(
        {"filename": "t.csv"}, ["a"], ["kind"], None, "none", 1, "M", {"k": 1}, "", report, np.eye(2, dtype=int), extra
    )
    path = folder / "model_performance.xlsx"
    fit_xlsx_column_widths(path)
    book = openpyxl.load_workbook(path)
    _assert_look(book, SETTINGS_SHEETS)
    labels = [r[0] for r in book["Classification Report"].iter_rows(min_row=2, values_only=True)]
    assert labels[0] == "Precision, wet-2a" and "F1, DRY_1" in labels and "Recall, macro average" in labels
    assert book["Per-Class ROC AUC"]["A2"].value == "ROC AUC, DRY_1"
    assert book["Per-Class Average Precision"]["A2"].value == "Average precision, DRY_1"
    header = next(r for r in book["Overall Performance"].iter_rows() if str(r[0].value).startswith("Confusion matrix"))
    assert [c.value for c in header[2:4]] == ["wet-2a", "DRY_1"] and header[2].font.b
    assert book["Model Selection"]["B3"].value == "Parameter" and book["Model Selection"]["B3"].font.b


def test_the_exploration_and_predictions_workbooks_have_the_look(client):
    frame = pd.DataFrame({"a": [1.5, 2.0, 3.0, 5.0], "b": [2, 1, 4, 3]})
    r = client.post(
        "/upload",
        data={"file": (io.BytesIO(frame.to_csv(index=False).encode()), "t.csv")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, r.get_json()
    assert client.post("/correlationMatrices", json={"colsIgnore": "all"}).status_code == 200
    book = openpyxl.load_workbook(io.BytesIO(client.get("/download/correlation_matrices.xlsx").data))
    _assert_look(book)
    assert book["Pearson Correlation"]["C2"].value == pytest.approx(frame.a.corr(frame.b), abs=1e-15)

    token = config.set_session_scope(client.get_cookie("digiterra_session").value)
    try:
        frame.to_csv(config.VIS_DIR.current() / "predictions.csv", index=False)
    finally:
        config.reset_session_scope(token)
    book = openpyxl.load_workbook(io.BytesIO(client.get("/download/predictions.xlsx").data))
    _assert_look(book)
    assert [[c.value for c in row] for row in book["Predictions"].iter_rows(min_row=2)] == frame.to_numpy().tolist()

    r = client.post("/downloadAdditionalInfo", json={"table_data": [["Method", "IQR"]], "sheet_name": "Outliers"})
    _assert_look(openpyxl.load_workbook(io.BytesIO(client.get("/download/" + r.get_json()["filename"]).data)))

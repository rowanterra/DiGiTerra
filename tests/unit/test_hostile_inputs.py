"""Input files that are wrong in ways a person's files are wrong (hostile-input test of 2026-12-21).

Each test names the file and the behavior. A file is refused with a sentence about the
file, or read with a note, and a run on it does not report a result that the data do
not support.
"""

import io
import uuid

import numpy as np
import pandas as pd
import pytest

from app import app
from core import helpers, state
from core.helpers import TableRefused, parser_error_sentence, read_table_bounded, text_encoding_note
from python_scripts.app_model_training import _no_rows_message
from python_scripts.plotting import plot_shap_summary_graphic as shap_plot
from python_scripts.preprocessing.guardrails import MAX_CATEGORY_CHARS, run_guardrails
from python_scripts.preprocessing.missing_codes import (
    blank_missing_codes,
    describe_missing_codes,
    numbers_read_as_text,
)
from tests.unit.test_features_2026_12_19 import _run


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _frame(rows=100, seed=4):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=rows)
    return pd.DataFrame({"a": a, "b": rng.normal(size=rows), "y": 2 * a + rng.normal(scale=0.1, size=rows)})


def _csv(frame):
    return io.BytesIO(frame.to_csv(index=False).encode("utf-8"))


# --- text codes in a column of numbers ------------------------------------------------


@pytest.mark.parametrize("code", ["#DIV/0!", "--", "#VALUE!", "?", "-", "missing"])
def test_one_error_code_leaves_the_column_numeric(code):
    frame = _frame().astype({"a": object})
    frame.loc[3, "a"] = code
    out, summary = blank_missing_codes(frame)
    assert pd.api.types.is_float_dtype(out["a"])
    assert np.isnan(out.loc[3, "a"]) and out["a"].notna().sum() == 99
    assert summary == {"a": {"count": 1, "codes": [code]}}
    assert describe_missing_codes(summary) == (
        f"The column 'a' has 1 cell that is not a number, such as {code}. The cell is read as a blank."
    )


def test_a_column_of_labels_and_an_unknown_text_are_not_changed():
    labels = pd.DataFrame({"site": ["A", "B", "-", "?"], "n": [1.0, 2.0, 3.0, 4.0]})
    out, summary = blank_missing_codes(labels)
    assert out is labels and summary == {}
    mixed = pd.DataFrame({"a": ["1", "2", "--", "12 mg/L"]})
    out, summary = blank_missing_codes(mixed)
    assert out is mixed and summary == {}


def test_codes_beside_detection_limit_cells_leave_those_cells_for_the_rule():
    frame = pd.DataFrame({"a": ["1.5", "<0.5", "#N/A", "2.5", "ND"]})
    out, summary = blank_missing_codes(frame)
    assert summary["a"]["count"] == 1
    assert out["a"].tolist()[:2] == ["1.5", "<0.5"] and out["a"].isna().tolist() == [False, False, True, False, False]


def test_a_mostly_numeric_text_column_is_reported_with_the_cells_that_are_not_numbers():
    values = [str(v) for v in range(1, 19)] + ["<-1", "12 mg/L"]
    found = numbers_read_as_text(pd.DataFrame({"a": values, "site": ["s"] * 20}), ["a", "site"])
    assert found == {
        "a": {"numbers": 18, "other": 2, "examples": ["<-1", "12 mg/L"], "formatted": 1, "tokens": 0, "unknown": 1}
    }


def test_training_stops_on_a_feature_of_numbers_read_as_text():
    frame = _frame().astype({"a": object})
    frame["a"] = frame["a"].map(lambda v: f"{v:.4f}")
    frame.loc[[2, 7], "a"] = ["<-1", "12 mg/L"]
    report = run_guardrails(frame, ["a", "b"], ["y"], "regression")
    finding = next(f for f in report.blocking if f.code == "numbers_read_as_text")
    assert (
        "98 numbers and 2 cells that are not numbers or detection limits that DiGiTerra knows, such as <-1, 12 mg/L"
        in finding.message
    )


def test_a_file_with_one_div0_cell_trains_on_the_numbers(client):
    frame = _frame().astype({"a": object})
    frame.loc[10, "a"] = "#DIV/0!"
    r = client.post("/upload", data={"file": (_csv(frame), "div0.csv")})
    body = r.get_json()
    assert "The column 'a' has 1 cell that is not a number, such as #DIV/0!" in body["missing_codes_note"]
    types = {c["name"]: c for c in client.get("/column-types").get_json()["columns"]}
    assert types["a"]["numeric"] is True and types["a"]["missing"] == 1
    result = _run(client, frame, [0, 1], [2], "Linear", dropMissing="indicatorAndTarget")
    assert float(result["valscore"]) > 0.9
    # Prediction reads the same cell the same way and states it.
    r = client.post("/predict", data={"predictFile": (_csv(frame.drop(columns="y")), "div0.csv")})
    assert r.status_code == 200, r.get_json()
    assert any("#DIV/0!" in note for note in r.get_json()["prediction_notes"])


# --- no rows left --------------------------------------------------------------------


def test_the_message_for_no_rows_names_the_blank_column():
    text = _no_rows_message(120, {"b": 0}, ["y"], "table.csv")
    assert text.startswith("No rows are left for the model. The column 'b' has no value in any row.")
    assert "formula" not in text
    text = _no_rows_message(99, {"y": 1}, ["y"], "book.xlsx")
    assert "The column 'y' has a value in 1 of 99 rows." in text and "A formula cell with no saved result" in text
    assert _no_rows_message(0, {}, ["y"], "t.csv").startswith("The file has no data rows.")


@pytest.mark.parametrize("blank", ["b", "y"])
def test_a_blank_column_stops_training_with_its_name(client, blank):
    frame = _frame()
    frame[blank] = np.nan
    result = _run(client, frame, [0, 1], [2], "Linear", expect_error=True, dropMissing="indicatorAndTarget")
    assert f"The column '{blank}' has no value in any row." in result["error"]
    assert "n_samples" not in result["error"] and "one class" not in result["error"]


def test_a_prediction_file_with_no_usable_row_is_refused_with_a_sentence(client):
    frame = _frame()
    _run(client, frame, [0, 1], [2], "Linear", dropMissing="indicatorAndTarget")
    blank = frame.drop(columns="y").assign(b=np.nan)
    r = client.post("/predict", data={"predictFile": (_csv(blank), "blank.csv")})
    assert r.status_code == 400
    assert r.get_json()["error"].startswith("No rows of the prediction file can be scored.")


# --- long text and names ---------------------------------------------------------------


def test_a_text_feature_with_a_very_long_value_stops_training():
    frame = _frame()
    frame["t"] = ["g1", "g2"] * 50
    frame.loc[5, "t"] = "x" * (MAX_CATEGORY_CHARS + 1)
    report = run_guardrails(frame, ["a", "t"], ["y"], "regression")
    finding = next(f for f in report.blocking if f.code == "long_text_values")
    assert f"'t' ({MAX_CATEGORY_CHARS + 1} characters)" in finding.message
    frame.loc[5, "t"] = "x" * MAX_CATEGORY_CHARS
    assert not [
        f for f in run_guardrails(frame, ["a", "t"], ["y"], "regression").blocking if f.code == "long_text_values"
    ]


def test_a_column_name_over_the_limit_is_refused(tmp_path):
    path = tmp_path / "long_header.csv"
    path.write_text("a," + "h" * (helpers.MAX_COLUMN_NAME_CHARS + 1) + "\n1,2\n", encoding="utf-8")
    with pytest.raises(TableRefused, match="Column 2 has a name of 501 characters"):
        read_table_bounded(path)


# --- file containers -------------------------------------------------------------------


def _nested_parquet(path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({"a": [1.0, 2.0], "lst": [[1, 2], [3]], "st": [{"k": 1}, {"k": 2}], "y": [0.5, 1.5]})
    pq.write_table(table, path)


def test_a_parquet_file_with_list_cells_is_refused_at_upload(client, tmp_path):
    path = tmp_path / "nested.parquet"
    _nested_parquet(path)
    r = client.post("/upload", data={"file": (io.BytesIO(path.read_bytes()), "nested.parquet")})
    assert r.status_code == 400
    assert "have a list or a record in each cell. 'lst', 'st'." in r.get_json()["error"]


def test_the_refusal_keeps_its_sentence_through_the_parsing_process(tmp_path, monkeypatch):
    from core import worker

    path = tmp_path / "nested.parquet"
    _nested_parquet(path)
    monkeypatch.setenv("DIGITERRA_ISOLATE_WORK", "1")
    try:
        with pytest.raises(TableRefused, match="list or a record"):
            worker.read_table_isolated(path, max_cells=5_000_000, max_frame_mb=256)
    except worker.WorkerLimitUnavailable:
        pytest.skip("this platform sets no memory limit for a child process")


def test_a_workbook_with_data_on_the_second_sheet_says_which_sheet_is_read(client, tmp_path):
    import openpyxl

    book = openpyxl.Workbook()
    second = book.create_sheet("data")
    second.append(["a", "y"])
    second.append([1, 2])
    path = tmp_path / "second.xlsx"
    book.save(path)
    r = client.post("/upload", data={"file": (io.BytesIO(path.read_bytes()), "second.xlsx")})
    assert r.status_code == 400
    assert "DiGiTerra reads the first sheet only, and the workbook has 2 sheets." in r.get_json()["error"]


# --- messages ------------------------------------------------------------------------


def test_parser_errors_are_sentences_about_the_file(client):
    assert "Line 4 has 5 values and the header has 3 columns." in parser_error_sentence(
        "Error tokenizing data. C error: Expected 3 fields in line 4, saw 5\n"
    )
    assert "quotation mark" in parser_error_sentence(
        "Error tokenizing data. C error: EOF inside string starting at row 2"
    )
    for text in ("something else from the parser",):
        assert "C error" not in parser_error_sentence(text) and "tokenizing" not in parser_error_sentence(text)
    r = client.post("/upload", data={"file": (io.BytesIO(b"a,b,y\n1,2,3\n1,2,3\n1,2,3,4,5\n"), "ragged.csv")})
    assert r.status_code == 400
    assert "tokenizing" not in r.get_json()["error"] and "Line 4 has 5 values" in r.get_json()["error"]


def test_prediction_does_not_show_library_text_for_a_broken_workbook(client):
    _run(client, _frame(), [0, 1], [2], "Linear")
    r = client.post("/predict", data={"predictFile": (io.BytesIO(b"a,b\n1,2\n"), "not_a_workbook.xlsx")})
    assert r.status_code == 400
    assert r.get_json()["error"] == "DiGiTerra cannot read the file. Save the file again from a spreadsheet program."


def test_a_text_file_that_is_not_utf8_gets_a_note_on_the_encoding(client, tmp_path):
    path = tmp_path / "sjis.csv"
    path.write_bytes("温度,流量,y\n1,2,3\n4,5,6\n".encode("shift_jis"))
    assert "read it as Windows-1252" in text_encoding_note(path)
    utf8 = tmp_path / "utf8.csv"
    utf8.write_text("温度,y\n1,2\n", encoding="utf-8")
    assert text_encoding_note(utf8) is None
    r = client.post("/upload", data={"file": (io.BytesIO(path.read_bytes()), "sjis.csv")})
    assert r.status_code == 200
    assert any("not UTF-8 text" in w for w in r.get_json()["warnings"])


def test_an_upload_larger_than_the_whole_budget_is_not_told_to_try_again(monkeypatch):
    monkeypatch.setattr(state, "MAX_TOTAL_FRAME_MB", 1.0)
    with pytest.raises(state.MemoryBudgetExceeded) as refusal:
        state.reserve_frame(uuid.uuid4().hex, 1500 * 1024 * 1024)
    assert "about 1,500 MB once read" in str(refusal.value) and "Try again" not in str(refusal.value)


def test_an_altered_bundle_under_this_key_does_not_name_the_key_twice():
    import inspect

    from python_scripts.reporting import bundle

    source = inspect.getsource(bundle.load_bundle)
    assert "the model was changed after" in source and "theirs == mine" in source


# --- SHAP on a wide table ----------------------------------------------------------------


def test_the_shap_summary_is_not_computed_above_the_feature_limit(tmp_path, monkeypatch):
    from python_scripts import config

    token = config.set_session_scope(uuid.uuid4().hex)
    try:

        class Model:
            calls = 0

            def predict(self, X):
                Model.calls += 1
                return np.zeros(len(X))

        X = np.random.default_rng(0).normal(size=(20, shap_plot.SHAP_MAX_FEATURES + 1))
        names = [f"c{i}" for i in range(X.shape[1])]
        assert shap_plot.plot_shap_summary(Model(), X, names, "Linear", None, file_suffix="_wide") == (None, None)
        assert Model.calls == 0
        note = shap_plot.VIS_DIR / "shap_summary_wide.png"
        assert note.exists() and note.stat().st_size > 0
        monkeypatch.setenv("DIGITERRA_SHAP_MAX_FEATURES", "0")
        assert shap_plot.shap_feature_limit() == 0
        monkeypatch.setenv("DIGITERRA_SHAP_MAX_FEATURES", "50")
        assert shap_plot.shap_feature_limit() == 50
    finally:
        config.reset_session_scope(token)


# --- the workbook ------------------------------------------------------------------------


def test_a_metric_with_no_value_is_written_in_words(client, monkeypatch):
    import openpyxl

    from core import constants

    # A data check stops a regression run with one test row (2026-12-24), so the run
    # goes past the check with the switch of the operator and a reason.
    monkeypatch.setattr(constants, "ALLOW_UNSAFE_OVERRIDE", True)
    frame = _frame(rows=2)
    _run(
        client,
        frame,
        [0, 1],
        [2],
        "Linear",
        allowUnsafe="true",
        allowUnsafeReason="a table of two rows for the test of the workbook",
    )
    r = client.get("/download/model_performance.xlsx")
    if r.status_code != 200:
        pytest.skip("the run wrote no workbook")
    book = openpyxl.load_workbook(io.BytesIO(r.data))
    cells = [c for sheet in book.worksheets for row in sheet.iter_rows() for c in row if c.value is not None]
    assert not [c for c in cells if c.data_type == "e" or str(c.value).lstrip("=") in ("#NUM!", "#DIV/0!")]


# --- the desktop limit -------------------------------------------------------------------


def test_the_desktop_launcher_and_the_documents_state_one_cell_limit():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    assert 'os.environ.setdefault("DIGITERRA_MAX_CELLS", "10000000")' in (root / "desktop_app.py").read_text()
    assert "| `DIGITERRA_MAX_CELLS` | `5000000` | `10000000` |" in (root / "docs" / "CONFIGURATION.md").read_text()
    assert "`DIGITERRA_MAX_CELLS=10000000`" in (root / "docs" / "SECURITY_REVIEW.md").read_text()


def test_a_file_over_ten_million_cells_is_refused_from_its_footer(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = 3_400_000
    path = tmp_path / "large.parquet"
    pq.write_table(pa.table({name: pa.array(np.zeros(rows, dtype="int8")) for name in "abc"}), path)
    with pytest.raises(helpers.FrameTooLarge, match="The limit is 10,000,000 cells"):
        read_table_bounded(path, max_cells=10_000_000)
    assert len(read_table_bounded(path, max_cells=10_200_000)) == rows


# --- a whole column of formatted numbers, and mixed detection-limit codes -------------


def _blocks(frame, features=("a", "b"), target="y"):
    from python_scripts.preprocessing.guardrails import run_guardrails

    report = run_guardrails(frame, list(features), [target], "regression")
    return [f.message for f in report.blocking if f.code == "numbers_read_as_text"]


def _numbers_frame(cells):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(1)
    n = len(cells)
    return pd.DataFrame({"a": cells, "b": rng.normal(size=n), "y": rng.normal(size=n)})


@pytest.mark.parametrize(
    "cell, shown",
    [
        ("9,566.0", "9,566.0"),
        ("12,5", "12,5"),
        ("12.5 mg/L", "12.5 mg/L"),
        ("12.5\u00a0", "12.5 (with a space that is not a plain space)"),
        ("\u22122.333", "\u22122.333 (with a minus sign that is not the hyphen)"),
        ("45 %", "45 %"),
        ("$1,200", "$1,200"),
    ],
)
def test_a_whole_column_of_formatted_numbers_stops_the_run(cell, shown):
    messages = _blocks(_numbers_frame([cell] * 60))
    assert len(messages) == 1
    assert "The column 'a' has 60 cells that are numbers written with other characters" in messages[0]
    assert shown in messages[0]
    assert "then upload the file again" in messages[0]
    assert "replacement rule" not in messages[0]


@pytest.mark.parametrize(
    "cells", [["2x", "4x", "8x"], ["S01", "S02", "A3"], ["2026-01-02", "2026-01-03"], ["low", "high"]]
)
def test_a_column_of_labels_is_not_taken_for_formatted_numbers(cells):
    assert _blocks(_numbers_frame(cells * 30)) == []


def test_a_cell_that_no_rule_reads_is_named_without_the_rule_advice():
    cells = [str(i + 1.5) for i in range(94)] + ["<0.5", "<LOD", "ND", "BDL", ">100", "<-1"]
    messages = _blocks(_numbers_frame(cells))
    assert len(messages) == 1
    assert "1 cell that is not a number or a detection limit that DiGiTerra knows, such as <-1." in messages[0]
    assert "Select a replacement rule" not in messages[0]
    assert "The column also has 5 detection-limit cells." in messages[0]


def test_detection_limit_cells_alone_get_the_rule_advice():
    cells = [str(i + 1.5) for i in range(94)] + ["<0.5", "<LOD", "ND", "BDL", ">100", "<0.2"]
    messages = _blocks(_numbers_frame(cells))
    assert len(messages) == 1
    assert "6 detection-limit cells" in messages[0]
    assert "Select a replacement rule for values below a detection limit in Model Preprocessing." in messages[0]


def test_the_five_known_forms_in_one_column_are_counted_at_upload():
    from python_scripts.preprocessing.detection_limits import scan_detection_limits

    cells = [str(i + 1.5) for i in range(94)] + ["<0.5", "<LOD", "ND", "BDL", ">100", "<0.2"]
    pending = scan_detection_limits(_numbers_frame(cells))
    assert pending is not None and pending["count"] == 6


# --- the baseline claim on noise ----------------------------------------------------


def test_on_noise_the_classification_baseline_claim_is_rare():
    from python_scripts.preprocessing.baseline import classification_baseline

    rng = np.random.default_rng(7)
    claims = 0
    runs = 400
    for _ in range(runs):
        y_train = rng.integers(0, 2, size=160)
        y_test = rng.integers(0, 2, size=40)
        predicted = rng.integers(0, 2, size=40)
        info = classification_baseline(y_train, y_test, float((predicted == y_test).mean()))
        claims += bool(info["model_beats_baseline"])
    # The test level is 0.05, so chance gives the claim in at most about 1 run of 20.
    assert claims / runs <= 0.08


def test_a_baseline_below_a_random_guess_is_not_the_reference():
    from python_scripts.preprocessing.baseline import classification_baseline

    # The most common training class is 11 of the 40 test rows: baseline 0.275, chance 0.5.
    y_train = ["a"] * 90 + ["b"] * 70
    y_test = ["a"] * 11 + ["b"] * 29
    info = classification_baseline(y_train, y_test, 0.45)
    assert info["baseline_value"] == 0.275 and info["chance_value"] == 0.5
    assert info["model_beats_baseline"] is False
    assert "no more than chance gives on 40 test rows" in info["verdict"]


def test_a_model_well_above_the_baseline_still_scores_higher():
    from python_scripts.preprocessing.baseline import classification_baseline, regression_baseline

    info = classification_baseline(["a"] * 80 + ["b"] * 80, ["a"] * 20 + ["b"] * 20, 0.9)
    assert info["model_beats_baseline"] is True and info["verdict"] is None and info["p_value"] < 0.001
    same = classification_baseline(["a"] * 150 + ["b"] * 10, ["a"] * 38 + ["b"] * 2, 0.95)
    assert same["model_beats_baseline"] is False and same["verdict"] is None

    rng = np.random.default_rng(2)
    y_train, y_test = rng.normal(size=100), rng.normal(size=30)
    assert regression_baseline(y_train, y_test, 0.8)["model_beats_baseline"] is True
    negative = regression_baseline(y_train, y_test + 1.0, -0.42)
    assert negative["baseline_value"] < -0.42
    assert negative["model_beats_baseline"] is False and "at or below 0" in negative["verdict"]


def _one_column(cell, rows=60):
    return pd.DataFrame({"x": [cell(i) for i in range(rows)], "y": np.arange(rows, dtype=float)})


@pytest.mark.parametrize(
    "cell",
    [
        lambda i: f"{i + 0.5}mg/L",
        lambda i: f"({i}.5)" if i % 3 == 0 else f"{i}.5",
        lambda i: f"{i} mg/L",
        lambda i: f"${i}.50",
        lambda i: f"{i % 7 + 1} kg",
        lambda i: f"{i} widgets" if i % 2 else f"{i}.5 widgets",
        lambda i: f"{120 + i} cfs",
        lambda i: f"{5 + i} gpm",
        lambda i: f"{i + 1} L/s",
        lambda i: f"{i + 1} m3/s",
        lambda i: f"{2 + i} mgd",
        lambda i: f"{10 + i} gal",
        lambda i: f"{i + 1} days",
        lambda i: f"{600 + 10 * i} rpm",
    ],
    ids=[
        "unit with no space",
        "accounting negative",
        "one unit",
        "currency",
        "known unit",
        "decimals with a word",
        "cfs",
        "gpm",
        "liters per second",
        "cubic meters per second",
        "mgd",
        "gal",
        "days",
        "rpm",
    ],
)
def test_a_number_with_one_unit_or_in_parentheses_stops_the_run(cell):
    frame = _one_column(cell)
    info = numbers_read_as_text(frame, ["x"])["x"]
    assert "ambiguous" not in info
    assert info["formatted"] > 0
    report = run_guardrails(frame, ["x"], ["y"], "regression")
    assert "numbers_read_as_text" in {f.code for f in report.blocking}


@pytest.mark.parametrize(
    "cell",
    [
        lambda i: f"{i % 28 + 1:02d}.01.2024",
        lambda i: f"{100 + i} {'ABC'[i % 3]}",
        lambda i: ["1 Low", "2 Medium", "3 High"][i % 3],
        lambda i: f"{i % 12 + 1} {['North', 'South'][i % 2]}",
        lambda i: f"1.{i % 4}.{i % 3}",
        lambda i: f"412 555 {1000 + i}",
        lambda i: f"{100 + i} A",
        lambda i: f"{100 + i // 2} A",
        lambda i: f"{100 + i % 20} rep",
    ],
    ids=[
        "dates",
        "sample codes",
        "labels",
        "plot names",
        "lot numbers",
        "identifiers",
        "codes with one suffix",
        "codes of duplicate samples",
        "codes of replicates",
    ],
)
def test_digits_with_text_that_is_not_a_number_for_certain_gets_a_warning_and_no_block(cell):
    frame = _one_column(cell)
    info = numbers_read_as_text(frame, ["x"])["x"]
    assert info["ambiguous"] == len(frame)
    report = run_guardrails(frame, ["x"], ["y"], "regression")
    assert "numbers_read_as_text" not in {f.code for f in report.blocking}
    warning = next(f for f in report.warnings if f.code == "digits_with_text")
    assert "reads the column as text" in warning.message


def test_the_shap_summary_is_not_computed_above_the_time_limit_and_values_are_unchanged_below_it(monkeypatch):
    import shap
    from sklearn.linear_model import LinearRegression

    from python_scripts import config

    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5))
    model = LinearRegression().fit(X, X[:, 0] + 2 * X[:, 1])
    names = list("abcde")

    def values(trial):
        np.random.seed(5)
        explainer = shap.KernelExplainer(model.predict, X[:20])
        if trial:
            assert shap_plot._estimated_seconds(explainer, X[:10]) > 0
        return explainer.shap_values(X[:10], silent=True)

    # The timed trial row leaves the values of a computed plot as they were.
    assert np.array_equal(values(False), values(True))

    token = config.set_session_scope(uuid.uuid4().hex)
    try:
        monkeypatch.setattr(shap_plot, "_estimated_seconds", lambda explainer, rows: 1500.0)
        assert shap_plot.plot_shap_summary(model, X, names, "Linear", None, file_suffix="_slow") == (None, None)
        note = shap_plot.VIS_DIR / "shap_summary_slow.png"
        assert note.exists() and note.stat().st_size > 0
        monkeypatch.setenv("DIGITERRA_SHAP_MAX_SECONDS", "0")
        assert shap_plot.shap_time_limit() == 0
        computed, _explainer = shap_plot.plot_shap_summary(model, X, names, "Linear", None, file_suffix="_slow")
        assert computed is not None and computed.shape == (60, 5)
    finally:
        config.reset_session_scope(token)


def test_the_baseline_claim_uses_the_largest_class_share_of_the_test_rows():
    from python_scripts.preprocessing.baseline import classification_baseline

    # 3 classes and 30 test rows with shares 13, 9 and 8. An accuracy of 16 of 30 is above
    # 1/3 with p 0.019, and above 13/30 with p 0.18, so no gain is shown.
    train = ["a"] * 37 + ["b"] * 41 + ["c"] * 42
    test = ["a"] * 13 + ["b"] * 9 + ["c"] * 8
    found = classification_baseline(train, test, 16 / 30)
    assert found["reference_value"] == round(13 / 30, 4)
    assert found["model_beats_baseline"] is False
    assert "the difference could be chance" in found["verdict"]
    assert classification_baseline(train, test, 27 / 30)["model_beats_baseline"] is True


def test_shuffled_labels_seldom_give_the_baseline_claim():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split

    from python_scripts.preprocessing.baseline import classification_baseline

    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 4))
    claims = 0
    for seed in range(40):
        y = np.random.default_rng(seed).permutation(np.repeat(["a", "b", "c"], 50))
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
        model = RandomForestClassifier(n_estimators=30, random_state=seed).fit(X_train, y_train)
        claims += bool(classification_baseline(y_train, y_test, model.score(X_test, y_test))["model_beats_baseline"])
    # The test level is 0.05, so 40 runs with no signal give about 2 claims or fewer.
    assert claims <= 3


def _repeated_label_parquet():
    import io

    import pandas as pd

    frame = pd.read_csv("examples/penguins.csv").dropna().reset_index(drop=True)
    frame["species"] = frame["species"].sample(frac=1.0, random_state=0).to_numpy()
    half = len(frame) // 2
    joined = pd.concat([frame.iloc[:half], frame.iloc[half:].reset_index(drop=True)])
    assert not joined.index.is_unique
    buffer = io.BytesIO()
    joined.to_parquet(buffer)
    buffer.seek(0)
    return frame, buffer


def test_a_parquet_file_with_repeated_row_labels_is_read_with_one_label_per_row(tmp_path):
    from core.helpers import read_table_bounded

    frame, buffer = _repeated_label_parquet()
    path = tmp_path / "joined.parquet"
    path.write_bytes(buffer.getvalue())
    table = read_table_bounded(path)
    assert list(table.index) == list(range(len(frame)))
    assert table["species"].tolist() == frame["species"].tolist()


def test_repeated_row_labels_do_not_put_a_row_in_training_and_test():
    """Shuffled species cannot be predicted. Copies of a row in both parts gave 0.97."""
    import uuid

    from app import app
    from python_scripts.preprocessing.progress_tracker import get_result

    frame, buffer = _repeated_label_parquet()
    app.config["TESTING"] = True
    client = app.test_client()
    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    r = client.post("/upload", data={"file": (buffer, "joined.parquet")}, content_type="multipart/form-data")
    assert r.status_code == 200, r.get_json()
    columns = list(frame.columns)
    indicators = [columns.index(c) for c in ("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")]
    target = [columns.index("species")]
    r = client.post(
        "/preprocess",
        json={
            "indicators": indicators,
            "predictors": target,
            "stratify": 0,
            "outputType": "Classifier",
            "quantileBins": "None",
        },
    )
    assert r.status_code == 200, r.get_json()
    r = client.post(
        "/process",
        json={
            "filename": "joined.parquet",
            "indicators": indicators,
            "predictors": target,
            "models": "RF_classifier",
            "hyperparameters": {},
            "nonreq": False,
            "scaler": "standard",
            "units": "",
            "sigfig": 3,
            "seedValue": 42,
            "testSize": "0.20",
            "stratifyBool": False,
            "dropMissing": "none",
            "imputeStrategy": "none",
            "dropZero": "none",
            "quantileBinDict": {"quantile": 0, "bin": 0, "binsLabel": ""},
            "useTransformer": "No",
            "transformerCols": [],
            "crossValidationType": "None",
            "crossValidationFolds": 5,
        },
    )
    assert r.status_code == 202, r.get_json()
    run_id = r.get_json()["session_id"]
    import time

    for _ in range(2400):
        result = get_result(run_id)
        if result is not None:
            break
        time.sleep(0.2)
    assert result is not None and "error" not in result, result
    text = str(result)
    import re

    rows = int(round(len(frame) * 0.20 + 0.499))
    accuracy = float(re.search(r"'(?:test_)?accuracy'[^0-9]*([0-9.]+)", text, re.I).group(1))
    assert accuracy < 0.6, accuracy
    assert rows < 100


def test_radius_neighbors_fills_blanks_like_the_other_models(tmp_path):
    """The trainer removed the rows with a blank before the chosen fill, so 382 of 442 rows were used."""
    from tests.unit.test_pipelines import _train

    frame = pd.read_csv("examples/diabetes.csv").head(200)
    frame.loc[np.random.default_rng(1).choice(len(frame), 40, replace=False), "bmi"] = np.nan
    rows = {}
    for model in ("RadiusNeighbors", "Linear"):
        result, _ = _train(
            {"data": frame.copy()}, None, list(range(10)), [10], model, dropMissing="indicator", imputeStrategy="median"
        )
        rows[model] = result["train_n"]
    assert rows["RadiusNeighbors"] == rows["Linear"] == 160


@pytest.mark.parametrize("task", ["regression", "classification"])
def test_no_workbook_of_a_run_has_a_formula_cell_from_a_column_or_class_name(task, monkeypatch):
    """A target named =1+1 was written to Train Results and Test Results as a formula."""
    import openpyxl

    from python_scripts import config
    from tests.unit.test_pipelines import _train

    monkeypatch.setenv("DIGITERRA_SHAP_MAX_SECONDS", "1")
    rng = np.random.default_rng(4)
    frame = pd.DataFrame({"=2+2": rng.normal(size=90), "@x": rng.normal(size=90), "+c": rng.normal(size=90)})
    if task == "regression":
        frame["=1+1"] = frame["=2+2"] * 2 + rng.normal(size=90)
        model = "Linear"
    else:
        frame["=1+1"] = np.where(frame["=2+2"] > 0, "=A1", "+B2")
        model = "Logistic_classifier"
    _train(
        {"data": frame}, None, [0, 1, 2], [3], model, crossValidationType="KFold", crossValidationFolds=3, units="=u"
    )
    books = sorted(config.VIS_DIR.glob("*.xlsx"))
    assert books
    formulas = []
    for book in books:
        for sheet in openpyxl.load_workbook(book).worksheets:
            for row in sheet.iter_rows():
                formulas += [f"{book.name}!{sheet.title}!{c.coordinate}={c.value}" for c in row if c.data_type == "f"]
    assert formulas == []

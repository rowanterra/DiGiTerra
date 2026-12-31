"""The choices that DiGiTerra makes without a question, on tables that gave a misleading result."""

import io

import numpy as np
import openpyxl
import pandas as pd
import pytest

from core.flask_app import app
from python_scripts.models.regression_models.penalty import PENALTY_ALPHA
from python_scripts.preprocessing.guardrails import dated_rows_finding, repeated_samples_finding
from python_scripts.preprocessing.missing_codes import blank_number_codes, number_codes, text_in_first_row
from tests.unit.test_features_2026_12_19 import _run, _upload

SEED = 11


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    return app.test_client()


def _table(rows=60):
    rng = np.random.default_rng(SEED)
    x = rng.gamma(2, 3, (rows, 3)).round(3)
    y = (2 * x[:, 0] + x[:, 1] + rng.normal(size=rows)).round(3)
    return pd.DataFrame({"iron": x[:, 0], "sulfate": x[:, 1], "calcium": x[:, 2], "acidity": y})


def _codes_of(result):
    return {finding["code"] for finding in result["data_checks"]["warnings"]}


# --- a row of units under the header -------------------------------------------


def test_a_row_of_units_stops_the_run_when_its_target_cell_is_blank(client):
    units = pd.DataFrame([{"iron": "mg/L", "sulfate": "mg/L", "calcium": "ug/L", "acidity": None}])
    frame = pd.concat([units, _table().astype(object)], ignore_index=True)
    assert text_in_first_row(frame) == {"iron": "mg/L", "sulfate": "mg/L", "calcium": "ug/L"}
    note = _upload(client, frame).get_json()["first_row_note"]
    assert "'iron', 'sulfate', 'calcium'" in note and "mg/L, ug/L" in note
    result = _run(client, frame, [0, 1, 2], [3], "RF", expect_error=True)
    assert "delete it in the file" in result["error"]
    # One message covers the three columns.
    assert result["error"].count("The first row under the header") == 1


def test_a_first_row_of_text_in_a_category_column_is_no_row_of_units():
    frame = pd.DataFrame({"site": ["a", "b", "a", "c"], "depth": [1, 2, 3, 4], "note": ["x", None, None, None]})
    assert text_in_first_row(frame) == {}


# --- numbers such as -999 --------------------------------------------------------


def _with_codes():
    frame = _table()
    frame.loc[[3, 9, 20], "iron"] = -999
    frame.loc[[1, 50], "sulfate"] = -999
    return frame


def test_codes_are_named_and_the_numbers_stay(client):
    frame = _with_codes()
    answer = _upload(client, frame).get_json()
    assert set(answer["number_codes"]) == {"iron", "sulfate"}
    assert answer["number_codes"]["iron"]["codes"] == [-999.0]
    assert "-999 in 5 cells" in answer["number_codes_note"]
    result = _run(client, frame, [0, 1, 2], [3], "RF")
    assert "number_codes_read_as_numbers" in _codes_of(result)
    assert not result.get("number_codes_note")


def test_codes_read_as_blanks_give_the_result_of_a_file_with_blanks(client):
    frame = _with_codes()
    blanks = frame.replace(-999, np.nan)
    read = _run(client, frame, [0, 1, 2], [3], "RF", numberCodes="blank")
    typed = _run(client, blanks, [0, 1, 2], [3], "RF")
    assert read["valscore"] == typed["valscore"]
    assert "number_codes_read_as_numbers" not in _codes_of(read)
    assert "read these cells as blanks" in read["number_codes_note"]


def _predict(client, frame):
    form = {"predictFile": (io.BytesIO(frame.to_csv(index=False).encode()), "new.csv")}
    return client.post("/predict", data=form, content_type="multipart/form-data").get_json()


@pytest.mark.parametrize(("scope", "rows"), [("all", 57), ("indicatorAndTarget", 58)])
def test_a_code_in_a_column_that_the_model_does_not_read(client, scope, rows):
    """With rows left out for a blank in any column, the row with the code stayed in the run (2026-12-29)."""
    frame = _table()
    frame.loc[[1, 50], "sulfate"] = -999
    frame["depth"] = np.arange(60.0)
    frame.loc[7, "depth"] = -9999
    results = []
    for file, choice in ((frame, "blank"), (frame.replace([-999, -9999], np.nan), "number")):
        run = _run(client, file, [0, 1, 2], [3], "Ridge", numberCodes=choice, dropMissing=scope)
        assert run["train_n"] + run["test_n"] == rows
        scored = _predict(client, file.drop(columns="acidity"))
        assert not scored.get("error"), scored
        results.append((run["valscore"], run["trainscore"], scored["applicability_summary"]["rows"]))
        if choice == "blank":
            assert ("'depth' has -9999" in run["number_codes_note"]) == (scope == "all")
    assert results[0] == results[1] and results[0][2] == rows


@pytest.mark.parametrize("method", ["time", "group"])
def test_a_code_in_the_split_column_counts_as_an_empty_cell(client, method):
    """The run put the rows with -999 first in time, or into a group of their own (2026-12-29)."""
    frame = _table()
    frame["when"] = np.arange(60) // 5 + 1
    frame.loc[[4, 30], "when"] = -999
    split = dict(splitMethod=method, splitColumn=4, dropMissing="none")
    read = _run(client, frame, [0, 1, 2], [3], "Ridge", expect_error=True, numberCodes="blank", **split)
    empty = _run(client, frame.replace(-999, np.nan), [0, 1, 2], [3], "Ridge", expect_error=True, **split)
    assert "Split column 'when' has missing values in 2 rows." in empty["error"]
    assert "Split column 'when' has missing values in 2 rows." in read["error"]
    assert "'when' has -999 in 2 cells" in read["error"] and "-999" not in empty["error"]


@pytest.mark.parametrize("choice", [dict(stratifyBool=True, stratifyColumn=4), dict(scoreByColumn=4)])
def test_a_code_in_a_column_of_strata_or_scores_counts_as_an_empty_cell(client, choice):
    frame = _table()
    frame["class"] = np.arange(60) % 4 + 1
    frame.loc[range(0, 60, 7), "class"] = -999
    both = []
    for file, reading in ((frame, "blank"), (frame.replace(-999, np.nan), "number")):
        run = _run(client, file, [0, 1, 2], [3], "Ridge", numberCodes=reading, dropMissing="none", **choice)
        both.append((run["valscore"], run.get("scores_by_group")))
    assert both[0] == both[1]
    if "scoreByColumn" in choice:
        assert both[0][1]["rows_without_group"] > 0


def test_the_spread_of_a_score_without_a_limit_is_not_a_number_on_the_page():
    from python_scripts.app_model_training import _spread

    assert _spread([1.0, 3.0]) == 1.0
    assert _spread([1.0]) is None and _spread([1.0, np.inf]) is None and _spread([np.inf, np.inf]) is None
    # Each score is finite, and their spread is not.
    assert _spread([1.0, 1e200]) is None


def test_a_prediction_file_gets_the_reading_of_the_run(client):
    frame = _with_codes()
    _run(client, frame, [0, 1, 2], [3], "RF", numberCodes="blank", dropMissing="indicatorAndTarget")
    new = frame.head(12).drop(columns="acidity")
    answer = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(new.to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    ).get_json()
    assert not answer.get("error"), answer
    assert any("3 cells of this file got the same reading" in note for note in answer["prediction_notes"])
    # Rows 1, 3 and 9 have a code, and the run leaves out a row with a blank.
    assert answer["applicability_summary"]["rows"] == 9


def test_a_refused_prediction_names_the_codes(client):
    frame = _with_codes()
    _run(client, frame, [0, 1, 2], [3], "Ridge", numberCodes="blank", dropMissing="none")
    answer = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(frame.to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    assert answer.status_code == 400
    assert "5 cells have a number such as -999" in answer.get_json()["error"]


def test_a_value_near_the_others_and_a_single_code_far_away_are_told_apart():
    rng = np.random.default_rng(SEED)
    elevation = pd.DataFrame({"z": rng.uniform(-2000, 500, 80).round()})
    elevation.loc[[1, 5], "z"] = -999
    assert number_codes(elevation) == {}
    found = number_codes(_with_codes())
    blanked, cells = blank_number_codes(_with_codes(), {name: info["codes"] for name, info in found.items()})
    assert cells == 5 and int(blanked.isna().sum().sum()) == 5


def test_an_unknown_reading_of_the_codes_is_refused(client):
    result = _run(client, _with_codes(), [0, 1, 2], [3], "RF", expect_error=True, numberCodes="zero")
    assert "error" in result


# --- the penalty of the linear models ---------------------------------------------


@pytest.mark.parametrize("model", ["Lasso", "ElasticNet", "LassoLars", "Quantile"])
def test_the_default_penalty_leaves_coefficients(client, model):
    result = _run(client, _table(), [0, 1, 2], [3], model, scaler="standard")
    assert float(result["valscore"]) > 0.9
    assert "no_coefficients" not in _codes_of(result)
    assert PENALTY_ALPHA == 0.01


def test_a_penalty_that_removes_every_feature_is_named(client):
    result = _run(client, _table(), [0, 1, 2], [3], "Lasso", scaler="standard", hyperparameters={"alpha": 1})
    assert "no_coefficients" in _codes_of(result)


# --- rows with dates ----------------------------------------------------------------


def test_a_random_split_of_dated_rows_is_named(client):
    frame = _table()
    frame["day"] = pd.date_range("2020-01-01", periods=len(frame)).strftime("%Y-%m-%d")
    assert "dated_rows_random_split" in _codes_of(_run(client, frame, [0, 1, 2], [3], "RF"))
    by_time = _run(client, frame, [0, 1, 2], [3], "RF", splitMethod="time", splitColumn=4)
    assert "dated_rows_random_split" not in _codes_of(by_time)


def test_a_text_column_without_dates_gives_no_warning_on_time():
    frame = _table()
    frame["site"] = ["A-1", "B-2", "C-3"] * 20
    assert dated_rows_finding(frame, ["iron"], "random") is None


# --- repeated samples with a whole number as the name ---------------------------------


def _broods(rng, families=40):
    sizes = rng.integers(1, 9, families)
    brood = np.repeat(np.arange(501, 501 + families), sizes)
    level = rng.normal(0, 3, families)
    ticks = np.repeat(level, sizes) + rng.normal(0, 0.5, len(brood))
    return pd.DataFrame({"brood": brood, "x": rng.normal(size=len(brood)), "ticks": ticks})


def test_a_whole_number_id_with_uneven_counts_is_named():
    frame = _broods(np.random.default_rng(SEED))
    finding = repeated_samples_finding(frame, ["ticks"])
    assert finding is not None and finding.columns == ["brood"]
    assert repeated_samples_finding(frame, ["ticks"], "group") is None
    # A target of counts gives the same answer as a target of decimal numbers.
    frame["ticks"] = (10 * (frame["ticks"] - frame["ticks"].min())).round().astype(int)
    assert repeated_samples_finding(frame, ["ticks"]).columns == ["brood"]


def test_a_measured_whole_number_is_no_id():
    rng = np.random.default_rng(SEED)
    age = rng.normal(40, 6, 300).round().astype(int)
    frame = pd.DataFrame({"age": age, "y": np.sin(age / 3) * 3 + rng.normal(0, 0.5, 300)})
    assert repeated_samples_finding(frame, ["y"]) is None


# --- a workbook with several sheets -----------------------------------------------------


def _workbook(*sheets):
    book = openpyxl.Workbook()
    book.remove(book.active)
    for name, rows in sheets:
        sheet = book.create_sheet(name)
        for row in rows:
            sheet.append(row)
    out = io.BytesIO()
    book.save(out)
    out.seek(0)
    return out


def _send(client, book):
    return client.post("/upload", data={"file": (book, "book.xlsx")}, content_type="multipart/form-data").get_json()


def test_the_sheet_that_was_read_is_named(client):
    rows = [["x", "y"], *([i, 2 * i] for i in range(20))]
    answer = _send(client, _workbook(("About", [["key", "value"], ["a", 1], ["b", 2]]), ("Wells", rows)))
    assert answer["sheet_name"] == "About"
    assert "read the sheet 'About' of the workbook and not the sheet 'Wells'" in answer["sheet_note"]
    assert answer["sheet_note"] in answer["warnings"]
    alone = _send(client, _workbook(("Wells", rows)))
    assert alone["sheet_name"] == "Wells" and "sheet_note" not in alone


def test_many_sheets_are_counted(client):
    rows = [["x", "y"], [1, 2], [3, 4]]
    answer = _send(client, _workbook(*((f"S{i}", rows) for i in range(6))))
    assert "'S1', 'S2', 'S3' and 2 more" in answer["sheet_note"]

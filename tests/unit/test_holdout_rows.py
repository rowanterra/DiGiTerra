"""Results from the test rows of a run: score ranges, largest errors, and the file of the rows."""

import uuid

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score

from app import app
from python_scripts.preprocessing import holdout_rows as hr
from tests.unit.test_features_2026_12_19 import _run


def _regression(n=40, targets=1, seed=0, noise=1.0):
    rng = np.random.default_rng(seed)
    truth = pd.DataFrame(rng.normal(size=(n, targets)), columns=[f"y{i}" for i in range(targets)])
    truth.index = np.arange(100, 100 + n)
    pred = truth + noise * rng.normal(size=truth.shape)
    return hr.build_holdout_rows("regression", truth, pred)


def _classification(n=60, classes=("a", "b", "c"), seed=0, wrong=0.3):
    rng = np.random.default_rng(seed)
    truth = rng.choice(classes, size=n)
    pred = np.where(rng.random(n) < wrong, rng.choice(classes, size=n), truth)
    return hr.build_holdout_rows("classification", truth, pred, index=np.arange(n), target_names=["kind"])


@pytest.mark.parametrize("targets", [1, 3])
def test_the_regression_scores_are_the_scikit_learn_values(targets):
    rows = _regression(targets=targets)
    truth, pred = rows.measured.to_numpy(), rows.predicted.to_numpy()
    scores = hr.holdout_scores(rows)
    per_target = range(targets)
    assert scores["r2"] == pytest.approx(np.mean([r2_score(truth[:, i], pred[:, i]) for i in per_target]))
    assert scores["rmse"] == pytest.approx(
        np.mean([np.sqrt(mean_squared_error(truth[:, i], pred[:, i])) for i in per_target])
    )
    assert scores["mae"] == pytest.approx(np.mean([mean_absolute_error(truth[:, i], pred[:, i]) for i in per_target]))


@pytest.mark.parametrize("seed", range(8))
def test_the_classification_scores_are_the_scikit_learn_values(seed):
    # A class that is predicted and never measured, and one that is measured and never predicted.
    rows = _classification(n=25, classes=("a", "b", "c", "d"), seed=seed, wrong=0.5)
    truth, pred = rows.measured.iloc[:, 0], rows.predicted.iloc[:, 0]
    scores = hr.holdout_scores(rows)
    assert scores["accuracy"] == pytest.approx(accuracy_score(truth, pred))
    assert scores["f1_weighted"] == pytest.approx(f1_score(truth, pred, average="weighted", zero_division=0))
    assert scores["f1_macro"] == pytest.approx(f1_score(truth, pred, average="macro", zero_division=0))


def test_each_resampled_score_is_the_scikit_learn_value_of_the_drawn_rows():
    rows = _classification(n=30, seed=3)
    truth, pred, _keep, n_classes = hr._arrays(rows)
    rng = np.random.default_rng(5)
    for _ in range(50):
        pick = rng.integers(0, 30, size=30)
        got = hr._classification_scores(truth[pick], pred[pick], n_classes)
        assert got[1] == pytest.approx(f1_score(truth[pick], pred[pick], average="weighted", zero_division=0))
        assert got[2] == pytest.approx(f1_score(truth[pick], pred[pick], average="macro", zero_division=0))


def test_a_range_is_the_percentile_interval_of_the_resampled_scores():
    rows = _regression(n=30, seed=1)
    ranges = hr.score_ranges(rows, seed=7, n_resamples=500)
    truth, pred = rows.measured.to_numpy()[:, 0], rows.predicted.to_numpy()[:, 0]
    rng = np.random.default_rng(7)
    draws = []
    for _ in range(500):
        pick = rng.integers(0, 30, size=30)
        draws.append(mean_absolute_error(truth[pick], pred[pick]))
    mae = next(s for s in ranges["scores"] if s["key"] == "mae")
    assert mae["low"] == pytest.approx(np.quantile(draws, 0.025))
    assert mae["high"] == pytest.approx(np.quantile(draws, 0.975))
    assert mae["value"] == pytest.approx(mean_absolute_error(truth, pred))
    assert ranges["rows"] == 30 and ranges["unit"] == "rows" and ranges["reason"] is None


def test_the_range_holds_the_score_and_repeats_with_the_seed():
    rows = _regression(n=50, seed=2)
    first = hr.score_ranges(rows, seed=11)
    again = hr.score_ranges(rows, seed=11)
    other = hr.score_ranges(rows, seed=12)
    assert first == again
    assert first != other
    for score in first["scores"]:
        assert score["low"] <= score["value"] <= score["high"]


def test_more_test_rows_give_a_narrower_range():
    widths = []
    for n in (20, 80, 320):
        mae = next(s for s in hr.score_ranges(_regression(n=n, seed=4), seed=0)["scores"] if s["key"] == "mae")
        widths.append(mae["high"] - mae["low"])
    assert widths[0] > widths[1] > widths[2]


def test_the_range_covers_the_score_of_new_rows_at_about_the_stated_rate():
    # 200 test sets of 60 rows from one population whose MAE is known.
    truth_mae = np.sqrt(2.0 / np.pi)  # the mean absolute value of a standard normal error
    hits = 0
    for seed in range(200):
        mae = next(
            s
            for s in hr.score_ranges(_regression(n=60, seed=seed), seed=seed, n_resamples=400)["scores"]
            if s["key"] == "mae"
        )
        hits += mae["low"] <= truth_mae <= mae["high"]
    assert 0.88 <= hits / 200 <= 0.99


def test_no_range_under_ten_test_rows():
    ranges = hr.score_ranges(_regression(n=9), seed=0)
    assert ranges["scores"] == []
    assert "9 rows" in ranges["reason"] and "10 rows or more" in ranges["reason"]
    assert hr.score_range_text(ranges) == ranges["reason"]


def test_no_r2_range_when_the_measured_values_do_not_differ():
    truth = pd.DataFrame({"y": np.ones(20)})
    rows = hr.build_holdout_rows("regression", truth, truth + 0.1)
    scores = {s["key"]: s for s in hr.score_ranges(rows, seed=0)["scores"]}
    assert scores["r2"]["value"] is None and scores["r2"]["low"] is None
    assert scores["mae"]["low"] == pytest.approx(0.1)


def test_a_grouped_split_resamples_whole_groups_and_gives_a_wider_range():
    rng = np.random.default_rng(0)
    sites = np.repeat(np.arange(12), 10)
    site_error = np.repeat(rng.normal(size=12), 10)
    truth = pd.DataFrame({"y": rng.normal(size=120)})
    rows = hr.build_holdout_rows("regression", truth, truth + site_error.reshape(-1, 1))
    groups = pd.Series([f"S{i}" for i in sites], index=truth.index)
    by_row = hr.score_ranges(rows, seed=0)
    by_group = hr.score_ranges(rows, seed=0, groups=groups, group_column="site")
    assert by_group["unit"] == "groups" and by_group["groups"] == 12 and by_group["group_column"] == "site"
    width = lambda r: next(s["high"] - s["low"] for s in r["scores"] if s["key"] == "mae")  # noqa: E731
    assert width(by_group) > 1.5 * width(by_row)
    assert "12 groups of 'site'" in hr.score_range_text(by_group)


def test_no_range_for_a_grouped_split_with_few_groups_in_the_test_set():
    rows = _regression(n=40)
    groups = pd.Series(np.repeat(["a", "b", "c", "d"], 10), index=rows.measured.index)
    ranges = hr.score_ranges(rows, seed=0, groups=groups, group_column="site")
    assert ranges["scores"] == [] and "4 groups" in ranges["reason"]


def test_the_largest_errors_are_in_order_and_name_the_file_row():
    rows = _regression(n=40, seed=5)
    errors = hr.largest_errors(rows)
    assert errors["kind"] == "regression" and errors["rows"] == 40 and len(errors["items"]) == 10
    sizes = [abs(i["error"]) for i in errors["items"]]
    assert sizes == sorted(sizes, reverse=True)
    all_errors = (rows.predicted["y0"] - rows.measured["y0"]).abs()
    assert sizes[0] == pytest.approx(all_errors.max())
    top = errors["items"][0]
    assert top["file_row"] == all_errors.idxmax() + 2
    assert top["error"] == pytest.approx(top["predicted"] - top["measured"])


def test_several_targets_list_five_rows_each():
    errors = hr.largest_errors(_regression(n=40, targets=3))
    assert [i["target"] for i in errors["items"]] == ["y0"] * 5 + ["y1"] * 5 + ["y2"] * 5


def test_wrong_rows_of_a_classification_run():
    rows = _classification(n=60, seed=1)
    errors = hr.largest_errors(rows)
    truth, pred = rows.measured.iloc[:, 0], rows.predicted.iloc[:, 0]
    assert errors["wrong"] == int((truth != pred).sum()) and errors["rows"] == 60
    assert len(errors["items"]) == min(20, errors["wrong"])
    for item in errors["items"]:
        assert item["measured"] != item["predicted"]
        assert truth.loc[item["file_row"] - 2] == item["measured"]


def test_the_file_has_one_line_for_each_test_row(tmp_path):
    rows = _regression(n=12, seed=6)
    table = pd.DataFrame({"site": [f"S{i}" for i in range(200)], "other": 1.0})
    hr.write_holdout_file(rows, tmp_path / "rows.csv", table=table, columns=["site", None, "absent"])
    frame = pd.read_csv(tmp_path / "rows.csv")
    assert list(frame.columns) == ["File row", "site", "Measured y0", "Predicted y0", "Error y0"]
    assert frame["File row"].tolist() == list(range(102, 114))
    assert frame["site"].tolist() == [f"S{i}" for i in range(100, 112)]
    np.testing.assert_allclose(frame["Error y0"], frame["Predicted y0"] - frame["Measured y0"])


def test_a_class_name_does_not_start_a_formula_in_the_file_or_the_workbook(tmp_path):
    truth = np.array(["=1+1", "b"] * 6)
    pred = np.array(["b", "=1+1"] * 6)
    rows = hr.build_holdout_rows("classification", truth, pred, index=np.arange(12), target_names=["=kind"])
    hr.write_holdout_file(rows, tmp_path / "rows.csv")
    text = (tmp_path / "rows.csv").read_text()
    assert "\n2,'=1+1,b,no" in text and "'Measured =kind" not in text
    summary = hr.summarize_holdout(rows, seed=0)
    from openpyxl import Workbook, load_workbook

    Workbook().save(tmp_path / "w.xlsx")
    hr.add_sheets(tmp_path / "w.xlsx", hr.holdout_sheets(summary))
    sheet = load_workbook(tmp_path / "w.xlsx")["Wrong Rows"]
    cells = [c.value for row in sheet.iter_rows() for c in row]
    assert "'=1+1" in cells
    assert not any(isinstance(c, str) and c.startswith("=") for c in cells)


def test_a_record_that_cannot_be_built_leaves_none():
    hr.record_holdout_rows("regression", np.zeros(5), np.zeros(4))
    assert hr.get_holdout_rows() is None
    hr.record_holdout_rows("regression", np.zeros(5), np.ones(5))
    assert hr.get_holdout_rows().n == 5
    hr.set_holdout_rows(None)


def test_a_time_ordered_split_gets_the_note_on_dependent_rows():
    summary = hr.summarize_holdout(_regression(n=30), seed=0, split_method="time", split_column="date")
    assert summary["score_ranges"]["note"] == hr.TIME_SPLIT_NOTE
    assert hr.TIME_SPLIT_NOTE in hr.score_range_text(summary["score_ranges"])
    assert hr.summarize_holdout(_regression(n=30), seed=0)["score_ranges"]["note"] is None


def test_scores_by_group_are_the_scores_of_the_rows_of_each_value():
    rows = _regression(n=40, seed=7)
    names = np.array(["north"] * 20 + ["south"] * 15 + ["east"] * 2 + ["west"] * 3)
    groups = pd.Series(names, index=rows.measured.index)
    by_group = hr.scores_by_group(rows, groups, "area")
    assert by_group["column"] == "area" and by_group["reason"] is None and by_group["groups_total"] == 4
    assert [(g["group"], g["rows"]) for g in by_group["groups"]] == [
        ("north", 20),
        ("south", 15),
        ("west", 3),
        ("east", 2),
    ]
    truth, pred = rows.measured["y0"].to_numpy(), rows.predicted["y0"].to_numpy()
    for group in by_group["groups"][:3]:
        pick = names == group["group"]
        assert group["scores"]["r2"] == pytest.approx(r2_score(truth[pick], pred[pick]))
        assert group["scores"]["mae"] == pytest.approx(mean_absolute_error(truth[pick], pred[pick]))
    # A value with fewer than 3 test rows is counted and not scored.
    assert by_group["groups"][3]["scores"] is None
    sheet = hr.holdout_sheets({"scores_by_group": by_group})["Scores by Group"]
    assert list(sheet.columns) == ["area", "Test rows", "R²", "RMSE", "MAE"]
    assert sheet["Test rows"].tolist() == [20, 15, 3, 2] and np.isnan(sheet["MAE"].iloc[3])


def test_a_classification_group_states_accuracy_and_no_f1_score():
    """A group with one measured class had a macro F1 of 0.3 at an accuracy of 0.82 (audit of 2026-12-24)."""
    truth = np.array(["a"] * 11 + ["a", "b", "c"] * 5)
    pred = truth.copy()
    pred[:2] = ["b", "c"]  # two wrong rows in the group that has class a alone
    rows = hr.build_holdout_rows("classification", truth, pred, index=np.arange(26), target_names=["kind"])
    groups = pd.Series(["one"] * 11 + ["mixed"] * 15, index=np.arange(26))
    by_group = hr.scores_by_group(rows, groups, "site")
    assert by_group["labels"] == {"accuracy": "Accuracy"}
    scores = {g["group"]: g["scores"] for g in by_group["groups"]}
    assert scores["one"] == {"accuracy": pytest.approx(9 / 11)}
    assert scores["mixed"] == {"accuracy": 1.0}
    sheet = hr.holdout_sheets({"scores_by_group": by_group})["Scores by Group"]
    assert [c for c in sheet.columns if "F1" in c] == []
    # The scores of all test rows keep the two F1 scores.
    assert set(hr.holdout_scores(rows)) == {"accuracy", "f1_weighted", "f1_macro"}


def test_scores_by_group_count_blank_rows_and_state_when_no_value_has_three_rows():
    rows = _classification(n=30, seed=2)
    groups = pd.Series(["a"] * 10 + ["b"] * 10 + [None] * 10, index=rows.measured.index)
    by_group = hr.scores_by_group(rows, groups, "site")
    assert by_group["rows_without_group"] == 10 and by_group["groups_total"] == 2
    truth, pred = rows.measured.iloc[:10, 0], rows.predicted.iloc[:10, 0]
    assert by_group["groups"][0]["scores"]["accuracy"] == pytest.approx(accuracy_score(truth, pred))
    each = hr.scores_by_group(rows, pd.Series(np.arange(30), index=rows.measured.index), "id")
    assert "No value of 'id' has 3 test rows" in each["reason"]
    assert hr.scores_by_group(rows, None, "site") is None


# --- through the routes -------------------------------------------------------


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    frame["y"] = frame["a"] * 2 + frame["b"] + rng.normal(size=n)
    return frame


def test_a_regression_run_states_ranges_errors_and_the_file(client):
    frame = _frame()
    result = _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4)
    ranges = result["score_ranges"]
    scores = {s["key"]: s for s in ranges["scores"]}
    # The value of the range record is the score of the results table.
    assert f"{scores['r2']['value']:.3f}" == result["valscore"]
    assert f"{scores['rmse']['value']:.3f}" == result["valrmse"]
    assert f"{scores['mae']['value']:.3f}" == result["valmae"]
    assert ranges["rows"] == result["test_n"] == 24 and ranges["digits"] == 3
    assert scores["r2"]["low"] < scores["r2"]["value"] < scores["r2"]["high"]
    assert len(result["largest_errors"]["items"]) == 10
    assert result["test_rows_file"] == hr.TEST_ROWS_FILE

    answer = client.get(f"/download/{hr.TEST_ROWS_FILE}")
    assert answer.status_code == 200
    import io

    rows = pd.read_csv(io.BytesIO(answer.data))
    assert len(rows) == 24
    # Each line of the file is a row of the uploaded table.
    np.testing.assert_allclose(rows["Measured y"], frame["y"].iloc[rows["File row"] - 2])
    assert r2_score(rows["Measured y"], rows["Predicted y"]) == pytest.approx(scores["r2"]["value"])

    from openpyxl import load_workbook

    book = load_workbook(io.BytesIO(client.get("/download/model_performance.xlsx").data))
    assert "Score Ranges" in book.sheetnames and "Largest Errors" in book.sheetnames
    assert book["Score Ranges"]["A2"].value == "R²"
    assert book["Score Ranges"]["B2"].value == pytest.approx(float(result["valscore"]))
    card = client.get("/user-visualizations/model_card.html").get_data(as_text=True)
    assert "Range of each test score: R² " in card
    import json

    manifest = json.loads(client.get("/user-visualizations/manifest.json").data)
    assert manifest["score_ranges"]["scores"][0]["key"] == "r2"


def test_a_classification_run_states_ranges_and_wrong_rows(client):
    rng = np.random.default_rng(2)
    frame = _frame(n=150, seed=2)
    frame["kind"] = np.where(frame["y"] + rng.normal(size=150) > 0, "high", "low")
    result = _run(client, frame, [0, 1, 2], [4], "Logistic_classifier", seedValue=1)
    ranges = result["score_ranges"]
    scores = {s["key"]: s for s in ranges["scores"]}
    assert set(scores) == {"accuracy", "f1_weighted", "f1_macro"}
    assert f"{scores['accuracy']['value']:.3f}" == result["accuracy"]
    assert f"{scores['f1_weighted']['value']:.3f}" == result["f1score"]
    assert f"{scores['f1_macro']['value']:.3f}" == result["macro_f1score"]
    wrong = result["largest_errors"]
    assert wrong["kind"] == "classification"
    assert wrong["wrong"] == round((1 - scores["accuracy"]["value"]) * wrong["rows"])
    for item in wrong["items"]:
        assert frame["kind"].iloc[item["file_row"] - 2] == item["measured"]


def test_a_grouped_split_run_resamples_groups_and_writes_the_group_in_the_file(client):
    rng = np.random.default_rng(3)
    frame = _frame(n=200, seed=3)
    frame.insert(0, "site", np.repeat([f"S{i:02d}" for i in range(40)], 5))
    frame["y"] += np.repeat(rng.normal(size=40), 5)
    result = _run(client, frame, [1, 2, 3], [4], "Linear", seedValue=2, splitMethod="group", splitColumn=0)
    ranges = result["score_ranges"]
    assert ranges["unit"] == "groups" and ranges["group_column"] == "site" and ranges["groups"] >= 5
    import io

    rows = pd.read_csv(io.BytesIO(client.get(f"/download/{hr.TEST_ROWS_FILE}").data))
    assert rows.columns[1] == "site"
    assert rows["site"].nunique() == ranges["groups"]


def test_a_cluster_run_has_no_test_row_results_and_removes_the_earlier_file(client):
    frame = _frame()
    _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4)
    assert client.get(f"/download/{hr.TEST_ROWS_FILE}").status_code == 200
    result = _run(client, frame, [0, 1, 2], [3], "kmeans", seedValue=4)
    assert result.get("score_ranges") is None and result.get("test_rows_file") is None
    assert client.get(f"/download/{hr.TEST_ROWS_FILE}").status_code == 404


def test_a_run_states_the_scores_of_each_value_of_the_named_column(client):
    frame = _frame(n=200, seed=5)
    frame["season"] = np.tile(["dry", "wet", "wet", "dry", "wet"], 40)
    result = _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4, scoreByColumn=4)
    by_group = result["scores_by_group"]
    assert by_group["column"] == "season" and by_group["digits"] == 3
    import io

    rows = pd.read_csv(io.BytesIO(client.get(f"/download/{hr.TEST_ROWS_FILE}").data))
    assert list(rows.columns[:2]) == ["File row", "season"]
    for group in by_group["groups"]:
        part = rows[rows["season"] == group["group"]]
        assert group["rows"] == len(part)
        assert group["scores"]["rmse"] == pytest.approx(
            np.sqrt(mean_squared_error(part["Measured y"], part["Predicted y"]))
        )
    from openpyxl import load_workbook

    book = load_workbook(io.BytesIO(client.get("/download/model_performance.xlsx").data))
    assert [c.value for c in book["Scores by Group"][1]] == ["season", "Test rows", "R²", "RMSE", "MAE"]
    # The column changes no score of the run.
    plain = _run(client, frame, [0, 1, 2], [3], "Linear", seedValue=4)
    assert plain["scores_by_group"] is None
    assert (plain["valscore"], plain["valrmse"]) == (result["valscore"], result["valrmse"])


def test_a_grouped_split_states_the_scores_of_the_groups_without_a_named_column(client):
    frame = _frame(n=200, seed=3)
    frame.insert(0, "site", np.repeat([f"S{i:02d}" for i in range(40)], 5))
    result = _run(client, frame, [1, 2, 3], [4], "Linear", seedValue=2, splitMethod="group", splitColumn=0)
    by_group = result["scores_by_group"]
    assert by_group["column"] == "site"
    assert all(g["rows"] == 5 for g in by_group["groups"])


def test_a_column_that_the_file_does_not_have_ends_the_run_with_a_message(client):
    result = _run(client, _frame(), [0, 1, 2], [3], "Linear", seedValue=4, scoreByColumn=40, expect_error=True)
    assert "Scores by Group names column AO, which the file does not have" in result["error"]

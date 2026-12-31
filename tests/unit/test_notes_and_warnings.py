"""Few removed or duplicate rows are a note of the results, and many are a data warning."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from python_scripts.preprocessing.guardrails import (
    FINDING_TITLES,
    duplicate_rows_finding,
    repeated_samples_finding,
    rows_removed_severity,
    run_guardrails,
)
from python_scripts.reporting.bundle import model_summary, render_model_card
from python_scripts.reporting.report import _preprocessing_section


def _checks(df, features, target, task="classification", **kwargs):
    return run_guardrails(df, features, [target], task, **kwargs).to_dict()


def _codes(checks, kind):
    return [f["code"] for f in checks[kind]]


def test_the_duplicate_of_iris_is_a_note():
    df = pd.read_csv("examples/iris.csv")
    checks = _checks(df, list(df.columns[:-1]), df.columns[-1])
    assert "duplicate_rows" not in _codes(checks, "warnings")
    note = next(f for f in checks["notes"] if f["code"] == "duplicate_rows")
    assert note["title"] == "Duplicate rows"
    assert note["message"].startswith("1 of 150 rows is an exact duplicate")


@pytest.mark.parametrize(
    ("duplicates", "rows", "test_rows", "severity"),
    [(1, 150, 30, "note"), (3, 333, 67, "note"), (4, 333, 67, "warn"), (1, 48, 10, "warn"), (1, 100, 20, "note")],
)
def test_the_limit_for_duplicates_follows_the_test_rows(duplicates, rows, test_rows, severity):
    assert duplicate_rows_finding(duplicates, rows, test_rows).severity == severity


def test_one_duplicate_in_a_small_table_is_a_warning():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(40, 3)), columns=["a", "b", "y"])
    df = pd.concat([df, df.iloc[:1]], ignore_index=True)
    assert "duplicate_rows" in _codes(_checks(df, ["a", "b"], "y", "regression"), "warnings")


def test_a_smaller_test_set_turns_the_note_into_a_warning():
    df = pd.read_csv("examples/iris.csv")
    checks = _checks(df, list(df.columns[:-1]), df.columns[-1], test_size=0.1)
    assert "duplicate_rows" in _codes(checks, "warnings") and checks["notes"] == []


def test_repeated_sites_still_warn():
    rng = np.random.default_rng(1)
    site = np.repeat(np.arange(30), 5)
    df = pd.DataFrame({"site": [f"S{s}" for s in site], "x": rng.normal(size=150)})
    df["y"] = rng.normal(size=30)[site] + rng.normal(scale=0.1, size=150)
    assert repeated_samples_finding(df, ["y"]).severity == "warn"


@pytest.mark.parametrize(
    ("before", "after", "losses", "severity"),
    [
        (344, 333, {}, "note"),
        (100, 95, {}, "note"),
        (100, 94, {}, "warn"),
        (100, 97, {"rare": 1.0}, "warn"),
        (100, 97, {"rare": 0.5}, "note"),
    ],
)
def test_the_limit_for_removed_rows(before, after, losses, severity):
    assert rows_removed_severity(before, after, losses) == severity


def test_the_model_card_states_a_note_without_the_warning_style():
    note = {"title": "Rows removed", "code": "rows_removed", "message": "The cleaning settings removed 11 of 344 rows."}
    card = render_model_card({"data_checks": {"n_rows": 333, "n_features": 6, "warnings": [], "notes": [note]}})
    assert "<p>Rows removed: The cleaning settings removed 11 of 344 rows.</p>" in card
    assert "Data warning.</strong>" not in card


def test_the_report_states_a_note_with_the_rows():
    note = {"title": "Rows removed", "code": "rows_removed", "message": "The cleaning settings removed 11 of 344 rows."}
    run = {"request": {}, "result": {"data_checks": {"n_rows": 333, "warnings": [], "notes": [note]}}, "names": {}}
    rows = [[str(cell) for cell in row] for table in _preprocessing_section(run).tables for row in table.rows]
    assert ["Rows removed", note["message"]] in rows


def test_every_finding_that_does_not_stop_a_run_has_a_name():
    """The first column of the warning table has the name of the finding."""
    source = "\n".join(p.read_text(encoding="utf-8") for p in Path("python_scripts").rglob("*.py"))
    codes = set(re.findall(r'(?:Finding\(|\.add\()\s*"([a-z_]+)",\s*(?:"(?:warn|note)"|rows_removed_severity)', source))
    assert len(codes) > 30
    assert codes - set(FINDING_TITLES) == set()


def test_a_shared_model_of_an_earlier_version_gets_the_names_from_the_codes():
    old = {
        "data_checks": {"warnings": [{"code": "train_test_gap", "message": "A gap."}, {"code": "x", "message": "m"}]}
    }
    summary = model_summary(old)
    assert summary["warning_rows"] == [
        {"title": "Overfitting", "message": "A gap."},
        {"title": "Warning", "message": "m"},
    ]
    assert summary["note_rows"] == []

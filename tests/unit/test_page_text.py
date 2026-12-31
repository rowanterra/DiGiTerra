"""The saved files have the names, the number signs and the decimal places of the pages."""

import html
import re
from pathlib import Path

import openpyxl
import pytest

from core.disclaimer import DISCLAIMER
from python_scripts.plotting.graphics_pdf import begin_run_pdf, end_run_pdf, title_model
from python_scripts.reporting import page_text
from python_scripts.reporting.bundle import render_model_card
from python_scripts.reporting.run_history import random_split_text, write_history_file
from python_scripts.reporting.workbook_style import score_formats, style_workbook

TEMPLATES = Path(__file__).resolve().parents[2] / "templates"


@pytest.mark.parametrize(
    ("text", "shown"),
    [
        ("-0.049", "−0.049"),
        ("1e-05", "1 × 10⁻⁵"),
        ("-2.5e+16", "−2.5 × 10¹⁶"),
        ("0.510", "0.510"),
        ("2026-12-31", "2026-12-31"),
        ("site-1", "site-1"),
        ("-", "-"),
        ("", ""),
    ],
)
def test_a_number_has_a_minus_sign_and_a_power_of_ten(text, shown):
    assert page_text.number_signs(text) == shown


def test_a_hyperparameter_keeps_the_words_and_the_type_of_scikit_learn():
    assert page_text.setting_value({"a": True, "b": None, "c": 1.0, "d": 1, "e": 1e-05}) == (
        "a: True, b: None, c: 1.0, d: 1, e: 1 × 10⁻⁵"
    )


def test_the_option_names_are_on_the_page():
    page = html.unescape((TEMPLATES / "index.html").read_text(encoding="utf-8"))
    options = dict(re.findall(r'<option value="([^"]+)"[^>]*>([^<]+)</option>', page))
    for names in (page_text.CROSS_VALIDATION, page_text.OUTLIERS, page_text.SEARCHES, page_text.SELECTION):
        for value, name in names.items():
            assert options[value].startswith(name), value


def test_the_disclaimer_of_the_files_is_that_of_the_pages():
    template = (TEMPLATES / "_disclaimer.html").read_text(encoding="utf-8")
    template = re.sub(r"\{#.*?#\}", "", template, flags=re.S)
    template = re.sub(r'<a href="([^"]+)"[^>]*>([^<]+)</a>', r"\2 (\1)", template)
    assert " ".join(template.split()) == DISCLAIMER


def test_the_model_card_has_no_record_keys():
    card = render_model_card(
        {
            "created_at": "2026-12-31T16:07:03+00:00",
            "model": {"name": "kmeans", "problem_type": "cluster", "params": {"tol": 1e-05}},
            "metrics": {"test_silhouette": "-0.12"},
            "preprocessing": {"feature_scaler": "standard", "inference_config": {"drop_missing": "none"}},
            "baseline": {"metric": "R²", "description": "The mean", "baseline_value": -0.0494, "model_value": 0.4664},
            "cross_validation": [
                {"Metric": "r2", "Mean": -0.5, "Std": 0.25},
                {"Metric": "Folds", "Mean": 2, "Std": ""},
            ],
        }
    )
    for text in ("K-Means", "Clustering", "2026-12-31 16:07 UTC", "Silhouette (test)", "<td>−0.12</td>", "Standard"):
        assert text in card
    for text in (
        "scores −0.05 R²",
        "the model scores 0.47",
        "−0.50 ± 0.25",
        "<td>2</td>",
        "tol: 1 × 10⁻⁵",
        "Disclaimer",
    ):
        assert text in card
    for text in ("inference_config", "feature_scaler", "kmeans", "{}", "(validation)", "+00:00"):
        assert text not in card


def test_scores_show_the_decimal_places_and_counts_stay_whole():
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Overall Performance"
    rows = [["Units"], ["Training R²", 0.51], ["Support (rows)", 29], ["Best K", 3], ["Test RMSE", 123456.789]]
    rows += [["Silhouette for each K"], [None, 2, 0.581]]
    for row in rows:
        sheet.append(row)
    score_formats(book, 3)
    style_workbook(book, ["Overall Performance"])
    assert [sheet[c].number_format for c in ("B2", "B3", "B4", "B7", "C7")] == [
        "0.000",
        "General",
        "General",
        "General",
        "0.000",
    ]
    assert sheet["B2"].value == 0.51
    assert sheet.column_dimensions["B"].width >= len("123456.789") + 2


def test_the_run_list_opens_in_excel_with_its_signs(tmp_path):
    path = tmp_path / "run_history.csv"
    write_history_file([{"run": 1, "scores": [{"label": "R² (test)", "value": "0.4"}]}], path)
    assert path.read_bytes().startswith(b"\xef\xbb\xbfRun,")
    assert random_split_text("site") == "Random split, stratified by site."


def test_a_title_has_the_name_of_the_page_during_a_run():
    assert title_model("RandomForest (DiGiTerra)") == "RandomForest (DiGiTerra)"
    begin_run_pdf([], model="Random Forest Classifier")
    try:
        assert title_model("RandomForest (DiGiTerra AutoML)") == "Random Forest Classifier (DiGiTerra AutoML)"
    finally:
        end_run_pdf()

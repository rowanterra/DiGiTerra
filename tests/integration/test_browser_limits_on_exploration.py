"""Data Exploration names the columns that wait for a rule for values below a detection limit."""

import numpy as np
import pandas as pd
import pytest

from tests.integration.test_browser_advanced import base_url, browser  # noqa: F401
from tests.integration.test_browser_every_setting import Form
from tests.integration.test_browser_sheet import _upload

NOTE = "#exploreLimitNote"
ROWS = 40


@pytest.fixture
def page(browser, base_url):  # noqa: F811
    opened = Form(browser, base_url)
    yield opened.page
    opened.close()


def _table(path, **changed):
    rng = np.random.default_rng(5)
    values = {name: rng.normal(5, 1, ROWS).round(3).astype(str) for name in ("fe", "al", "ph", "flow", "y")}
    for name, cell in changed.items():
        values[name][:3] = cell
    pd.DataFrame(values).to_csv(path, index=False)
    return path


def _explore(page):
    page.click('.tab-button[data-tab="processing"]')
    page.wait_for_selector("#corrForm", state="visible")


def _continue_with(page, rule):
    page.click('.tab-button[data-tab="model-preprocessing"]')
    page.select_option("#outputType1", "Numeric")
    page.fill("#indicators", "A-D")
    page.fill("#predictors", "E")
    page.press("#predictors", "Tab")
    page.wait_for_selector("#preprocessDetectionLimitRule")
    page.select_option("#preprocessDetectionLimitRule", rule)
    with page.expect_response(lambda r: r.url.endswith("/preprocess")) as answer:
        page.evaluate("() => document.getElementById('preprocessform').requestSubmit()")
    assert answer.value.status == 200
    page.wait_for_selector("#columnSelection", state="visible")


def _statistics_have(page, columns):
    page.fill("#corrCols", "A-D")
    with page.expect_response(lambda r: r.url.endswith("/correlationMatrices"), timeout=60000) as answer:
        page.evaluate("() => document.getElementById('corrForm').requestSubmit()")
    assert answer.value.status == 200
    page.wait_for_function(
        "names => [...document.querySelectorAll('.explore-stats-table tbody td:first-child')]"
        ".map((c) => c.textContent).join() === names",
        arg=",".join(columns),
    )


def test_the_page_names_the_columns_until_a_rule_replaces_the_values(page, tmp_path):
    _upload(page, _table(tmp_path / "mine.csv", fe="<0.01", al="<0.1"))
    _explore(page)
    text = page.inner_text(NOTE)
    assert text == (
        "The columns fe and al have values below a detection limit, and this page leaves them out until a rule on "
        "Model Preprocessing replaces the values."
    )
    assert page.locator(f"{NOTE} code.column-name").all_inner_texts() == ["fe", "al"]
    _statistics_have(page, ["ph", "flow"])
    _continue_with(page, "text")
    _explore(page)
    assert page.inner_text(NOTE) == text
    _continue_with(page, "half")
    _explore(page)
    assert page.is_hidden(NOTE)
    _statistics_have(page, ["fe", "al", "ph", "flow"])


def test_a_new_file_changes_the_line(page, tmp_path):
    _upload(page, _table(tmp_path / "one.csv", fe=">20"))
    _explore(page)
    assert page.inner_text(NOTE).startswith("The column fe has values above a detection limit, and this page leaves it")
    page.click('.tab-button[data-tab="upload"]')
    _upload(page, _table(tmp_path / "none.csv"))
    _explore(page)
    assert page.is_hidden(NOTE)


def test_a_joined_table_has_the_line_once(page, tmp_path):
    first = _table(tmp_path / "first.csv", fe="<0.01")
    frame = pd.read_csv(first)
    frame.insert(0, "site", range(ROWS))
    frame.to_csv(first, index=False)
    second = tmp_path / "second.csv"
    pd.DataFrame({"site": range(ROWS), "mn": ["<0.2"] * 2 + ["1.5"] * (ROWS - 2)}).to_csv(second, index=False)
    _upload(page, first)
    _explore(page)
    assert page.locator(f"{NOTE} code.column-name").all_inner_texts() == ["fe"]
    page.click("#advancedToolsDetails > summary")
    page.click("#joinDetails > summary")
    page.set_input_files("#joinFile", str(second))
    page.wait_for_selector("#joinApply:enabled")
    page.click("#joinApply")
    page.wait_for_function("n => document.querySelectorAll(n + ' code').length === 2", arg=NOTE)
    assert page.locator(f"{NOTE} code.column-name").all_inner_texts() == ["fe", "mn"]
    assert "detection limit" not in page.locator("#uploadNotes").text_content()


def test_the_line_follows_the_type_of_a_column(page, tmp_path):
    _upload(page, _table(tmp_path / "mine.csv", fe=["<0.01", "dry", "<0.01"], al="<0.1"))
    names = f"[...document.querySelectorAll('{NOTE} code')].map((c) => c.textContent).join()"
    before = page.evaluate(names)
    page.locator('.sheet-type[data-column="0"]').select_option("number")
    page.click("text=Change to Number")
    page.wait_for_function(f"was => {names} !== was", arg=before)
    page.click("text=Undo")
    page.wait_for_function(f"was => {names} === was", arg=before)

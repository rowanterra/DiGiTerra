"""The sheet of Upload and View File, and its type menu in every mode of the page."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from tests.integration.test_browser_advanced import EXAMPLES, base_url, browser  # noqa: F401
from tests.integration.test_browser_every_setting import Form

ROWS = 60
SAMPLE, DAY, ROCK, MINE, FLOW, X, Y = range(7)


@pytest.fixture
def table(tmp_path):
    rng = np.random.default_rng(3)
    x = rng.normal(5, 1, ROWS).round(3)
    path = tmp_path / "mines.csv"
    pd.DataFrame(
        {
            "sample": [f"Site {i} inflow" for i in range(ROWS)],
            "day": pd.date_range("2024-01-01", periods=ROWS).strftime("%Y-%m-%d"),
            "rock": ["shale", "coal", "sand"] * 20,
            "mine": [i % 12 + 1 for i in range(ROWS)],
            "flow": ["dry" if i == 3 else f"{v} gpm" if i % 4 == 0 else str(v) for i, v in enumerate(x)],
            "x": x,
            "y": (x * 2 + rng.normal(0, 0.1, ROWS)).round(3),
        }
    ).to_csv(path, index=False)
    return path


@pytest.fixture
def session(browser, base_url):  # noqa: F811
    opened = Form(browser, base_url)
    yield opened
    opened.close()


def _upload(page, path):
    page.evaluate("() => { const b = document.getElementById('startModelingButton'); if (b) b.click(); }")
    page.set_input_files("#file", str(path))
    with page.expect_response(lambda r: r.url.endswith("/upload")) as up:
        page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
    assert up.value.status == 200
    page.wait_for_selector("#sheetBox tbody td")


def _menu(page, column):
    return page.locator(f'.sheet-type[data-column="{column}"]')


def _reason(page, starts):
    page.wait_for_function("t => document.getElementById('sheetReason').textContent.startsWith(t)", arg=starts)
    return page.inner_text("#sheetReason")


def _settings(page, features="A-F"):
    page.click('.tab-button[data-tab="model-preprocessing"]')
    page.select_option("#outputType1", "Numeric")
    page.fill("#indicators", features)
    page.fill("#predictors", "G")
    page.press("#predictors", "Tab")
    page.wait_for_selector("[data-category-columns]")
    page.wait_for_timeout(400)


def test_the_page_stays_open_with_the_sheet_under_the_upload_area(session, table):
    page = session.page
    _upload(page, table)
    form, sheet = (page.locator(s).bounding_box() for s in ("#uploadForm", "#sheetBox"))
    assert form["y"] + form["height"] <= sheet["y"] and sheet["height"] <= 320
    assert page.is_hidden("#columnsection")
    assert page.inner_text("#sheetShape") == "60 rows, 7 columns"
    letters = page.locator(".sheet-letters th[data-column]").all_inner_texts()
    assert letters == list("ABCDEFG")
    assert [_menu(page, i).input_value() for i in range(7)] == [
        "text", "date", "category", "number", "category", "number", "number",
    ]  # fmt: skip
    assert page.inner_text("#sheetNextOdd") == "4 columns to check ›"
    page.click("#sheetNextOdd")
    assert "different value in almost every row, and the models skip" in _reason(page, "sample")
    # The page of the file is one click away, and no question is asked.
    page.click("#narrativeNext")
    page.wait_for_selector("#columnsection", state="visible")
    assert page.is_hidden("#sheetSection")
    page.click('.tab-button[data-tab="upload"]')
    assert page.is_visible("#sheetSection") and page.is_visible("#uploadForm")
    assert not session.errors, session.errors


def test_the_menu_and_model_preprocessing_are_one_setting(session, table):
    page = session.page
    _upload(page, table)
    _menu(page, MINE).select_option("category")
    assert "was read as a number and now has the type Category" in _reason(page, "mine")
    _settings(page)
    assert page.input_value("#transformerColumn") == "C, D, E"
    findings = page.inner_text("#preprocessFindings")
    assert "The models skip the columns sample and day" in findings
    # The field on Model Preprocessing sets the menu.
    page.evaluate(
        "() => { const e = document.getElementById('transformerColumn'); e.value = 'A, C, E';"
        " e.dispatchEvent(new Event('change', { bubbles: true })); }"
    )
    page.wait_for_function("() => !document.getElementById('preprocessFindings').textContent.includes('sample and')")
    page.click('.tab-button[data-tab="upload"]')
    # The sheet is drawn in the frame after the page is shown.
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")
    assert _menu(page, MINE).input_value() == "number"
    assert _menu(page, SAMPLE).input_value() == "category"
    assert _menu(page, DAY).input_value() == "date"
    _menu(page, SAMPLE).select_option("text")
    page.click('.tab-button[data-tab="model-preprocessing"]')
    page.wait_for_function("() => document.getElementById('preprocessFindings').textContent.includes('sample and')")
    assert page.input_value("#transformerColumn") == "C, E"
    assert not session.errors, session.errors


@pytest.mark.parametrize("mode", ["simple", "advanced", "automl"])
def test_the_types_reach_the_run_of_each_mode(session, table, mode):
    page = session.page
    _upload(page, table)
    _menu(page, MINE).select_option("category")
    _reason(page, "mine")
    _menu(page, X).select_option("text")
    _reason(page, "x")
    _settings(page)
    with page.expect_response(lambda r: r.url.endswith("/preprocess")) as pre:
        page.click("#narrativeNext")
    assert pre.value.status == 200, pre.value.text()
    assert json.loads(pre.value.request.post_data)["indicators"] == [ROCK, MINE, FLOW]
    page.wait_for_timeout(400)
    session.choose_mode(mode)
    session.choose_model(mode + "NModels", "Ridge")
    sent = session.run()
    assert sent["indicators"] == [ROCK, MINE, FLOW]
    assert sent["useTransformer"] == "Yes" and sent["transformerCols"] == [ROCK, MINE, FLOW]


def test_text_to_number_states_the_blanks_first_and_undo_puts_the_text_back(session, table):
    page = session.page
    _upload(page, table)
    _menu(page, FLOW).select_option("number")
    text = _reason(page, "flow has 1 cell")
    assert "such as dry. The type Number makes it blank." in text
    page.click("text=Cancel")
    assert _menu(page, FLOW).input_value() == "category"
    _menu(page, FLOW).select_option("number")
    page.click("text=Change to Number")
    assert "1 cell with other text is blank." in _reason(page, "flow was read as text")
    page.wait_for_function(
        "() => document.querySelector('#sheetBox tbody tr:nth-child(4) td:nth-child(6)').textContent === ''"
    )
    page.click("text=Undo")
    _reason(page, "flow has numbers with other text")
    page.wait_for_function(
        "() => document.querySelector('#sheetBox tbody tr:nth-child(4) td:nth-child(6)').textContent === 'dry'"
    )
    # A column of words has no numbers, so the table stays.
    _menu(page, ROCK).select_option("number")
    assert "has no numbers" in _reason(page, "The column rock")
    assert _menu(page, ROCK).input_value() == "category"


def test_a_wide_and_long_table_draws_the_part_in_view(session, tmp_path):
    page = session.page
    path = tmp_path / "wide.csv"
    frame = pd.DataFrame(np.arange(3000 * 120).reshape(3000, 120) / 8, columns=[f"c{i}" for i in range(120)])
    frame.to_csv(path, index=False)
    _upload(page, path)
    assert page.locator("#sheetBox td").count() < 1500
    page.evaluate(
        "() => { const b = document.getElementById('sheetBox');"
        " b.scrollTop = b.scrollHeight; b.scrollLeft = b.scrollWidth; }"
    )
    last = str(frame.iloc[-1, -1])
    page.wait_for_function(
        "t => [...document.querySelectorAll('#sheetBox td')].some((c) => c.textContent === t)", arg=last
    )
    assert page.locator(".sheet-letters th[data-column]").last.inner_text() == "DP"


def test_a_second_file_replaces_the_sheet(session, table):
    page = session.page
    _upload(page, table)
    _menu(page, MINE).select_option("category")
    _reason(page, "mine")
    page.set_input_files("#file", os.path.join(EXAMPLES, "penguins.csv"))
    page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
    page.click("#replaceDialogReplace")
    page.wait_for_function("() => document.getElementById('sheetShape').textContent.startsWith('344 rows')")
    page.wait_for_selector("#sheetBox tbody td")
    assert page.locator(".sheet-type.is-changed").count() == 0

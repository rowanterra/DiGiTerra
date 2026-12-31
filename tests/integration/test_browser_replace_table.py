"""The question before a new file replaces a table with work on it, for every way a file comes in."""

import os

import pytest

from tests.integration.test_browser_advanced import EXAMPLES, Session, base_url, browser  # noqa: F401

PENGUINS, IRIS = (os.path.join(EXAMPLES, name) for name in ("penguins.csv", "iris.csv"))


@pytest.fixture
def session(browser, base_url):  # noqa: F811
    opened = Session(browser, base_url, intercept=False)
    opened.uploads = []
    opened.page.on("request", lambda r: opened.uploads.append(r.url) if r.url.endswith("/upload") else None)
    opened.page.on("dialog", lambda d: d.accept())
    yield opened
    opened.close()


def _send(page, path):
    page.set_input_files("#file", path)
    page.click("#uploadForm button[type=submit]")


def _wait_for(page, name):
    page.wait_for_function("n => uploadedFileName === n && sheet && sheet.columns.length", arg=name)
    page.wait_for_selector("#sheetBox tbody td")


def _start(page, path=PENGUINS):
    page.click("#startModelingButton")
    _send(page, path)
    _wait_for(page, os.path.basename(path))


def _example(page, key):
    page.click("#tryExampleMenu")
    page.click(f'#exampleMenu [data-example="{key}"]')


def _asked(page):
    page.wait_for_selector("#replaceDialog[open]")
    return page.inner_text("#replaceDialogText")


def _kept(page):
    """Wait until the page has emptied the field of the refused file. A file that is sent earlier is taken out too."""
    page.wait_for_function("() => !document.getElementById('file').value")


def _year_as_category(page):
    page.locator(".sheet-type[data-column='2']").select_option("category")
    page.wait_for_function("() => workOnTheTable().length === 1")


def test_no_question_without_work_on_the_table(session):
    page = session.page
    _start(page)
    assert page.evaluate("() => workOnTheTable()") == []
    _send(page, IRIS)
    _wait_for(page, "iris.csv")
    assert len(session.uploads) == 2 and page.is_hidden("#replaceDialog")
    assert not session.errors, session.errors


@pytest.mark.parametrize("leave", ["button", "Escape"])
def test_the_table_and_its_choices_stay(session, leave):
    page = session.page
    _start(page)
    _year_as_category(page)
    _send(page, IRIS)
    assert _asked(page) == "The file iris.csv replaces penguins.csv and removes the changed column types."
    assert page.is_hidden("#replaceDialogSave")
    assert page.evaluate("() => document.activeElement.id") == "replaceDialogKeep"
    if leave == "button":
        page.click("#replaceDialogKeep")
    else:
        page.keyboard.press("Escape")
    page.wait_for_selector("#replaceDialog", state="hidden")
    _kept(page)
    page.wait_for_timeout(300)
    assert len(session.uploads) == 1
    assert page.inner_text("#sheetName") == "penguins.csv" and page.input_value("#file") == ""
    assert page.locator(".sheet-type[data-column='2']").input_value() == "category"
    # The next file gets the question again.
    _send(page, IRIS)
    _asked(page)
    page.click("#replaceDialogReplace")
    _wait_for(page, "iris.csv")
    assert page.evaluate("() => workOnTheTable()") == []
    assert not session.errors, session.errors


def test_selected_columns_and_graphics_are_work(session):
    page = session.page
    _start(page)
    page.click('.tab-button[data-tab="model-preprocessing"]')
    page.select_option("#outputType1", "Numeric")
    page.fill("#indicators", "C-E")
    page.evaluate("() => { document.getElementById('dataExploration').innerHTML = '<p>graphic</p>'; }")
    page.click('.tab-button[data-tab="upload"]')
    _send(page, IRIS)
    assert _asked(page) == (
        "The file iris.csv replaces penguins.csv and removes the selected columns (unless the new file "
        "has the same column names) and "
        "the graphics and tables of Data Exploration."
    )
    page.click("#replaceDialogKeep")
    assert page.input_value("#indicators") == "C-E"


def test_results_of_a_run_can_be_saved_before_the_new_file(session):
    page = session.page
    session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
    page.select_option("#simpleNModels", "Ridge")
    page.evaluate("() => document.getElementById('processForm').requestSubmit()")
    page.wait_for_function("() => runsOfPage.results", timeout=90000)
    page.click('.tab-button[data-tab="upload"]')
    _send(page, IRIS)
    assert _asked(page).endswith("has the same column names) and the model results.")
    with page.expect_download() as saved:
        page.click("#replaceDialogZip")
    assert saved.value.suggested_filename.endswith(".zip")
    # The save leaves the question open.
    page.click("#replaceDialogKeep")
    assert page.evaluate("() => runsOfPage.results && document.getElementById('NumericResultDiv').innerHTML.length") > 0
    assert len(session.uploads) == 1


def test_an_example_asks_too_and_fills_in_nothing_when_the_table_stays(session):
    page = session.page
    _start(page, IRIS)
    _year_as_category(page)
    page.click("#headerLogo")
    _example(page, "penguins")
    assert "The file penguins.csv replaces iris.csv" in _asked(page)
    page.click("#replaceDialogKeep")
    _kept(page)
    # The page of the table is open again, with its choice.
    page.wait_for_selector("#sheetBox tbody td")
    assert page.inner_text("#sheetName") == "iris.csv"
    assert page.locator(".sheet-type[data-column='2']").input_value() == "category"
    # A later file does not get the selections of the refused example.
    _send(page, os.path.join(EXAMPLES, "synthetic_regression.csv"))
    _asked(page)
    page.click("#replaceDialogReplace")
    _wait_for(page, "synthetic_regression.csv")
    assert page.input_value("#indicators") == ""
    assert not session.errors, session.errors


def test_one_example_after_another_has_no_question(session):
    page = session.page
    for key, name in [("penguins", "penguins.csv"), ("diabetes", "diabetes_example.csv"), ("penguins", "penguins.csv")]:
        _example(page, key)
        _wait_for(page, name)
        assert page.input_value("#indicators") != ""
        page.click('.tab-button[data-tab="model-preprocessing"]')
        page.wait_for_timeout(600)
        assert page.evaluate("() => workOnTheTable()") == []
        page.click("#headerLogo")
    assert len(session.uploads) == 3


def test_the_welcome_screen_keeps_the_table(session):
    page = session.page
    _start(page)
    _year_as_category(page)
    page.click("#headerLogo")
    page.click("#startModelingButton")
    page.wait_for_selector("#sheetBox tbody td")
    assert page.inner_text("#sheetName") == "penguins.csv"
    assert "penguins.csv" in page.inner_text("#narrativeDataBody")
    assert page.locator(".sheet-type[data-column='2']").input_value() == "category"


def _drop(page, selector, path):
    box = page.locator(selector).bounding_box()
    cdp = page.context.new_cdp_session(page)
    for kind in ("dragEnter", "dragOver", "drop"):
        cdp.send(
            "Input.dispatchDragEvent",
            {
                "type": kind,
                "x": box["x"] + 20,
                "y": box["y"] + box["height"] / 2,
                "data": {"items": [], "files": [path], "dragOperationsMask": 1},
            },
        )


def test_a_dropped_file_asks_and_a_drop_beside_the_field_does_nothing(session):
    page = session.page
    _start(page)
    _year_as_category(page)
    address = page.url
    _drop(page, "#sheetBox", IRIS)
    page.wait_for_timeout(500)
    assert page.url == address and len(page.context.pages) >= 1
    assert page.inner_text("#sheetName") == "penguins.csv"
    _drop(page, "#file", IRIS)
    page.wait_for_function("() => document.getElementById('file').value.endsWith('iris.csv')")
    page.click("#uploadForm button[type=submit]")
    assert "replaces penguins.csv" in _asked(page)
    page.click("#replaceDialogKeep")
    assert len(session.uploads) == 1

"""Download Results So Far in the left rail, and the same link on the guided page."""

import io
import os
import zipfile

import pytest

pytest.importorskip("playwright.sync_api")

from python_scripts.reporting.report import NOTE  # noqa: E402
from tests.integration.test_browser_advanced import EXAMPLES, Session, base_url, browser  # noqa: E402, F401
from tests.integration.test_browser_reported_model_and_tabs import (  # noqa: E402
    _download,
    _train,
    _wait_for_notice,
)
from tests.integration.test_browser_saving import BRIDGE  # noqa: E402

BUTTON = "#railResultsButton"


def _names(content: bytes) -> set[str]:
    return set(zipfile.ZipFile(io.BytesIO(content)).namelist())


def test_the_rail_downloads_the_results_so_far(browser, base_url):  # noqa: F811
    window = browser.new_context()
    try:
        first = Session(window, base_url, intercept=False)
        page = first.page
        assert not page.is_visible(BUTTON)
        first.upload_and_preprocess("diabetes.csv", "Numeric", "A-C", "D")
        assert page.is_visible(BUTTON) and NOTE in page.inner_text("#railResults")
        assert "model_performance.xlsx" not in _names(_download(page, BUTTON))

        _train(first, "Ridge")
        names = _names(_download(page, BUTTON))
        assert {"report.pdf", "report.tex", "model_performance.xlsx", "run_code.py"} <= names
        assert "predictions.csv" not in names
        page.evaluate("() => showTab('historic')")
        assert page.is_visible(BUTTON)

        # The Save dialog of the desktop application gets the same file.
        page.evaluate(BRIDGE)
        page.click(BUTTON)
        page.wait_for_function("() => window.saved.length === 1")
        source, name = page.evaluate("() => window.saved[0]")
        assert source == "results.zip" and name.startswith("digiterra_results_Ridge_") and name.endswith("UTC.zip")
        page.evaluate("() => { delete window.pywebview; }")

        # A page that shows the model of an earlier run gets a sentence and no file.
        _train(Session(window, base_url, intercept=False), "Lasso")
        page.bring_to_front()
        page.click(BUTTON)
        _wait_for_notice(page)
    finally:
        window.close()


def test_the_guided_page_downloads_the_results_so_far(browser, base_url):  # noqa: F811
    window = browser.new_context()
    try:
        page = window.new_page()
        page.goto(base_url + "/guided")
        page.set_input_files("#file", os.path.join(EXAMPLES, "iris.csv"))
        page.click("#uploadForm button[type=submit]")
        page.wait_for_function("() => document.getElementById('uploadStatus').textContent.includes('rows')")
        page.click("nav.steps button[data-step='3']")
        page.click("#runBtn")
        link = "#result a[href*='results.zip']"
        page.wait_for_selector(link, timeout=120000)
        assert NOTE in page.inner_text("#result")
        assert {"report.pdf", "report.tex", "model_performance.xlsx"} <= _names(_download(page, link))
        page.evaluate(BRIDGE)
        page.click(link)
        page.wait_for_function("() => window.saved.length === 1")
        assert page.evaluate("() => window.saved[0][0]") == "results.zip"
    finally:
        window.close()

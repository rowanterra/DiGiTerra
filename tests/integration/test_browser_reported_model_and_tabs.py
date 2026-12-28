"""The results page shows the reported model, and a run does not use the file of another tab."""

import os

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import EXAMPLES, Session, base_url, browser  # noqa: E402, F401
from tests.integration.test_browser_results_follow_the_run import _mode, _run  # noqa: E402

SHOWN = """(id) => [...document.getElementById(id).querySelectorAll('img.result-graphic')]
    .map(e => new URL(e.src).pathname.split('/').pop())"""
CHOICES = """(id) => [...document.getElementById(id).querySelectorAll('select[id*="VisualSelector"]')]
    .map(s => [...s.options].map(o => o.value))"""


def _choose_settings(page):
    page.select_option("#featureSelectionMethod", "SelectKBest", force=True)
    page.fill("#featureSelectionK", "2", force=True)
    page.select_option("#outlierMethod", "IQR", force=True)


@pytest.mark.parametrize("targets", ["K", "J-K"])
def test_the_page_shows_the_graphics_of_the_reported_model(browser, base_url, targets):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-H", targets)
        session.select_advanced("advancedNModels", "Ridge")
        _choose_settings(page)
        _run(page, "#advancedOptimizationSubmitButton", "AdvancedNumericResultDiv")
        panel = "AdvancedNumericResultDiv"
        assert page.evaluate(SHOWN, panel) == [
            "target_plot_pred_actual_1_advanced.png",
            "target_plot_residuals_1_advanced.png",
        ]
        for choices in page.evaluate(CHOICES, panel):
            assert not {"target_plot", "target_plot_pred_actual", "target_plot_residuals", "shap_summary"} & set(
                choices
            )
            assert ("shap_summary_advanced" in choices) == (targets == "K")
        page.wait_for_function(
            "(id) => [...document.getElementById(id).querySelectorAll('img.result-graphic')]"
            ".every(e => e.complete && e.naturalWidth > 0)",
            arg=panel,
        )
        if targets == "J-K":
            page.select_option("#advancedImageSelector", "2")
            assert page.evaluate(SHOWN, panel)[0] == "target_plot_pred_actual_2_advanced.png"
    finally:
        session.close()


def test_a_run_is_refused_after_another_tab_opened_a_file(browser, base_url):  # noqa: F811
    # Two tabs of one window share the cookies, so both have one session.
    window = browser.new_context()
    first = Session(window, base_url, intercept=False)
    try:
        first.upload_and_preprocess("diabetes.csv", "Numeric", "A-C", "D")
        second = window.new_page()
        second.goto(base_url + "/")
        second.set_input_files("#file", os.path.join(EXAMPLES, "iris.csv"))
        with second.expect_response(lambda r: r.url.endswith("/upload")) as up:
            second.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
        assert up.value.status == 200

        page = first.page
        _mode(page, "simple")
        page.select_option("#simpleNModels", "Ridge")
        with page.expect_response(lambda r: r.url.endswith("/process")) as run:
            page.click("#processButton", force=True)
        assert run.value.status == 409
        page.wait_for_function(
            "() => document.getElementById('errorDiv').textContent.includes('changed in another tab')"
        )
        assert page.evaluate("() => document.getElementById('processButton').disabled") is False

        # The file uploaded again in the first tab gives that tab its table back.
        first.upload_and_preprocess("diabetes.csv", "Numeric", "A-C", "D")
        page.select_option("#simpleNModels", "Ridge")
        _run(page, "#processButton", "NumericResultDiv")
    finally:
        window.close()

"""The results page shows the reported model, and a page gets no table or model of another tab."""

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


NOTICE = "() => { const e = document.getElementById('saveNotice'); return e && !e.hidden ? e.innerText : ''; }"
CHANGED = "The model of this session has changed"


def _train(session, model, targets="D"):
    page = session.page
    session.upload_and_preprocess("diabetes.csv", "Numeric", "A-C", targets)
    _mode(page, "simple")
    page.select_option("#simpleNModels", model)
    _run(page, "#processButton", "NumericResultDiv")


def _wait_for_notice(page):
    page.wait_for_function(f"() => {{ const f = {NOTICE}; return f().includes('{CHANGED}'); }}")
    page.click(".save-notice-close")


def _download(page, selector):
    with page.expect_download() as saved:
        page.click(selector)
    return open(saved.value.path(), "rb").read()


def test_a_page_gets_nothing_of_the_model_of_another_tab(browser, base_url):  # noqa: F811
    window = browser.new_context()
    try:
        first = Session(window, base_url, intercept=False)
        _train(first, "Ridge")
        page = first.page
        own = _download(page, "text=Performance XLSX")
        assert own[:2] == b"PK"

        second = Session(window, base_url, intercept=False)
        _train(second, "Lasso")

        # A graphic that is selected now, a result file, the model file and its dialog.
        page.select_option("#regressionVisualSelector", index=2)
        _wait_for_notice(page)
        for button in ("Performance XLSX", "Graphics PDF", "Model ZIP", "Share This Model"):
            page.click(f'#NumericResultDiv .export-button:has-text("{button}")')
            _wait_for_notice(page)
        assert page.evaluate("() => document.getElementById('sharePopup').style.display") != "flex"
        assert page.evaluate("() => location.pathname") == "/"
        assert "Ridge" in page.inner_text("#NumericResultDiv") or page.locator("#NumericResultDiv table").count()

        # Predict and What If on Inference.
        page.evaluate("() => showTab('historic')")
        page.set_input_files("#predictFile", os.path.join(EXAMPLES, "diabetes_new.csv"))
        with page.expect_response(lambda r: r.url.endswith("/predict")) as asked:
            page.evaluate("() => document.getElementById('predictFile').form.requestSubmit()")
        assert asked.value.status == 409
        page.wait_for_function(f"() => document.getElementById('predictionErrorDiv').innerText.includes('{CHANGED}')")
        page.evaluate("() => { document.getElementById('whatIfDetails').open = true; }")
        page.wait_for_function(f"() => document.getElementById('whatIfBody').innerText.includes('{CHANGED}')")
        assert page.locator(".what-if-slider").count() == 0

        # The other tab has its model, and so does this page after a reload.
        assert _download(second.page, "text=Performance XLSX")[:2] == b"PK"
        second.page.select_option("#regressionVisualSelector", index=2)
        second.page.wait_for_function(
            "() => { const e = document.getElementById('targetGraphic'); return e.complete && e.naturalWidth > 0; }"
        )
        assert second.page.evaluate(NOTICE) in ("", None)
        page.goto(base_url + "/")
        page.wait_for_load_state("networkidle")
        page.evaluate("() => showTab('historic')")
        page.set_input_files("#predictFile", os.path.join(EXAMPLES, "diabetes_new.csv"))
        with page.expect_response(lambda r: r.url.endswith("/predict")) as asked:
            page.evaluate("() => document.getElementById('predictFile').form.requestSubmit()")
        assert asked.value.status == 200, asked.value.text()
        assert first.errors == [] or all("graphic" in e for e in first.errors), first.errors
        assert second.errors == []
    finally:
        window.close()


def test_the_guided_page_gets_nothing_of_the_model_of_another_tab(browser, base_url):  # noqa: F811
    window = browser.new_context()
    try:
        page = window.new_page()
        page.goto(base_url + "/guided")
        page.set_input_files("#file", os.path.join(EXAMPLES, "iris.csv"))
        page.click("#uploadForm button[type=submit]")
        page.wait_for_function("() => document.getElementById('uploadStatus').textContent.includes('rows')")
        page.click("nav.steps button[data-step='3']")
        page.click("#runBtn")
        page.wait_for_selector("#result a[href*='export-bundle']", timeout=120000)
        link = "#result a[href*='export-bundle']"
        assert _download(page, link)[:2] == b"PK"

        _train(Session(window, base_url, intercept=False), "Ridge")
        page.bring_to_front()
        page.click(link)
        page.wait_for_function(f"() => document.getElementById('errors').textContent.includes('{CHANGED}')")
        assert page.evaluate("() => location.pathname") == "/guided"
        page.set_input_files("#predictFile", os.path.join(EXAMPLES, "iris.csv"))
        with page.expect_response(lambda r: r.url.endswith("/predict")) as asked:
            page.click("#predictBtn")
        assert asked.value.status == 409
        page.wait_for_function(
            f"() => document.getElementById('errors').textContent.includes('Prediction failed. {CHANGED}')"
        )
    finally:
        window.close()


def test_the_targets_of_the_feature_selection_are_a_choice_with_several_targets(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    hidden = "(id) => document.getElementById(id).classList.contains('hidden')"
    row, automl_row = "featureSelectionTargetsRow", "automlFeatureSelectionTargetsRow"
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-H", "J-K")
        session.select_advanced("advancedNModels", "Ridge")
        assert page.evaluate(hidden, row)
        page.select_option("#featureSelectionMethod", "SelectKBest", force=True)
        page.fill("#featureSelectionK", "2", force=True)
        assert not page.evaluate(hidden, row) and page.is_visible("#featureSelectionTargets")
        name = page.evaluate("() => window.uploadedColumnNames[9]")
        options = page.locator("#featureSelectionTargets option").all_text_contents()
        assert options == ["All targets equally", f"First target only ({name})"]
        page.select_option("#featureSelectionTargets", "first")
        _run(page, "#advancedOptimizationSubmitButton", "AdvancedNumericResultDiv")
        page.select_option("#advancedAdditionalTableToggle", "featureselection")
        assert f"First target only ({name})" in page.inner_text("#AdvancedNumericResultDiv")
        # AutoML has its own field, which Quick does not need.
        assert not page.evaluate(hidden, automl_row)
        page.select_option("#automlIntensity", "quick", force=True)
        assert page.evaluate(hidden, automl_row)
        assert page.evaluate("() => selectionTargetsChoice('automl')") == "all"
        # One target has no use for the choice.
        page.evaluate(
            "() => { const p = document.getElementById('predictors'); p.value = 'K';"
            " p.dispatchEvent(new Event('change', {bubbles: true})); }"
        )
        assert page.evaluate(hidden, row)
        assert page.evaluate("() => selectionTargetsChoice('advanced')") == "all"
    finally:
        session.close()

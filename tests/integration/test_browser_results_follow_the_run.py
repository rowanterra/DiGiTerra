"""Results on the page belong to the run whose files the server has.

Defect of 2026-12-22. The results of a run stayed in the panel of its mode after a run
in another mode. The pictures and file buttons of the older results then read the
files of the newest run. Both result panels also used the same element ids.
"""

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import Session, base_url, browser  # noqa: E402, F401

PANELS = "['NumericResultDiv', 'AdvancedNumericResultDiv', 'AutoMLNumericResultDiv']"
FILLED = "() => " + PANELS + ".filter(id => document.getElementById(id).innerHTML.trim() !== '')"


def _mode(page, mode):
    page.check(f"#{mode}Mode", force=True)
    page.evaluate("(m) => switchModelingMode(m)", mode)


def _run(page, button, panel):
    with page.expect_response(lambda r: r.url.endswith("/process"), timeout=120000):
        page.click(button, force=True)
    page.wait_for_function(
        "(id) => { const e = document.getElementById(id);"
        " return e.querySelector('img') && !e.classList.contains('hidden'); }",
        arg=panel,
        timeout=240000,
    )


def test_a_run_in_another_mode_replaces_the_results_of_the_earlier_mode(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        session.select_advanced("advancedNModels", "Ridge")
        _run(page, "#advancedOptimizationSubmitButton", "AdvancedNumericResultDiv")
        assert page.evaluate(FILLED) == ["AdvancedNumericResultDiv"]

        _mode(page, "simple")
        page.select_option("#simpleNModels", "Linear")
        _run(page, "#processButton", "NumericResultDiv")
        assert page.evaluate(FILLED) == ["NumericResultDiv"]
        ids = page.evaluate("() => [...document.querySelectorAll('[id]')].map(e => e.id)")
        assert sorted({i for i in ids if ids.count(i) > 1}) == []

        _mode(page, "advanced")
        assert session.visible("advancedResultsPlaceholder") == "visible"
    finally:
        session.close()


def test_a_failed_run_leaves_the_earlier_results_on_the_page(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        _mode(page, "simple")
        page.select_option("#simpleNModels", "Linear")
        _run(page, "#processButton", "NumericResultDiv")
        page.wait_for_selector("#NumericResultDiv .run-code-text", state="attached", timeout=30000)
        before = page.evaluate("() => document.getElementById('NumericResultDiv').innerText")
        code = page.evaluate("() => document.querySelector('.run-code-text').textContent")
        assert "LinearRegression(" in code

        page.route(
            "**/process",
            lambda route: route.fulfill(status=400, content_type="application/json", body='{"error": "refused"}'),
        )
        with page.expect_response(lambda r: r.url.endswith("/process")):
            page.click("#processButton", force=True)
        page.wait_for_timeout(1500)
        assert page.evaluate("() => document.getElementById('NumericResultDiv').innerText") == before
        assert session.visible("NumericResultDiv") == "visible"
        assert page.request.get(base_url + "/download/model_performance.xlsx").status == 200
        # The code on the page and the file of the code are those of the earlier run.
        assert page.evaluate("() => document.querySelector('.run-code-text').textContent") == code
        assert page.request.get(base_url + "/download/run_code.py").text().strip() == code.strip()
    finally:
        session.close()


@pytest.mark.parametrize(
    "file, task, features, target, models, model, panel",
    [
        ("diabetes.csv", "Numeric", "A-J", "K", "advancedNModels", "RANSAC", "AdvancedNumericResultDiv"),
        ("iris_clustering.csv", "Cluster", "A-D", "", "advancedClModels", "optics", "AdvancedClusterResultDiv"),
    ],
)
def test_a_model_with_an_infinite_setting_shows_its_results(  # noqa: PLR0913
    browser,  # noqa: F811
    base_url,  # noqa: F811
    file,
    task,
    features,
    target,
    models,
    model,
    panel,
):
    """max_skips of RANSAC and max_eps of OPTICS are infinite, and the page could not read that number."""
    session = Session(browser, base_url, intercept=False)
    try:
        session.upload_and_preprocess(file, task, features, target)
        session.select_advanced(models, model)
        _run(session.page, "#advancedOptimizationSubmitButton", panel)
        assert session.errors == []
    finally:
        session.close()

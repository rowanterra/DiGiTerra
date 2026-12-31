"""Results on the page belong to the run whose files the server has.

Defect of 2026-12-22. The results of a run stayed in the panel of its mode after a run
in another mode. The pictures and file buttons of the older results then read the
files of the newest run. Both result panels also used the same element ids.
"""

import os

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import EXAMPLES, Session, base_url, browser, send_file  # noqa: E402, F401

PANELS = "['NumericResultDiv', 'AdvancedNumericResultDiv', 'AutoMLNumericResultDiv']"
FILLED = "() => " + PANELS + ".filter(id => document.getElementById(id).innerHTML.trim() !== '')"


def _mode(page, mode):
    # A run scrolls to its progress. In a low window the choice is then under the page header,
    # where a click does not reach it, so the page scrolls back to it as a person does.
    page.evaluate("(m) => document.getElementById(m + 'Mode').scrollIntoView({ block: 'center' })", mode)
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


def test_a_new_file_clears_the_results_of_the_earlier_file(browser, base_url):  # noqa: F811
    """The scores and plots of diabetes.csv stood beside the name of iris.csv (2026-12-28)."""
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        session.select_advanced("advancedNModels", "Ridge")
        _run(page, "#advancedOptimizationSubmitButton", "AdvancedNumericResultDiv")
        assert page.evaluate(FILLED) == ["AdvancedNumericResultDiv"]
        page.evaluate("() => setActiveTab('processing')")
        page.set_input_files("#file", os.path.join(EXAMPLES, "iris.csv"))
        with page.expect_response(lambda r: r.url.endswith("/upload")):
            send_file(page)
        page.wait_for_function("() => uploadedFileName === 'iris.csv'")
        assert page.evaluate(FILLED) == []
        assert page.evaluate("() => runsOfPage.results") == ""
        # The model of the session stays for Inference.
        assert page.evaluate("() => runsOfPage.model") != ""
    finally:
        session.close()


def test_a_refused_value_in_a_hidden_field_does_not_stop_a_run(browser, base_url):  # noqa: F811
    """Run did nothing and said nothing, because the browser refused a field of another model (2026-12-28)."""
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        session.select_advanced("advancedNModels", "SGD")
        page.evaluate("() => { document.getElementById('SGDMaxIter').value = '-5'; }")
        session.select_advanced("advancedNModels", "Ridge")
        assert not page.is_visible("#SGDMaxIter")
        assert not page.evaluate("() => document.getElementById('SGDMaxIter').checkValidity()")
        _run(page, "#advancedOptimizationSubmitButton", "AdvancedNumericResultDiv")
    finally:
        session.close()


def test_a_refused_value_in_a_closed_region_is_shown(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        session.select_advanced("advancedNModels", "Ridge")
        sent = []
        page.on("request", lambda r: sent.append(r.url) if r.url.endswith("/process") else None)
        page.evaluate("""() => {
            const field = document.getElementById('advancedSigfig');
            field.max = '10'; field.value = '40';
            const region = document.createElement('details');
            region.id = 'closedForTheTest';
            field.parentElement.replaceChild(region, field);
            region.appendChild(field);
        }""")
        page.click("#advancedOptimizationSubmitButton", force=True)
        page.wait_for_function("() => document.getElementById('closedForTheTest').open")
        assert page.evaluate("() => document.activeElement.id") == "advancedSigfig"
        assert sent == []
    finally:
        session.close()


def test_the_cross_validation_table_shows_a_score_of_zero(browser, base_url, tmp_path):  # noqa: F811
    """A Std of 0 was an empty cell, and the scores had the names of the code (2026-12-28)."""
    table = tmp_path / "two_classes.csv"
    rows = [f"{i % 5},{'low' if i % 2 else 'high'},{(i % 2) * 100 + i % 7}" for i in range(80)]
    table.write_text("a,kind,b\n" + "\n".join(rows) + "\n")
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess(str(table), "Classifier", "A,C", "B")
        session.select_advanced("advancedClassModels", "Logistic_classifier")
        page.evaluate(
            "() => { document.getElementById('advancedCrossValidationType').value = 'StratifiedKFold';"
            " document.getElementById('advancedCrossValidationFolds').value = '4'; }"
        )
        # The plots of a classification wait for a selection, so the table itself is the sign of the end.
        page.click("#advancedOptimizationSubmitButton", force=True)
        page.wait_for_function(
            "() => document.getElementById('AdvancedClassifierResultDiv').textContent.includes('Precision (weighted)')",
            timeout=240000,
        )
        page.select_option("#AdvancedClassifierResultDiv select:has(option[value=crossvalidation])", "crossvalidation")
        cells = page.evaluate(
            "() => { const table = [...document.querySelectorAll('#AdvancedClassifierResultDiv table')]"
            ".find(t => [...t.querySelectorAll('th')].map(h => h.textContent).join() === 'Metric,Mean,Std');"
            " return [...table.querySelectorAll('tr')].slice(1)"
            ".map(r => [...r.querySelectorAll('td')].map(c => c.textContent)); }"
        )
        assert ["Accuracy", "1.000", "0.000"] in cells
        assert ["Precision (weighted)", "1.000", "0.000"] in cells
        assert all(cell.strip() for row in cells for cell in row)
    finally:
        session.close()


def test_the_hyperparameter_table_names_the_model_of_each_target(browser, base_url):  # noqa: F811
    """The cell "estimator" was empty, because the page read the text <sklearn...SVR> as HTML (2026-12-28)."""
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-D", "J,K")
        session.select_advanced("advancedNModels", "SVM")
        _run(page, "#advancedOptimizationSubmitButton", "AdvancedNumericResultDiv")
        page.select_option("#AdvancedNumericResultDiv select:has(option[value=hyperparameters])", "hyperparameters")
        cells = dict(
            page.evaluate(
                "() => [...document.querySelectorAll('#AdvancedNumericResultDiv .model-stats-table tr')]"
                ".map(row => [row.cells[0].textContent, row.cells[1].textContent])"
            )
        )
        assert cells["estimator"] == "SVR"
        assert "" not in cells.values()
        row = page.evaluate("() => hyperparameterRowHtml(['a<b', {x: '<i>'}])")
        assert row == "<tr><td>a&lt;b</td><td>{&quot;x&quot;:&quot;&lt;i&gt;&quot;}</td></tr>"
    finally:
        session.close()


def test_the_hyperparameter_table_shows_all_features_as_one_point_zero(browser, base_url):  # noqa: F811
    """JavaScript writes 1.0 as 1, which reads as one feature. The other settings keep their form."""
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        _mode(page, "simple")
        page.select_option("#simpleNModels", "RF")
        _run(page, "#processButton", "NumericResultDiv")
        rows = page.evaluate(
            "() => Object.fromEntries([...document.querySelectorAll('#NumericResultDiv tr')]"
            ".filter(r => r.cells.length === 2).map(r => [r.cells[0].textContent, r.cells[1].textContent]))"
        )
        assert rows["max_features"] == "1.0" and rows["min_samples_leaf"] == "1"
    finally:
        session.close()

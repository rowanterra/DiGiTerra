"""The settings on the page belong to the selected model, the file on the page and the mode of the run."""

import os

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import EXAMPLES, base_url, browser, session  # noqa: E402, F401


def _change(page, field, value):
    page.evaluate(
        """([id, value]) => { const e = document.getElementById(id); e.value = value;
        e.dispatchEvent(new Event('change', { bubbles: true })); }""",
        [field, value],
    )


def test_another_task_shows_no_settings_of_the_earlier_model(session):  # noqa: F811
    session.upload_and_preprocess("iris.csv", "Numeric", "A-C", "D")
    session.select_advanced("advancedNModels", "TheilSen")
    assert session.visible("advancedTheilSenFields") == "visible"
    _change(session.page, "outputType1", "Classifier")
    session.select_advanced("advancedClassModels", "KNeighbors_classifier")
    assert session.visible("advancedKNeighbors_classifierFields") == "visible"
    assert session.visible("advancedTheilSenFields").startswith("hidden")
    _change(session.page, "outputType1", "Numeric")
    assert session.visible("advancedTheilSenFields") == "visible"


def test_each_form_keeps_the_settings_of_its_own_model(session):  # noqa: F811
    page = session.page
    session.upload_and_preprocess("iris.csv", "Numeric", "A-C", "D")
    page.check("#simpleMode", force=True)
    page.select_option("#simpleNModels", "Ridge")
    session.select_advanced("advancedNModels", "Polynomial")
    assert session.visible("advancedDegree_specificity") == "visible"
    page.check("#simpleMode", force=True)
    assert session.visible("RidgeAlpha") == "visible"


def test_an_automl_run_takes_no_value_from_the_other_forms(session):  # noqa: F811
    page = session.page
    session.upload_and_preprocess("iris.csv", "Numeric", "A-C", "D")
    session.select_advanced("advancedNModels", "Ridge")
    page.fill("#advancedRidgeAlpha", "77")
    _change(page, "advancedCrossValidationType", "RepeatedKFold")
    page.check("#automlMode", force=True)
    page.select_option("#automlNModels", "Ridge")
    assert "inside the search" in page.inner_text("#automlDisplayCrossValidation")
    page.click("#automlSubmitButton", force=True)
    page.wait_for_selector("text=intercepted by test")
    sent = session.payloads[-1]
    assert sent["models"] == "Ridge" and sent["hyperparameters"] == {} and sent["nonreq"] is False
    assert sent["crossValidationType"] == "None"
    # The server refused the run at once, so the button can be used again.
    page.wait_for_function("() => !document.getElementById('automlSubmitButton').disabled", timeout=5000)
    assert page.inner_text("#automlSubmitButton") == "Run AutoML"
    assert session.visible("stopAutomlButton") != "visible"


def test_a_file_with_other_columns_empties_the_column_letters(session):  # noqa: F811
    page = session.page
    session.upload_and_preprocess("penguins.csv", "Classifier", "B-F", "A")
    fields = ["indicators", "predictors", "transformerColumn", "groupSplitColumn", "advancedSplitColumn"]
    _change(page, "groupSplitColumn", "B")
    _change(page, "advancedSplitColumn", "B")
    assert all(page.input_value("#" + field) for field in fields)

    def upload(name):
        page.set_input_files("#file", os.path.join(EXAMPLES, name))
        with page.expect_response(lambda r: r.url.endswith("/upload")):
            page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
        page.wait_for_timeout(500)

    upload("penguins.csv")
    assert all(page.input_value("#" + field) for field in fields[:2] + fields[3:])
    upload("iris.csv")
    assert not any(page.input_value("#" + field) for field in fields)

"""Model Preprocessing keeps the settings of the last visit, and its sentences state the settings.

Two defects of 2026-12-22. The default for blanks covered all columns of the file,
so rows with a blank in a column that the model does not use were removed while the
page counted the selected columns. A second visit to the page set the defaults again.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import EXAMPLES, Session, base_url, browser, send_file  # noqa: E402, F401


def _file(tmp_path):
    frame = pd.read_csv(f"{EXAMPLES}/diabetes.csv")
    rng = np.random.default_rng(5)
    frame.loc[rng.choice(len(frame), 120, replace=False), frame.columns[2]] = np.nan
    frame["site"] = np.where(np.arange(len(frame)) % 2 == 0, "north", "south")
    frame["notes"] = np.nan
    frame.loc[rng.choice(len(frame), 90, replace=False), "notes"] = 1.0
    path = tmp_path / "blanks.csv"
    frame.to_csv(path, index=False)
    return path, frame


def _open_preprocess(page, path):
    page.evaluate("() => { const b = document.getElementById('startModelingButton'); if (b) b.click(); }")
    page.set_input_files("#file", str(path))
    with page.expect_response(lambda r: r.url.endswith("/upload")) as up:
        send_file(page)
    assert up.value.status == 200
    page.wait_for_timeout(500)
    page.evaluate("() => { if (window.moveToModelPreprocess) moveToModelPreprocess(); }")
    page.select_option("#outputType1", "Numeric")
    page.fill("#indicators", "A-J")
    page.dispatch_event("#indicators", "change")
    page.fill("#predictors", "K")
    page.dispatch_event("#predictors", "change")
    page.wait_for_selector("#blankRowsSentence")
    page.wait_for_timeout(500)


def _set(page, element_id, value):
    """Set a control as a person does. The control can be inside a closed panel."""
    page.evaluate(
        """([id, value]) => { const el = document.getElementById(id); el.value = value;
        el.dispatchEvent(new Event('input', {bubbles: true}));
        el.dispatchEvent(new Event('change', {bubbles: true})); }""",
        [element_id, value],
    )


def _values(page):
    return page.evaluate(
        """() => ({
            scope: document.getElementById('dropMissing').value,
            strategy: document.getElementById('imputeStrategy').value,
            stratify: document.getElementById('scalingYesNo').value,
            column: document.getElementById('specificVariableSelect').value,
            sentence: document.getElementById('blankRowsSentence').textContent.trim(),
            label: document.getElementById('missScopeAll').parentElement.textContent.trim(),
        })"""
    )


def test_the_default_for_blanks_covers_the_selected_columns_and_a_second_visit_keeps_the_settings(
    browser,  # noqa: F811
    base_url,  # noqa: F811
    tmp_path,
):
    path, _frame = _file(tmp_path)
    session = Session(browser, base_url)
    try:
        page = session.page
        _open_preprocess(page, path)
        first = _values(page)
        # 120 rows have a blank in a selected column. 352 rows have a blank in the column "notes".
        assert first["sentence"].startswith("120 rows have a blank, and DiGiTerra will remove these rows.")
        assert first["scope"] == "indicatorAndTarget"
        assert first["label"] == "All columns of the file"

        _set(page, "imputeStrategy", "median")
        _set(page, "scalingYesNo", "Yes")
        _set(page, "specificVariableSelect", "L")
        chosen = _values(page)
        assert chosen["sentence"].startswith(
            "120 rows have a blank, and DiGiTerra will fill each blank with the column median."
        )

        with page.expect_response(lambda r: r.url.endswith("/preprocess")) as pre:
            page.click("#narrativeNext")
        assert pre.value.status == 200, pre.value.text()[:300]
        page.wait_for_timeout(500)

        # The second visit, with no change.
        page.evaluate("() => { if (window.moveToModelPreprocess) moveToModelPreprocess(); }")
        page.wait_for_timeout(1500)
        second = _values(page)
        assert second["strategy"] == "median"
        assert second["stratify"] == "Yes"
        assert second["column"] == "L"
        assert second["scope"] == chosen["scope"]
        assert second["sentence"] == chosen["sentence"]
        assert session.errors == []
    finally:
        session.close()


def test_new_columns_set_the_defaults_again(browser, base_url, tmp_path):  # noqa: F811
    path, _frame = _file(tmp_path)
    session = Session(browser, base_url)
    try:
        page = session.page
        _open_preprocess(page, path)
        _set(page, "imputeStrategy", "median")
        page.fill("#indicators", "A-I")
        page.dispatch_event("#indicators", "change")
        page.wait_for_timeout(1500)
        assert _values(page)["strategy"] == "none"
    finally:
        session.close()


def test_the_lasso_alpha_typed_in_advanced_mode_is_the_alpha_of_the_fitted_model(browser, base_url):  # noqa: F811
    """The page read the Simple field in both modes, so 2 typed in Advanced mode sent 1."""
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        session.select_advanced("advancedNModels", "Lasso")
        page.fill("#advancedLassoAlpha", "2")
        with page.expect_request(lambda r: r.url.endswith("/process") and r.method == "POST") as sent:
            page.click("#advancedOptimizationSubmitButton", force=True)
        assert sent.value.post_data_json["hyperparameters"]["alpha"] == 2
        cell = "() => [...document.querySelectorAll('.model-stats-table td, .hyperparameterstable td')]"
        try:
            page.wait_for_function(cell + ".some(td => td.textContent.trim() === 'alpha')", timeout=120000)
        except Exception:
            raise AssertionError(page.evaluate("() => document.body.innerText.slice(-1500)")) from None
        shown = page.evaluate(
            cell + ".find(td => td.textContent.trim() === 'alpha').nextElementSibling.textContent.trim()"
        )
        assert float(shown) == 2.0
        names = page.evaluate(cell + ".filter(td => !td.previousElementSibling).map(td => td.textContent.trim())")
        # The table lists parameters of the fitted model, not the names of form fields.
        assert not [n for n in names if n.startswith(("Lasso", "Ridge", "SVM", "Class_"))]
    finally:
        session.close()


def test_the_elastic_net_fields_of_advanced_mode_are_the_settings_of_the_fitted_model(browser, base_url):  # noqa: F811
    """Advanced mode showed no field for Elastic Net, and a run sent the values of the Simple form."""
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        # A value in the Simple form is not the value of an Advanced run.
        page.evaluate("() => { document.getElementById('ENAlpha').value = '7'; }")
        session.select_advanced("advancedNModels", "ElasticNet")
        assert session.visible("advancedENAlpha") == "visible" and session.visible("advancedL1_ratio") == "visible"
        page.fill("#advancedENAlpha", "0.25")
        page.fill("#advancedL1_ratio", "0.8")
        with page.expect_request(lambda r: r.url.endswith("/process") and r.method == "POST") as sent:
            page.click("#advancedOptimizationSubmitButton", force=True)
        sent_settings = sent.value.post_data_json["hyperparameters"]
        assert sent_settings["alpha"] == 0.25 and sent_settings["l1_ratio"] == 0.8
        cell = "() => [...document.querySelectorAll('.model-stats-table td, .hyperparameterstable td')]"
        page.wait_for_function(cell + ".some(td => td.textContent.trim() === 'l1_ratio')", timeout=120000)
        for name, value in (("alpha", 0.25), ("l1_ratio", 0.8)):
            shown = page.evaluate(
                cell + f".find(td => td.textContent.trim() === '{name}').nextElementSibling.textContent.trim()"
            )
            assert float(shown) == value
        # Another model hides the fields.
        page.select_option("#advancedNModels", "Lasso")
        page.wait_for_timeout(200)
        assert session.visible("advancedENAlpha") != "visible"
    finally:
        session.close()


def test_the_page_has_no_field_for_a_setting_that_the_estimator_does_not_have(browser, base_url):  # noqa: F811
    session = Session(browser, base_url)
    try:
        gone = session.page.evaluate(
            """() => ['RidgeNormalize', 'advancedRidgeNormalize', 'Class_LogisticMultiClass',
            'advancedClass_LogisticMultiClass', 'PassiveAggressiveNJobs', 'SVMprobability', 'advancedSVMprobability',
            'SVMBreakTies', 'advancedSVMBreakTies', 'SVMClassWeight', 'advancedSVMClassWeight',
            'SVMdecisionFunctionShape', 'advancedSVMdecisionFunctionShape']
            .filter(id => document.getElementById(id))"""
        )
        assert gone == []
    finally:
        session.close()


def test_a_corrected_file_with_the_same_columns_sets_the_defaults_again(browser, base_url, tmp_path):  # noqa: F811
    """The settings of the first file stayed, because the column names and the task were the same."""
    path, frame = _file(tmp_path)
    corrected = frame.copy()
    column = corrected.columns[2]
    blank = corrected.index[corrected[column].isna()]
    corrected.loc[blank[30:], column] = 0.01
    second_path = tmp_path / "corrected.csv"
    corrected.to_csv(second_path, index=False)
    session = Session(browser, base_url)
    try:
        page = session.page
        _open_preprocess(page, path)
        _set(page, "imputeStrategy", "median")
        _set(page, "scalingYesNo", "Yes")
        assert _values(page)["sentence"].startswith("120 rows have a blank, and DiGiTerra will fill each blank")

        page.evaluate("() => { if (window.moveToUpload) moveToUpload(); }")
        _open_preprocess(page, second_path)
        after = _values(page)
        assert after["sentence"].startswith("30 rows have a blank, and DiGiTerra will remove these rows.")
        assert after["strategy"] == "none"
        assert after["scope"] == "indicatorAndTarget"
        assert page.evaluate("() => document.getElementById('imputeStrategy').disabled") is False
    finally:
        session.close()


def test_a_ridge_alpha_of_one_half_is_accepted_and_is_the_alpha_of_the_fitted_model(browser, base_url):  # noqa: F811
    """The field had no step, so the browser refused 0.5 and the form did not send."""
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        session.select_advanced("advancedNModels", "Ridge")
        page.fill("#advancedRidgeAlpha", "0.5")
        for field in ("advancedRidgeAlpha", "RidgeAlpha", "LassoAlpha", "advancedLassoAlpha", "ENAlpha", "eta0"):
            valid = page.evaluate(
                "(id) => { const e = document.getElementById(id); e.value = '0.37'; return e.checkValidity(); }", field
            )
            assert valid, field
        page.fill("#advancedRidgeAlpha", "0.5")
        with page.expect_request(lambda r: r.url.endswith("/process") and r.method == "POST") as sent:
            page.click("#advancedOptimizationSubmitButton")
        assert sent.value.post_data_json["hyperparameters"]["alpha"] == 0.5
        cell = "() => [...document.querySelectorAll('.model-stats-table td, .hyperparameterstable td')]"
        page.wait_for_function(cell + ".some(td => td.textContent.trim() === 'alpha')", timeout=120000)
        shown = page.evaluate(
            cell + ".find(td => td.textContent.trim() === 'alpha').nextElementSibling.textContent.trim()"
        )
        assert float(shown) == 0.5
    finally:
        session.close()


def test_the_action_comes_before_the_columns_and_the_starting_settings_are_sent(browser, base_url, tmp_path):  # noqa: F811
    path, _frame = _file(tmp_path)
    session = Session(browser, base_url)
    try:
        page = session.page
        _open_preprocess(page, path)
        page.click("#preprocessFindings .preprocess-change")
        page.wait_for_selector("#imputeStrategy", state="visible")
        # Zeros are kept at the start, so the page does not ask for their columns.
        assert not page.locator("#zeroScopeInd").is_visible()
        page.select_option("#zeroHandle", "drop")
        for action, columns in (("imputeStrategy", "missScopeInd"), ("zeroHandle", "zeroScopeInd")):
            above, below = (page.locator(f"#{name}").bounding_box()["y"] for name in (action, columns))
            assert above < below
        assert page.evaluate("() => document.getElementById('drop0').value") == "indicator"
        page.select_option("#zeroHandle", "none")
        assert not page.locator("#zeroScopeInd").is_visible()
        page.click("#narrativeNext")
        page.wait_for_selector("#processButton", state="visible")
        page.select_option("#simpleNModels", "Ridge")
        with page.expect_request(lambda r: r.url.endswith("/process") and r.method == "POST") as sent:
            page.click("#processButton")
        body = sent.value.post_data_json
        names = ("dropMissing", "imputeStrategy", "dropZero", "zeroHandle")
        assert [body[name] for name in names] == ["indicatorAndTarget", "none", "none", "none"]
        assert session.errors == []
    finally:
        session.close()

"""The Advanced model lists show the boosting add-on only when LightGBM and CatBoost are installed."""

import pytest

pytest.importorskip("playwright.sync_api")

from python_scripts.models.addon_boosting import installed_addon_models  # noqa: E402
from tests.integration.test_browser_advanced import Session, base_url, browser  # noqa: E402, F401
from tests.integration.test_browser_results_follow_the_run import _mode, _run  # noqa: E402

GROUP = (
    "(id) => { const g = document.querySelector('#' + id + ' optgroup[data-addon=\"boosting\"]');"
    " return g ? [g.label, ...[...g.querySelectorAll('option')].map(o => o.value)] : null; }"
)


def test_the_lists_have_the_add_on_group_only_with_the_libraries(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        _mode(page, "advanced")
        page.wait_for_load_state("networkidle")
        installed = set(installed_addon_models())
        for select, names in (
            ("advancedNModels", ["LightGBM", "CatBoost"]),
            ("advancedClassModels", ["LightGBM_classifier", "CatBoost_classifier"]),
        ):
            expected = [name for name in names if name in installed]
            group = page.evaluate(GROUP, select)
            if expected:
                assert group == ["Boosting Add-on", *expected]
            else:
                assert group is None
        assert session.errors == []
    finally:
        session.close()


@pytest.mark.skipif("LightGBM" not in installed_addon_models(), reason="LightGBM is not installed")
def test_a_lightgbm_run_from_the_advanced_page_draws_its_fields_and_a_result(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        _mode(page, "advanced")
        page.wait_for_load_state("networkidle")
        session.select_advanced("advancedNModels", "LightGBM")
        page.wait_for_selector("#advancedEstimator_num_leaves", state="attached", timeout=20000)
        _run(page, "#advancedOptimizationSubmitButton", "AdvancedNumericResultDiv")
        text = page.evaluate("() => document.getElementById('AdvancedNumericResultDiv').innerText")
        assert "on the test set, and the model scores" in text
        # The sentence with both scores is in the closed list of data warnings.
        assert "Data warnings (1)" in text and "test R²" not in text
        assert "test R²" in page.text_content("#AdvancedNumericResultDiv")
        run = page.evaluate(
            "() => document.querySelector('#AdvancedNumericResultDiv .run-history tbody tr').cells[1].textContent"
        )
        assert "LightGBM" in run
        assert session.errors == []
    finally:
        session.close()

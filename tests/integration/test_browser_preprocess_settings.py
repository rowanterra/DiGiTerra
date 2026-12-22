"""Model Preprocessing keeps the settings of the last visit, and its sentences state the settings.

Two defects of 2026-12-22. The default for blanks covered all columns of the file,
so rows with a blank in a column that the model does not use were removed while the
page counted the selected columns. A second visit to the page set the defaults again.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import EXAMPLES, Session, base_url, browser  # noqa: E402, F401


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
        page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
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
        assert first["sentence"].startswith("120 rows have a blank. DiGiTerra will remove the rows.")
        assert first["scope"] == "indicatorAndTarget"
        assert first["label"] == "All columns of the file"

        _set(page, "imputeStrategy", "median")
        _set(page, "scalingYesNo", "Yes")
        _set(page, "specificVariableSelect", "L")
        chosen = _values(page)
        assert chosen["sentence"].startswith(
            "120 rows have a blank. DiGiTerra will fill each blank with the column median."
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

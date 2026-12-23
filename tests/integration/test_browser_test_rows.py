"""The results page states the score ranges and lists the test rows with the largest errors."""

import os

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import Session, base_url, browser  # noqa: E402, F401
from tests.integration.test_browser_results_follow_the_run import _mode, _run  # noqa: E402


def test_a_regression_result_shows_the_ranges_the_largest_errors_and_the_file(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        _mode(page, "simple")
        page.select_option("#simpleNModels", "Ridge")
        _run(page, "#processButton", "NumericResultDiv")
        text = page.evaluate("() => document.querySelector('#NumericResultDiv .run-summary').innerText")
        assert "Score ranges" in text
        assert "resamples of the 89 test rows" in text
        assert "R² " in text and " to " in text
        rows = page.evaluate(
            "() => [...document.querySelectorAll('#NumericResultDiv .run-rows__table tbody tr')]"
            ".map(r => [...r.cells].map(c => c.textContent))"
        )
        assert len(rows) == 10
        errors = [abs(float(r[3])) for r in rows]
        assert errors == sorted(errors, reverse=True)
        # The table is closed until the summary is selected.
        assert page.evaluate("() => document.querySelector('#NumericResultDiv .run-rows details').open") is False
        link = page.evaluate("() => document.querySelector('#NumericResultDiv .run-rows__file a').getAttribute('href')")
        answer = page.request.get(base_url + link)
        assert answer.status == 200
        lines = answer.text().strip().splitlines()
        assert lines[0] == "File row,Measured target,Predicted target,Error target"
        assert len(lines) == 90
        shot = os.environ.get("DIGITERRA_SCREENSHOT_DIR")
        if shot:
            page.evaluate("() => { document.querySelector('#NumericResultDiv .run-rows details').open = true; }")
            page.locator("#NumericResultDiv .run-notes").screenshot(path=os.path.join(shot, "test_rows_regression.png"))
        assert session.errors == []
    finally:
        session.close()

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
            "() => [...document.querySelectorAll('#NumericResultDiv .run-rows:not(.run-history) tbody tr')]"
            ".map(r => [...r.cells].map(c => c.textContent))"
        )
        assert len(rows) == 10
        assert any(r[3].startswith("−") for r in rows) and not any("-" in cell for r in rows for cell in r[1:])
        errors = [abs(float(r[3].replace("−", "-"))) for r in rows]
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


def test_the_runs_of_the_session_are_listed_and_the_list_can_be_cleared(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        _mode(page, "simple")
        for count, model in enumerate(("Ridge", "Linear"), start=1):
            page.select_option("#simpleNModels", model)
            _run(page, "#processButton", "NumericResultDiv")
            # The result of the earlier run stays on the page until the new result arrives.
            page.wait_for_function(
                "(n) => document.querySelectorAll('#NumericResultDiv .run-history tbody tr').length === n",
                arg=count,
                timeout=240000,
            )
        rows = page.evaluate(
            "() => [...document.querySelectorAll('#NumericResultDiv .run-history tbody tr')]"
            ".map(r => [...r.cells].map(c => c.textContent))"
        )
        assert [r[0] for r in rows] == ["2", "1"]
        assert [r[1] for r in rows] == ["Linear (Simple)", "Ridge (Simple)"]
        assert rows[0][3].startswith("R² ") and " to " in rows[0][4]
        settings = page.evaluate("() => document.querySelector('.run-history tbody td:last-child').textContent")
        assert settings.startswith("10 features; 353 training and 89 test rows")
        assert page.evaluate("() => document.querySelectorAll('.run-history').length") == 1
        shot = os.environ.get("DIGITERRA_SCREENSHOT_DIR")
        if shot:
            page.evaluate("() => { document.querySelector('#NumericResultDiv .run-history details').open = true; }")
            page.locator("#NumericResultDiv .run-history").screenshot(path=os.path.join(shot, "run_history.png"))
        assert page.request.get(base_url + "/download/run_history.csv").status == 200
        page.evaluate("() => { document.querySelector('#NumericResultDiv .run-history details').open = true; }")
        with page.expect_response(lambda r: r.url.endswith("/run-history/clear")):
            page.click(".run-history__clear")
        page.wait_for_function("() => document.querySelectorAll('.run-history').length === 0")
        assert page.request.get(base_url + "/download/run_history.csv").status == 404
        assert session.errors == []
    finally:
        session.close()


def test_a_letter_in_scores_by_group_column_gives_the_table_of_group_scores(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        # The field is in the Train/Test Split panel of Model Preprocessing, behind its change link.
        page.evaluate("() => { document.getElementById('scoreByColumn').value = 'b'; }")
        _mode(page, "simple")
        page.select_option("#simpleNModels", "Ridge")
        _run(page, "#processButton", "NumericResultDiv")
        first = "[...document.querySelectorAll('#NumericResultDiv .run-rows')][0]"
        assert page.evaluate(f"() => {first}.querySelector('summary').textContent") == "Test scores by sex (2 values)"
        head = page.evaluate(f"() => [...{first}.querySelectorAll('th')].map(c => c.textContent)")
        assert head == ["sex", "Test rows", "R²", "RMSE", "MAE"]
        rows = page.evaluate(
            f"() => [...{first}.querySelectorAll('tbody tr')].map(r => [...r.cells].map(c => c.textContent))"
        )
        assert len(rows) == 2 and sum(int(r[1]) for r in rows) == 89
        shot = os.environ.get("DIGITERRA_SCREENSHOT_DIR")
        if shot:
            page.evaluate(f"() => {{ {first}.querySelector('details').open = true; }}")
            page.locator("#NumericResultDiv .run-notes").screenshot(path=os.path.join(shot, "by_group.png"))
        assert session.errors == []
    finally:
        session.close()


def test_the_learning_curve_field_draws_the_figure_on_the_results_page(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        # The field sits behind the "change" link of the split, so the test sets the value directly.
        page.evaluate("() => { document.getElementById('learningCurve').checked = true; }")
        _mode(page, "simple")
        page.select_option("#simpleNModels", "Ridge")
        with page.expect_request(lambda r: r.url.endswith("/process")) as sent:
            _run(page, "#processButton", "NumericResultDiv")
        assert sent.value.post_data_json["learningCurve"] is True
        summary = page.evaluate("() => document.querySelector('#NumericResultDiv .run-summary').innerText")
        assert "Learning curve" in summary
        # 353 training rows of the run, and four of five folds of them at the largest size.
        assert "With 282 training rows the cross-validated R² is" in summary
        rows = page.evaluate(
            "() => [...document.querySelectorAll('#NumericResultDiv .learning-curve tbody tr')]"
            ".map(r => [...r.cells].map(c => c.textContent))"
        )
        assert [r[0] for r in rows] == ["56", "112", "169", "225", "282"]
        page.evaluate("() => { document.querySelector('#NumericResultDiv .learning-curve details').open = true; }")
        page.wait_for_function(
            "() => { const i = document.querySelector('#NumericResultDiv .learning-curve__figure');"
            " return i && i.complete && i.naturalWidth > 300; }",
            timeout=30000,
        )
        shot = os.environ.get("DIGITERRA_SCREENSHOT_DIR")
        if shot:
            page.locator("#NumericResultDiv .learning-curve").screenshot(path=os.path.join(shot, "learning_curve.png"))
        assert session.errors == []
    finally:
        session.close()

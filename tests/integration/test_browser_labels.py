"""Browser test: the tools for advanced users are in one closed group, and short labels stay on one line."""

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import Session, base_url, browser  # noqa: E402, F401

SMALL_TABLE = "day,flow\n" + "\n".join(f"2026-01-{d:02d},{d % 7 + d / 10}" for d in range(1, 29))

LINES = """(selector) => [...document.querySelectorAll(selector)].filter((e) => e.offsetParent).map((e) => {
    const range = document.createRange();
    range.selectNodeContents(e);
    const boxes = [...range.getClientRects()].filter((b) => b.width > 2 && b.height > 8);
    const tops = boxes.map((b) => b.top);
    return [e.textContent.trim(), Math.max(...tops) - Math.min(...tops) < 8 ? 1 : 2];
})"""


@pytest.fixture()
def session(browser, base_url):  # noqa: F811
    opened = Session(browser, base_url, intercept=False)
    yield opened
    opened.close()


def _upload(page, path):
    page.evaluate("() => { const b = document.getElementById('startModelingButton'); if (b) b.click(); }")
    page.set_input_files("#file", str(path))
    with page.expect_response(lambda r: r.url.endswith("/upload")):
        page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
    page.wait_for_timeout(500)


def _group_is_open(page):
    return page.evaluate("() => document.getElementById('advancedToolsDetails').open")


def test_the_group_for_advanced_users_is_last_and_opens_when_a_tool_is_used(session, tmp_path):
    path = tmp_path / "flow.csv"
    path.write_text(SMALL_TABLE + "\n", encoding="utf-8")
    page = session.page
    _upload(page, path)
    assert _group_is_open(page) is False
    assert page.inner_text("#advancedToolsDetails > summary").strip() == "For advanced users"
    assert page.evaluate(
        """() => { const group = document.getElementById('advancedToolsDetails');
        return group.contains(document.getElementById('joinDetails'))
            && group.contains(document.getElementById('pastValuesDetails'))
            && !group.parentElement.querySelector('#advancedToolsDetails ~ *'); }"""
    )
    # A tool that is in use is never behind a closed line.
    with page.expect_response(lambda r: r.url.endswith("/past-values")) as answer:
        page.evaluate(
            """() => {
                document.getElementById('pastTimeColumn').value = 'A';
                document.getElementById('pastColumns').value = 'B';
                document.getElementById('pastStepsBack').value = '1';
                document.getElementById('pastValuesForm').requestSubmit();
            }"""
        )
    assert answer.value.status == 200, answer.value.text()
    page.wait_for_function("() => document.getElementById('advancedToolsDetails').open")
    assert session.errors == []


def test_the_labels_of_the_split_and_a_parenthesis_stay_on_one_line(session, tmp_path):
    path = tmp_path / "flow.csv"
    path.write_text(SMALL_TABLE + "\n", encoding="utf-8")
    page = session.page
    page.set_viewport_size({"width": 1366, "height": 768})
    _upload(page, path)
    page.evaluate("() => { moveToModelPreprocess(); }")
    page.evaluate(
        """() => { let e = document.getElementById('preprocessSplit');
        for (; e; e = e.parentElement) e.classList.remove('hidden'); }"""
    )
    labels = dict(page.evaluate(LINES, "#preprocessSplit .scaling-container > label"))
    assert labels["Scores by Group Column (optional)"] == 1
    assert labels["Plot the curve"] == 1
    assert set(labels.values()) == {1}, labels
    # A heading that the page adds later gets the same rule. The table is too narrow for the heading.
    page.evaluate(
        """() => { const box = document.createElement('div');
        box.innerHTML = '<table id="narrow" style="width:90px"><tr>'
            + '<th>Validation R² (mean of 5 folds)</th>'
            + '</tr></table>';
        document.body.prepend(box); }"""
    )
    page.wait_for_selector("#narrow .keep-together")
    kept = page.evaluate(LINES, "#narrow .keep-together")
    assert ["(mean of 5 folds)", 1] in kept and {lines for _, lines in kept} == {1}

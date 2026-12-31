"""Columns to explore has the column list of Model Preprocessing, and a pick gives the result of typed letters."""

from tests.integration.test_browser_layout import _example, base_url, browser, page  # noqa: F401

LETTERS = "() => document.getElementById('corrCols').value"
NAMES = """() => [...document.querySelectorAll('.explore-stats-table tbody tr')]
    .map((r) => [...r.cells].map((c) => c.textContent))"""


def _evaluate(page):  # noqa: F811
    page.evaluate("() => { document.getElementById('explorationOutput').innerHTML = ''; }")
    with page.expect_request(lambda r: r.url.endswith("/correlationMatrices")) as sent:
        page.click("#corrForm button[type=submit]")
    page.wait_for_selector(".explore-stats-table tbody tr", state="attached", timeout=60000)
    page.wait_for_load_state("networkidle")
    return sent.value.post_data_json, page.evaluate(NAMES)


def test_a_pick_from_the_list_gives_the_result_of_typed_letters(page):  # noqa: F811
    _example(page, "#tryRegressionExample")
    page.click("#narrativeNext")
    page.wait_for_selector("#corrForm", state="visible")
    page.fill("#corrCols", "A,C-D")
    typed = _evaluate(page)
    assert len(typed[1]) == 3

    page.check("input[name=exploreEntryMode][value=list]")
    picker = page.locator("#exploreColumnPicker")
    ticked = picker.locator("input:checked")
    assert ticked.evaluate_all("(b) => b.map((e) => e.dataset.index)") == ["0", "2", "3"]
    picker.locator("[data-action=none]").click()
    assert page.evaluate(LETTERS) == ""
    for index in (3, 0, 2):
        picker.locator(f"input[data-index='{index}']").check()
    assert page.evaluate(LETTERS) == "A,C-D"
    assert _evaluate(page) == typed
    picker.locator("[data-action=all]").click()
    assert page.evaluate(LETTERS) == "A-K"

    # The list of Model Preprocessing is its own, with its own columns.
    page.click("#narrativeNext")
    page.check("input[name=columnEntryMode][value=list]")
    assert page.locator("#columnPicker input[data-role=feature]:checked").count() == 10
    page.locator("#columnPicker input[data-role=target][data-index='9']").check()
    assert page.input_value("#indicators") == "A-I" and page.input_value("#predictors") == "J-K"
    assert page.evaluate(LETTERS) == "A-K"

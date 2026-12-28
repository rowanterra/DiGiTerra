"""Saving from the guided page in the desktop app, and the message about a stopped run."""

import pytest

pytest.importorskip("playwright.sync_api")

from core import jobs  # noqa: E402
from tests.integration.test_browser_advanced import Session  # noqa: E402
from tests.integration.test_browser_guided import page, server, upload_iris  # noqa: E402, F401
from tests.integration.test_browser_results_follow_the_run import _mode  # noqa: E402

# The desktop window gives the page this object.
BRIDGE = """() => {
    window.saved = [];
    window.answer = { saved: true, cancelled: false, path: '/x', message: null };
    const save = (name, as) => { window.saved.push([name, as]); return Promise.resolve(window.answer); };
    window.pywebview = { api: { save_file: save } };
}"""


def test_the_guided_page_saves_with_the_save_dialog_and_shows_a_failure(server, page):  # noqa: F811
    page.goto(server + "/guided")
    upload_iris(page)
    page.click("nav.steps button[data-step='3']")
    page.click("#runBtn")
    page.wait_for_function("() => document.getElementById('result').textContent.length > 50", timeout=180000)
    page.evaluate(BRIDGE)
    page.click("#result a[href*='export-bundle']")
    page.wait_for_function("() => window.saved.length === 1")
    page.click("#result a[href*='/download/']")
    page.wait_for_function("() => window.saved.length === 2")
    bundle, rows = page.evaluate("() => window.saved")
    assert bundle[0] == "model_bundle.zip" and bundle[1].endswith(".zip")
    assert rows[0].endswith(".csv")
    assert page.is_hidden("#errors")
    page.evaluate("() => { window.answer = { saved: false, cancelled: false, message: 'The disk is full.' }; }")
    page.click("#result a[href*='/download/']")
    page.wait_for_function("() => document.getElementById('errors').textContent === 'The disk is full.'")
    page.evaluate("() => { window.answer = { saved: false, cancelled: true, message: null }; }")
    page.click("#result a[href*='/download/']")
    page.wait_for_function("() => window.saved.length === 4")
    assert page.is_hidden("#errors")


def test_the_message_about_a_stopped_run_goes_when_that_run_has_ended(server, page, monkeypatch):  # noqa: F811
    # The server of this file runs in this process, so the test can hold its training slot. The
    # browser is the one that is open already, because Playwright starts once for each thread.
    session = Session(page.context.browser, server, intercept=False)
    monkeypatch.setattr(jobs, "MAX_CONCURRENT_TRAINING", 1)
    jobs.acquire("another", "stopped-run")
    jobs.release_stopped("another", "stopped-run")
    try:
        page = session.page  # noqa: F811
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        _mode(page, "simple")
        page.select_option("#simpleNModels", "Ridge")
        page.click("#processButton", force=True)
        page.wait_for_function("() => /still finishing/.test(document.getElementById('errorDiv').textContent)")
        jobs.release("another", "stopped-run")
        page.wait_for_selector("#errorDiv .slot-free", timeout=15000)
        assert "still finishing" not in page.inner_text("#errorDiv")
        page.click("#processButton", force=True)
        page.wait_for_selector("#NumericResultDiv img", timeout=120000)
        assert not page.query_selector("#errorDiv .slot-free")
    finally:
        jobs.release("another", "stopped-run")
        session.close()


CARD_LINK = "a[href*='model_card.html']"
IN_DIALOG = "() => document.querySelector('#modelCardDialog iframe').contentDocument?.querySelector('h1')?.textContent"


def _card_in_the_window(page, link):  # noqa: F811
    """Open the model card as the desktop window does, save it, and close it. No other page opens."""
    pages = len(page.context.pages)
    address = page.url
    page.evaluate(BRIDGE)
    page.click(link)
    page.wait_for_function(IN_DIALOG)
    assert page.evaluate(IN_DIALOG)
    page.click("#modelCardDialog button:text('Save')")
    page.wait_for_function("() => window.saved.length === 1")
    assert page.evaluate("() => window.saved[0]") == ["model_card.html", "model_card.html"]
    assert page.text_content("#modelCardDialog [role=status]") == "Saved /x"
    page.click("#modelCardDialog button:text('Close')")
    assert not page.evaluate("() => document.getElementById('modelCardDialog').open")
    assert len(page.context.pages) == pages and page.url == address


def test_the_model_card_opens_inside_the_desktop_window(server, page):  # noqa: F811
    """A link to a new tab went to the default browser, which answered 404 without the session."""
    page.goto(server + "/guided")
    upload_iris(page)
    page.click("nav.steps button[data-step='3']")
    page.click("#runBtn")
    page.wait_for_selector("#result " + CARD_LINK, timeout=180000)
    # In a browser the card has a tab of its own, so the results stay on the page.
    with page.context.expect_page() as opened:
        page.click("#result " + CARD_LINK)
    opened.value.wait_for_selector("h1")
    opened.value.close()
    _card_in_the_window(page, "#result " + CARD_LINK)


def test_the_model_card_of_the_main_page_opens_inside_the_desktop_window(server, page):  # noqa: F811
    session = Session(page.context.browser, server, intercept=False)
    page = session.page  # noqa: F811
    session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
    _mode(page, "simple")
    page.select_option("#simpleNModels", "Ridge")
    page.click("#processButton", force=True)
    page.wait_for_selector(CARD_LINK, state="attached", timeout=180000)
    _card_in_the_window(page, CARD_LINK)
    # The card of a model that is gone: the sentence of the server is in the dialog.
    page.evaluate(
        "(s) => { document.querySelector(s).href = '/user-visualizations/model_card.html?run=1'; }", CARD_LINK
    )
    page.click(CARD_LINK)
    page.wait_for_function("() => document.querySelector('#modelCardDialog [role=status]').textContent.length > 20")

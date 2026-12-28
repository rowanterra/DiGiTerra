"""A run that is longer than the time limit of its progress stream reaches the page.

The server ends a progress stream after DIGITERRA_PROGRESS_TIMEOUT_SECONDS (15 minutes),
and the run goes on. Until 2026-12-27 the main page took the end of the stream for a lost
server: it showed "Connection Error" and did not show the results of the run.
"""

import os

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import Session, base_url, browser  # noqa: E402, F401
from tests.integration.test_browser_results_follow_the_run import _mode  # noqa: E402

LIMIT = "DIGITERRA_PROGRESS_TIMEOUT_SECONDS"


@pytest.fixture(scope="module", autouse=True)
def _short_streams():
    """Set before base_url starts the server of this file."""
    earlier = os.environ.get(LIMIT)
    os.environ[LIMIT] = "2"
    yield
    if earlier is None:
        os.environ.pop(LIMIT, None)
    else:
        os.environ[LIMIT] = earlier


def test_a_run_longer_than_the_stream_limit_shows_its_results(browser, _short_streams, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        streams = []
        page.on("request", lambda r: "/progress/" in r.url and streams.append(r.url))
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        _mode(page, "simple")
        page.select_option("#simpleNModels", "RF")
        page.click("#processButton", force=True)
        page.wait_for_function(
            "() => document.querySelector('#NumericResultDiv img') || /Connection Error/.test(document.body.innerText)",
            timeout=280000,
        )
        assert "Connection Error" not in page.inner_text("body")
        assert session.visible("NumericResultDiv") == "visible"
        # The page opened more than one stream for the one run.
        assert len(streams) > 1 and len(set(streams)) == 1
        assert page.is_enabled("#processButton")
    finally:
        session.close()


def test_the_page_gives_up_when_the_server_does_not_answer(browser, _short_streams, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        tries = []

        def refuse(route):
            tries.append(1)
            route.abort()

        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        _mode(page, "simple")
        page.select_option("#simpleNModels", "Linear")
        page.route("**/progress/**", refuse)
        page.click("#processButton", force=True)
        page.wait_for_function("() => /Connection Error/.test(document.body.innerText)", timeout=60000)
        assert len(tries) == 8
        assert page.is_enabled("#processButton")
    finally:
        session.close()

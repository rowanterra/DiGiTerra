"""Model Preprocessing shows why a step or a check is refused, and each address has the prefix."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import EXAMPLES, Session, base_url, browser  # noqa: E402, F401

ROOT = Path(__file__).resolve().parents[2]
IN_VIEW = """() => { const e = document.getElementById('stratErrorDiv'); const b = e.getBoundingClientRect();
    return b.height > 0 && b.top >= 0 && b.bottom <= innerHeight ? e.innerText.trim() : ''; }"""


def _open(session):
    session.upload_and_preprocess("diabetes.csv", "Numeric", "A-C", "D")
    page = session.page
    page.evaluate("() => showTab('model-preprocessing')")
    page.wait_for_function("() => document.getElementById('preprocessFindings').innerText.includes('No blanks')")
    return page


def _refused_with(page, words):
    page.click("#narrativeNext")
    page.wait_for_function(f"(words) => ({IN_VIEW})().includes(words)", arg=words)


def _type(page, field, value):
    page.click(field)
    page.fill(field, value)
    page.keyboard.press("Tab")


def test_next_shows_the_reason_when_the_step_is_refused(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    try:
        page = _open(session)
        _type(page, "#predictors", "")
        _refused_with(page, "Enter a target column.")

        # The page also states why it did not check a column that the file does not have.
        _type(page, "#predictors", "ZZ")
        words = "The target columns include column ZZ, which the file does not have."
        page.wait_for_function(
            "(words) => document.getElementById('preprocessFindings').innerText.includes(words)", arg=words
        )
        assert "No blanks" not in page.inner_text("#preprocessFindings")
        _refused_with(page, words)

        _type(page, "#predictors", "D")
        page.wait_for_function("() => document.getElementById('preprocessFindings').innerText.includes('No blanks')")

        # A field in a closed panel is shown together with the message about it.
        page.evaluate("() => { document.getElementById('quantileBins').value = 'quantiles'; }")
        assert not page.is_visible("#specificVariableSelect")
        page.evaluate("() => { document.getElementById('scalingYes').classList.remove('hidden'); }")
        _refused_with(page, "Enter the column to stratify by.")
        assert page.is_visible("#specificVariableSelect")

        # The message does not stay under the button of another page.
        page.evaluate("() => showTab('processing')")
        page.wait_for_function("() => document.getElementById('stratErrorDiv').innerText === ''")
    finally:
        session.close()


def test_a_check_of_an_earlier_table_shows_the_refusal(browser, base_url):  # noqa: F811
    window = browser.new_context()
    try:
        page = _open(Session(window, base_url, intercept=False))
        second = window.new_page()
        second.goto(base_url + "/")
        second.set_input_files("#file", os.path.join(EXAMPLES, "iris.csv"))
        with second.expect_response(lambda r: r.url.endswith("/upload")) as up:
            second.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
        assert up.value.status == 200

        page.bring_to_front()
        _type(page, "#indicators", "A-B")
        page.wait_for_function(
            "() => document.getElementById('preprocessFindings').innerText.includes('changed in another tab')"
        )
        assert "No blanks" not in page.inner_text("#preprocessFindings")
        _refused_with(page, "changed in another tab")
    finally:
        window.close()


SERVER = """
from werkzeug.serving import make_server
from core.flask_app import app
import app as routes
server = make_server("127.0.0.1", 0, app, threaded=True)
print("PORT", server.server_port, flush=True)
server.serve_forever()
"""


def test_each_address_of_data_exploration_has_the_prefix(browser):  # noqa: F811
    env = dict(os.environ, URL_PREFIX="digi", DIGITERRA_ISOLATE_WORK="0", MPLBACKEND="Agg", PYTHONPATH=str(ROOT))
    server = subprocess.Popen(
        [sys.executable, "-c", SERVER], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    )
    try:
        port = next(line.split()[1] for line in server.stdout if line.startswith("PORT"))
        origin = f"http://127.0.0.1:{port}"
        session = Session(browser, origin + "/digi", intercept=False)
        page = session.page
        outside = []
        page.on(
            "request",
            lambda r: (
                outside.append(r.url) if r.url.startswith(origin) and not r.url.startswith(origin + "/digi") else 0
            ),
        )
        page.set_input_files("#file", os.path.join(EXAMPLES, "diabetes.csv"))
        with page.expect_response(lambda r: r.url.endswith("/upload")):
            page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
        page.wait_for_timeout(500)
        page.evaluate("() => showTab('processing')")
        page.evaluate("() => { document.body.appendChild(sampleMapDownloadLink('sample_map.csv', 'a.csv', 'Map')); }")
        page.evaluate(
            """() => { const a = document.createElement('a'); a.href = '/download/added.csv'; a.id = 'addedLink';
            document.body.appendChild(a); }"""
        )
        page.evaluate(
            """() => { const sent = []; window.sentBeacons = sent;
            navigator.sendBeacon = (address) => { sent.push(address); return true; };
            progressEventSource = { close() {} }; stopRunOnLeave(); }"""
        )
        assert page.evaluate("() => window.sentBeacons") == ["/digi/stop-run"]
        page.wait_for_function("() => document.getElementById('addedLink').getAttribute('href').startsWith('/digi/')")
        page.evaluate("() => { document.getElementById('corrForm').requestSubmit(); }")
        page.wait_for_selector("#dataExploration a", state="attached", timeout=60000)
        addresses = page.evaluate(
            """() => [...document.querySelectorAll('a[href*="/download/"]')].map(a => a.getAttribute('href'))"""
        )
        assert len(addresses) >= 4
        assert [a for a in addresses if not a.startswith("/digi/")] == []
        assert outside == []
        session.close()
    finally:
        server.terminate()
        server.wait(30)

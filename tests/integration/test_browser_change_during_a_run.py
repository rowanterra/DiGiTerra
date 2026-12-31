"""A result stands in the panel of the run it belongs to.

Defect of 2026-12-28. The page read the mode and the target type from its controls when the
result arrived. A regression result then stood in the clustering panel with "undefined" when
the columns for clustering were chosen during the run.
"""

import json

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import Session, base_url, browser  # noqa: E402, F401

FILLED = """() => ['', 'Advanced', 'AutoML'].flatMap((mode) => ['NumericResultDiv', 'ClusterResultDiv',
    'ClassifierResultDiv'].map((name) => mode + name))
    .filter((id) => document.getElementById(id).innerHTML.trim() !== '')"""
BUTTONS = {
    "simple": ("#processButton", "stopSimpleButton", "loading", "NumericResultDiv"),
    "advanced": (
        "#advancedOptimizationSubmitButton",
        "stopAdvancedButton",
        "advancedLoading",
        "AdvancedNumericResultDiv",
    ),
    "automl": ("#automlSubmitButton", "stopAutomlButton", "automlLoading", "AutoMLNumericResultDiv"),
}


@pytest.fixture
def held_run(browser, base_url):  # noqa: F811
    """A page whose requests for one path wait until the test lets them go."""
    session = Session(browser, base_url, intercept=False)
    held, released = [], []
    session.missing = []
    session.page.on("response", lambda r: session.missing.append(r.url) if r.status == 404 else None)

    def start(mode, path):
        page = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        page.check(f"#{mode}Mode", force=True)
        page.evaluate("(m) => switchModelingMode(m)", mode)
        select = {"simple": "#simpleNModels", "advanced": "#advancedNModels", "automl": "#automlNModels"}[mode]
        page.select_option(select, "Ridge", force=True)
        if mode == "automl":
            page.select_option("#automlIntensity", "quick", force=True)
        page.route(path, lambda route: route.continue_() if released else held.append(route))
        page.click(BUTTONS[mode][0], force=True)
        for _ in range(100):
            if held:
                break
            page.wait_for_timeout(100)
        assert held

        def release():
            released.append(True)
            held[0].continue_()

        return release

    session.start = start
    yield session
    session.close()


def _change_mode(page, mode):
    # The controls are locked during a run. This is the change from any other place in the code.
    page.evaluate(
        "(m) => { document.getElementById(m + 'Mode').checked = true; switchModelingMode(m); }",
        mode,
    )


def _wait_for_the_result(session, mode):
    _, stop, loading, panel = BUTTONS[mode]
    page = session.page
    page.wait_for_function("(id) => document.getElementById(id).querySelector('img')", arg=panel, timeout=240000)
    page.wait_for_selector(f"#{panel} .run-code-source", state="attached", timeout=30000)
    assert page.evaluate(FILLED) == [panel]
    text = page.evaluate("(id) => document.getElementById(id).textContent", panel)
    assert "undefined" not in text and "Silhouette" not in text
    assert page.evaluate("(id) => !!document.querySelector('#' + id + ' .results-forward')", panel)
    assert page.evaluate("(id) => document.getElementById(id).style.display", stop) == "none"
    assert page.evaluate("(id) => document.getElementById(id).innerHTML.trim()", loading) == ""
    assert not page.evaluate("(s) => document.querySelector(s).disabled", BUTTONS[mode][0])
    assert not [u for u in session.missing if "user-visualizations" in u]
    assert not session.errors, session.errors


@pytest.mark.parametrize("mode", ["simple", "advanced", "automl"])
def test_another_target_type_during_the_run_does_not_move_the_result(held_run, mode):
    release = held_run.start(mode, "**/progress/**")
    page = held_run.page
    page.evaluate("() => moveToModelPreprocess()")
    page.select_option("#outputType1", "Cluster")
    page.fill("#indicators", "A-D")
    release()
    _wait_for_the_result(held_run, mode)


@pytest.mark.parametrize("mode, other", [("simple", "advanced"), ("advanced", "automl"), ("automl", "simple")])
def test_another_mode_during_the_run_does_not_move_the_result(held_run, mode, other):
    release = held_run.start(mode, "**/progress/**")
    _change_mode(held_run.page, other)
    release()
    _wait_for_the_result(held_run, mode)


def test_the_mode_is_locked_before_the_server_has_answered(held_run):
    release = held_run.start("automl", "**/process")
    locked = "() => [...document.querySelectorAll('input[name=modelingMode]')].every((radio) => radio.disabled)"
    assert held_run.page.evaluate(locked)
    release()
    _wait_for_the_result(held_run, "automl")
    assert not held_run.page.evaluate(locked)


def test_stop_acts_on_the_mode_of_the_run(held_run):
    release = held_run.start("advanced", "**/progress/**")
    page = held_run.page
    _change_mode(page, "simple")
    page.evaluate("() => showRunStopped()")
    assert "Model run stopped" in page.evaluate("() => document.getElementById('advancedLoading').textContent")
    assert "stopped" not in page.evaluate("() => document.getElementById('loading').textContent")
    assert not page.evaluate("() => document.getElementById('advancedOptimizationSubmitButton').disabled")
    release()


def test_a_refused_run_gives_the_button_of_its_mode_back(browser, base_url):  # noqa: F811
    session = Session(browser, base_url)
    try:
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        session.select_advanced("advancedNModels", "Ridge")
        session.submit_advanced()
        session.page.wait_for_function(
            "() => !document.getElementById('advancedOptimizationSubmitButton').disabled"
            " && document.getElementById('stopAdvancedButton').style.display === 'none'"
            " && !document.getElementById('simpleMode').disabled",
            timeout=10000,
        )
    finally:
        session.close()


@pytest.mark.parametrize("mode", ["simple", "advanced", "automl"])
def test_a_second_start_during_the_run_leaves_the_run_in_place(held_run, mode):
    """In Advanced, the button worked again after one second, and the page then lost the run (2026-12-28)."""
    release = held_run.start(mode, "**/progress/**")
    page = held_run.page
    button, stop = BUTTONS[mode][:2]
    sent = []
    page.on("request", lambda r: sent.append(r.url) if r.url.endswith("/process") else None)
    page.wait_for_timeout(1500)
    assert page.evaluate("(s) => document.querySelector(s).disabled", button)
    form = {"simple": "processForm", "advanced": "advancedOptimizationForm", "automl": "automlForm"}[mode]
    page.evaluate("(id) => document.getElementById(id).dispatchEvent(new Event('submit', { cancelable: true }))", form)
    page.wait_for_timeout(500)
    assert not sent
    assert page.evaluate("(id) => document.getElementById(id).style.display", stop) != "none"
    release()
    _wait_for_the_result(held_run, mode)


@pytest.mark.parametrize("mode", ["simple", "advanced", "automl"])
def test_a_run_that_the_page_refuses_leaves_the_button_ready(held_run, mode):
    session = held_run
    page = session.page
    session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
    page.check(f"#{mode}Mode", force=True)
    page.evaluate("(m) => switchModelingMode(m)", mode)
    select = {"simple": "#simpleNModels", "advanced": "#advancedNModels", "automl": "#automlNModels"}[mode]
    page.select_option(select, "Ridge", force=True)
    page.evaluate("() => { document.getElementById('indicators').value = ''; }")
    button, stop, loading, _ = BUTTONS[mode]
    words = page.inner_text(button) if mode != "automl" else "Run AutoML"
    page.click(button, force=True)
    page.wait_for_timeout(300)
    assert not page.evaluate("(s) => document.querySelector(s).disabled", button)
    assert page.evaluate("(s) => document.querySelector(s).textContent.trim()", button) == words.strip()
    assert page.evaluate("(id) => document.getElementById(id).style.display", stop) == "none"
    assert page.evaluate("(id) => document.getElementById(id).innerHTML.trim()", loading) == ""


def test_a_new_file_empties_data_exploration(held_run):
    """The graphics, tables and downloads of the earlier file stood beside the name of the new one (2026-12-28)."""
    session = held_run
    page = session.page
    filled = "() => ['explorationOutput', 'dataExploration'].map((id) => document.getElementById(id).innerHTML.trim())"
    session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
    page.evaluate("() => corrForm.requestSubmit()")
    page.wait_for_function("() => document.getElementById('pairplotXSelect')", timeout=120000)
    assert all(page.evaluate(filled))
    session.upload_and_preprocess("iris.csv", "Numeric", "A-C", "D")
    assert page.evaluate(filled) == ["", ""]


@pytest.mark.parametrize("width, height", [(1280, 800), (1920, 1080)])
@pytest.mark.parametrize("mode", ["simple", "advanced", "automl"])
def test_the_progress_of_a_run_is_in_view_below_the_run_button(browser, base_url, mode, width, height):  # noqa: F811, PLR0913
    """In Advanced and AutoML the progress stood below the whole form, off the screen (2026-12-30)."""
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        page.set_viewport_size({"width": width, "height": height})
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        page.evaluate("(m) => document.getElementById(m + 'Mode').click()", mode)
        select = {"simple": "#simpleNModels", "advanced": "#advancedNModels", "automl": "#automlNModels"}[mode]
        page.select_option(select, "Ridge", force=True)
        # The server names the stages, so the answer here is the same on a slow and a fast computer.
        stages = {n: {"status": "pending", "progress": 0, "message": ""} for n in ("preparing", "splitting", "plots")}
        stages["training"] = {"status": "running", "progress": 40, "message": "Training the model"}
        event = {"overall_progress": 30, "elapsed_time": 5, "current_stage": "training", "stages": stages}
        answer = "data: " + json.dumps(event) + "\n\n"
        page.route("**/progress/*", lambda r: r.fulfill(content_type="text/event-stream", body=answer))
        page.route("**/process", lambda r: r.fulfill(status=202, json={"status": "processing", "session_id": "held"}))
        button, _, box, _ = BUTTONS[mode]
        page.click(button)
        page.wait_for_selector(f"#{box} .progress-stage", state="attached")
        at = page.evaluate(
            "([box, button]) => { const r = (e) => e.getBoundingClientRect();"
            " return { top: r(document.getElementById(box)).top, bottom: r(document.getElementById(box)).bottom,"
            " button: r(document.querySelector(button)).bottom,"
            " header: r(document.querySelector('.header')).bottom }; }",
            [box, button],
        )
        assert at["header"] <= at["top"] and at["bottom"] <= height, at
        assert 0 <= at["top"] - at["button"] < 60, at

        # A person who scrolls away stays there when the next stage starts.
        page.evaluate("() => window.scrollTo({ top: 0, behavior: 'instant' })")
        moved = page.evaluate(
            "() => { runOnPage.scrolledTo = 300; keepProgressInView(runOnPage);"
            " keepProgressInView(runOnPage); return window.scrollY; }"
        )
        assert moved == 0
    finally:
        session.close()


def test_the_progress_stays_in_view_while_it_grows(browser, base_url):  # noqa: F811
    """The browser scrolled by the height that the progress gained, so its top went under the header (2026-12-30)."""
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        page.set_viewport_size({"width": 1100, "height": 620})
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        for mode, select in (("advanced", "#advancedNModels"), ("simple", "#simpleNModels")):
            page.evaluate("(m) => document.getElementById(m + 'Mode').click()", mode)
            page.select_option(select, "Ridge", force=True)
            button, _, box, panel = BUTTONS[mode]
            page.evaluate(
                """(box) => { window.hiddenBy = []; window.watch = setInterval(() => {
                    const at = document.getElementById(box).getBoundingClientRect();
                    const header = document.querySelector('.header').getBoundingClientRect().bottom;
                    if (at.height) window.hiddenBy.push(header - at.top); }, 10); }""",
                box,
            )
            page.evaluate("() => window.scrollTo({ top: document.documentElement.scrollHeight, behavior: 'instant' })")
            page.evaluate("(q) => document.querySelector(q).click()", button)
            page.wait_for_function("(id) => document.querySelector('#' + id + ' img')", arg=panel, timeout=240000)
            hidden = page.evaluate("() => { clearInterval(window.watch); return window.hiddenBy; }")
            assert hidden and max(hidden) <= 0, (mode, max(hidden))
            assert not page.evaluate("() => runOnPage.scrolledAway")
    finally:
        session.close()

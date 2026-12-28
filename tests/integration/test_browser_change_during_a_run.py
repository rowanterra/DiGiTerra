"""A result stands in the panel of the run it belongs to.

Defect of 2026-12-28. The page read the mode and the target type from its controls when the
result arrived. A regression result then stood in the clustering panel with "undefined" when
the columns for clustering were chosen during the run.
"""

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

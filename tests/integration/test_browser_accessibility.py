"""Browser tests: the classic page by keyboard and for a screen reader (WCAG 2.2 AA).

The tests cover the windows over the page, the names of controls and graphics, the
announcements of a run, contrast, and axe-core in the light and the dark theme.
Skipped automatically when Playwright or the browser is unavailable.
"""

from pathlib import Path

import pytest

from tests.integration.test_browser_advanced import browser  # noqa: F401
from tests.integration.test_browser_shared_model import _page, _start

AXE = Path(__file__).resolve().parents[2] / "scripts" / "frontend" / "node_modules" / "axe-core" / "axe.min.js"
FOCUS = "() => { const e = document.activeElement; return e.id || e.className || e.tagName; }"
NEXT = """() => [...document.querySelectorAll('button')]
    .find((b) => b.getClientRects().length && /^\\s*Continue to/.test(b.textContent)).click()"""
# The contrast of a color with a surface, both as the page paints them.
CONTRAST = """([selector, pseudo, property]) => {
    const parts = (s) => s.match(/[\\d.]+/g).map(Number);
    const light = (c) => {
        const f = (v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
        return 0.2126 * f(c[0]) + 0.7152 * f(c[1]) + 0.0722 * f(c[2]); };
    const surface = (e) => { for (; e; e = e.parentElement) { const b = parts(getComputedStyle(e).backgroundColor);
        if (b.length < 4 || b[3] === 1) return b; } return [255, 255, 255]; };
    const e = [...document.querySelectorAll(selector)].find((x) => x.getClientRects().length);
    const [a, b] = [light(parts(getComputedStyle(e, pseudo || null)[property])),
        light(surface(property === 'borderTopColor' ? e.parentElement : e))];
    return (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
}"""


@pytest.fixture(scope="module")
def app_url(tmp_path_factory):
    proc, url = _start(tmp_path_factory.mktemp("accessibility"))
    yield url
    proc.terminate()


def _example(page, button="#tryExampleButton"):
    page.click("#tryExampleMenu")
    page.click(button)
    page.wait_for_selector(".narrative-item-data strong", timeout=30000)
    page.wait_for_load_state("networkidle")


def _next(page, times=1):
    for _ in range(times):
        page.evaluate(NEXT)
        page.wait_for_timeout(900)


def _axe(page, state):
    if not AXE.exists():
        pytest.skip("axe-core not installed (npm --prefix scripts/frontend ci)")
    page.evaluate(AXE.read_text(encoding="utf-8") + ";0")
    for theme in ("light", "dark"):
        if theme == "dark":
            page.evaluate("() => document.getElementById('themeToggle').click()")
            page.wait_for_timeout(400)
        found = page.evaluate(
            "() => axe.run(document, {runOnly: {type: 'tag',"
            " values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa']}})"
        )["violations"]
        assert not found, [(state, theme, v["id"], [n["target"] for n in v["nodes"]]) for v in found]
    page.evaluate("() => document.getElementById('themeToggle').click()")


def test_the_restart_window_holds_the_keyboard_and_escape_closes_it(browser, app_url):  # noqa: F811
    page, errors = _page(browser, app_url)
    _example(page)
    page.focus("#railRestartButton")
    page.keyboard.press("Enter")
    window = page.get_by_role("dialog", name="Restart and discard the session?")
    window.wait_for()
    assert page.evaluate("() => document.activeElement.textContent") == "Cancel"
    for _ in range(4):
        page.keyboard.press("Tab")
        # The body has the focus while the browser's own controls have it.
        assert page.evaluate(
            "() => document.activeElement === document.body || resetPopup.contains(document.activeElement)"
        )
    page.keyboard.press("Escape")
    window.wait_for(state="hidden")
    assert page.evaluate(FOCUS) == "railRestartButton"
    assert not errors, errors
    page.context.close()


def test_controls_have_names_of_their_own(browser, app_url):  # noqa: F811
    page, errors = _page(browser, app_url)
    assert page.locator("#file").get_attribute("aria-label") == "Data file"
    assert page.locator("#headerLogo").get_attribute("aria-label").startswith("DiGiTerra")
    _example(page)
    _next(page, 2)
    links = page.locator(".preprocess-change:visible")
    names = [links.nth(i).get_attribute("aria-label") for i in range(links.count())]
    assert len(names) > 2 and len(set(names)) == len(names), names
    stratify = page.get_by_role("button", name="expand stratify")
    assert stratify.get_attribute("aria-expanded") == "false"
    stratify.click()
    assert page.get_by_role("button", name="collapse stratify").get_attribute("aria-expanded") == "true"
    edits = page.eval_on_selector_all(
        ".narrative-choice-change", "(all) => all.map((e) => e.getAttribute('aria-label'))"
    )
    assert edits and all(e.startswith("edit ") for e in edits) and len(set(edits)) == len(edits), edits
    _axe(page, "Model Preprocessing")
    assert not errors, errors
    page.context.close()


def test_text_and_field_edges_have_enough_contrast(browser, app_url):  # noqa: F811
    page, errors = _page(browser, app_url)
    _example(page, "#tryRegressionExample")
    _next(page, 2)
    checks = [
        (".preprocess-change", "", "color", 4.5),
        ("#preprocessform .requiredAsterisk", "", "color", 4.5),
        ("#indicators", "", "borderTopColor", 3),
        ("#indicators", "::placeholder", "color", 4.5),
    ]
    for theme in ("light", "dark"):
        for selector, pseudo, prop, least in checks:
            assert page.evaluate(CONTRAST, [selector, pseudo, prop]) >= least, (theme, selector, pseudo)
        page.evaluate("() => document.getElementById('themeToggle').click()")
        page.wait_for_timeout(400)
    _next(page)
    page.check("#advancedMode", force=True)
    page.evaluate("() => document.getElementById('themeToggle').click()")
    page.wait_for_timeout(400)
    assert page.evaluate(CONTRAST, ["#advancedOptimizationForm h4", "", "color"]) >= 4.5
    assert not errors, errors
    page.context.close()


def test_a_run_by_keyboard_is_announced_and_its_graphics_are_described(browser, app_url):  # noqa: F811
    page, errors = _page(browser, app_url)
    _example(page)
    _next(page, 3)
    page.evaluate(
        """() => { window.said = []; const box = document.getElementById('runAnnouncement');
        new MutationObserver(() => said.push(box.textContent))
            .observe(box, { childList: true, characterData: true, subtree: true }); }"""
    )
    page.focus("#processButton")
    page.keyboard.press("Enter")
    page.wait_for_function(
        "() => /complete/.test(document.getElementById('runAnnouncement').textContent)", timeout=120000
    )
    said = page.evaluate("() => said")
    assert said[0] == "The run has started." and said[-1].startswith("The run is complete."), said
    # Each stage is said once, not at each redraw of the progress.
    assert len(said) == len(set(said)), said
    page.wait_for_function("() => document.activeElement.textContent.trim() === 'Modeling Results'")
    first = page.locator("#classifierGraphic")
    assert first.get_attribute("alt") == "Confusion Matrix (Test), model Random Forest Classifier, target species"
    menu = page.locator("#classifierImageSelector")
    menu.select_option(index=2)
    assert menu.evaluate("(e) => e.options[e.selectedIndex].text") in first.get_attribute("alt")
    # A download is one Tab stop.
    assert page.locator("a button").count() == 0
    # Tab stays inside the enlarged graphic and the share window.
    page.locator(".graphic-expand:visible").first.click()
    for _ in range(2):
        page.keyboard.press("Tab")
        assert page.evaluate("() => document.getElementById('graphicViewer').contains(document.activeElement)")
    page.keyboard.press("Escape")
    page.locator(".share-model-button:visible").click()
    page.wait_for_function("() => document.activeElement.id === 'shareNote'")
    for _ in range(9):
        page.keyboard.press("Tab")
        assert page.evaluate("() => document.getElementById('sharePopup').contains(document.activeElement)")
    page.keyboard.press("Escape")
    assert "share-model-button" in page.evaluate(FOCUS)
    _axe(page, "results")
    assert not errors, errors
    page.context.close()


def test_regression_graphics_and_exploration_graphics_are_described(browser, app_url):  # noqa: F811
    page, errors = _page(browser, app_url)
    _example(page, "#tryRegressionExample")
    _next(page)
    page.click("button:visible:has-text('Evaluate')")
    page.wait_for_selector("#pairplotImage", timeout=60000)
    assert page.locator("#correlationMatrixImage").get_attribute("alt").startswith("Pearson correlation matrix of ")
    x, y = (page.locator(f"#pairplot{a}Select").evaluate("(e) => e.value") for a in ("X", "Y"))
    assert f"{x} and {y}" in page.locator("#pairplotImage").get_attribute("alt")
    _next(page, 2)
    page.select_option("#simpleNModels", "Linear")
    page.click("#processButton")
    page.wait_for_selector("#targetGraphic", timeout=120000)
    page.wait_for_timeout(1500)
    alts = [page.locator(s).get_attribute("alt") for s in ("#targetGraphic", "#targetGraphic2")]
    assert all("model Linear" in a and "target " in a for a in alts), alts
    _axe(page, "regression results")
    assert not errors, errors
    page.context.close()

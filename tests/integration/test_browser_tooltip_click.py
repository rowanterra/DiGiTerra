"""Browser test: an open explanation over a button does not take the click of the button.

The explanation of a label opens under the label, where a button can be. A click on the
explanation closes it and reaches the control under it.
Skipped automatically when Playwright or the browser is unavailable.
"""

from tests.integration.test_browser_advanced import browser  # noqa: F401
from tests.integration.test_browser_shared_model import _page, _start

UNDER = """() => {
    const tip = document.querySelector('.helpwrap.open .tip').getBoundingClientRect();
    const b = document.createElement('button');
    b.id = 'underTheTip';
    b.textContent = 'Run';
    const size = `width:${tip.width}px;height:${tip.height}px`;
    b.style.cssText = `position:fixed;left:${tip.left}px;top:${tip.top}px;${size};z-index:auto`;
    b.addEventListener('click', () => { window.underClicks = (window.underClicks || 0) + 1; });
    document.querySelector('.helpwrap.open').parentElement.appendChild(b);
    return [tip.left + tip.width / 2, tip.top + tip.height / 2];
}"""


def test_a_click_on_an_open_explanation_reaches_the_button_under_it(browser, tmp_path):  # noqa: F811
    proc, url = _start(tmp_path)
    try:
        page, errors = _page(browser, url)
        page.click("#tryExampleMenu")
        page.click("#tryRegressionExample")
        page.wait_for_function("() => typeof uploadedFileName === 'string' && uploadedFileName.length > 0")
        page.click('.tab-button[data-tab="processing"]')
        word = page.locator(".tipword:visible").first
        word.scroll_into_view_if_needed()
        word.hover()
        page.wait_for_selector(".helpwrap.open .tip", state="visible")
        x, y = page.evaluate(UNDER)
        # The pointer moves from the label onto the explanation, which stays open (WCAG 1.4.13).
        page.mouse.move(x, y)
        assert page.locator(".helpwrap.open .tip").count() == 1
        page.mouse.click(x, y)
        assert page.evaluate("() => window.underClicks") == 1
        assert page.locator(".helpwrap.open").count() == 0
        assert page.evaluate("() => document.activeElement.id") == "underTheTip"
        assert not errors
    finally:
        proc.kill()

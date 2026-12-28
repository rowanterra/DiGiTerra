"""Cite on the classic page and on the guided page: the dialog, the copy button and the link."""

import pytest

from core.citation import DOI_URL, citation
from tests.integration.test_browser_guided import page, server  # noqa: F401


def _copied(page):  # noqa: F811
    return page.evaluate("() => navigator.clipboard.readText()")


@pytest.mark.parametrize("path", ["/", "/guided"])
def test_the_dialog_shows_and_copies_the_citation(server, page, path):  # noqa: F811
    page.context.grant_permissions(["clipboard-read", "clipboard-write"], origin=server)
    page.goto(server + path)
    page.click("#citeButton")
    dialog = page.locator("#citeDialog")
    assert dialog.is_visible() and citation()["text"] in dialog.inner_text()
    link = dialog.locator("a")
    # The desktop window gives a link with this target to the browser of the computer.
    assert link.get_attribute("href") == DOI_URL and link.get_attribute("target") == "_blank"
    dialog.locator(".cite-copy").click()
    page.wait_for_function("() => document.querySelector('#citeDialog .cite-copy').textContent === 'Copied'")
    assert _copied(page) == citation()["text"]
    dialog.locator(".cite-close").click()
    assert not dialog.is_visible()


@pytest.mark.parametrize("path", ["/", "/guided"])
def test_only_the_first_page_shows_the_citation_and_the_others_have_the_button(server, page, path):  # noqa: F811
    page.goto(server + path)
    if path == "/":
        assert page.is_visible(".welcome-cite .cite-text")
        page.click("#startModelingButton")
    views = page.locator(".tab-button, #documentationButton")
    assert path == "/guided" or views.count() >= 6
    for number in range(views.count() if path == "/" else 0):
        views.nth(number).evaluate("e => e.click()")
        assert page.is_visible("#citeButton")
        assert page.locator(".cite-text >> visible=true").count() == 0, views.nth(number).inner_text()
    assert page.is_visible("#citeButton") and page.locator(".cite-text >> visible=true").count() == 0


def test_the_copy_button_works_without_the_clipboard_of_the_browser(server, page):  # noqa: F811
    page.goto(server + "/")
    page.evaluate("() => navigator.clipboard.writeText('before')")
    page.evaluate("() => Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })")
    page.click("#citeButton")
    page.click("#citeDialog .cite-copy")
    assert page.inner_text("#citeDialog .cite-copy") == "Copied"
    page.goto(server + "/")
    assert _copied(page) == citation()["text"]


def test_cite_stays_in_the_banner_and_leaves_the_view(server, page):  # noqa: F811
    page.goto(server + "/")
    assert page.is_visible(".welcome-cite .cite-copy")
    boxes = [page.locator(name).bounding_box() for name in ("#documentationButton", "#citeButton")]
    assert boxes[0]["height"] == boxes[1]["height"] and boxes[0]["y"] == boxes[1]["y"]
    page.click("#startModelingButton")
    page.click("#citeButton")
    page.keyboard.press("Escape")
    assert not page.is_visible("#citeDialog") and not page.is_visible("#welcome")
    page.click("#documentationButton")
    assert page.is_visible("#citeButton") and page.is_visible("#documentation")


@pytest.mark.parametrize("width, height", [(1366, 768), (1280, 820), (1024, 740), (1280, 560), (390, 844)])
def test_the_whole_disclaimer_of_the_first_page_can_be_read(server, page, width, height):  # noqa: F811
    page.set_viewport_size({"width": width, "height": height})
    page.goto(server + "/")
    page.evaluate("() => window.scrollTo(0, document.documentElement.scrollHeight)")
    box = page.locator("#welcomeDisclaimerContent").bounding_box()
    assert box["y"] + box["height"] <= height
    assert page.evaluate("() => document.documentElement.scrollWidth <= window.innerWidth")
    if width >= 1024 and height >= 740:
        # A common laptop window and the smallest desktop window show it without scrolling.
        assert page.evaluate("() => window.scrollY") == 0

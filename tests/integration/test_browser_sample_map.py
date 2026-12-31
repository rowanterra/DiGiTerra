"""Data Exploration draws the sample map, and its controls redraw the map."""

import os

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import Session, base_url, browser  # noqa: E402, F401


def _evaluate(page):
    with page.expect_response(lambda r: r.url.endswith("/upload")):
        page.click("#tryExampleMenu")
        page.click("#tryExampleButton")
    page.wait_for_timeout(1200)
    page.click('.tab-button[data-tab="processing"]')
    with page.expect_response(lambda r: r.url.endswith("/sample-map"), timeout=60000) as first:
        page.click("#columnsection button[type=submit]")
    assert first.value.status == 200
    page.wait_for_selector("#sampleMapImage:not(.hidden)", timeout=60000)


def _sentences(page):
    return page.evaluate("() => [...document.querySelectorAll('#sampleMapText li')].map(e => e.textContent)")


def test_evaluate_draws_a_pca_map_and_the_controls_redraw_the_map(browser, base_url):  # noqa: F811
    session = Session(browser, base_url)
    try:
        page = session.page
        _evaluate(page)
        text = _sentences(page)
        assert text[0].startswith("The map shows 342 samples on the first two principal components of 4")
        assert "of the variance" in text[1]
        # One sentence is under the figure, and the other sentences are in a closed region.
        assert page.inner_text("#sampleMapSummary").startswith("PC1 has ")
        assert page.evaluate("() => document.getElementById('sampleMapMore').open") is False
        assert page.evaluate("() => document.getElementById('sampleMapText').checkVisibility()") is False
        rows = page.evaluate(
            "() => [...document.querySelectorAll('#sampleMapWeights tbody tr')].map(r => r.cells[0].textContent)"
        )
        assert sorted(rows) == ["bill_depth_mm", "bill_length_mm", "body_mass_g", "flipper_length_mm"]
        # The t-SNE fields are shown for a t-SNE map only.
        assert "hidden" in page.get_attribute("#sampleMapPerplexityControl", "class")
        assert page.is_visible("#sampleMapPerplexity") is False and page.is_visible("#sampleMapSeed") is False
        options = page.evaluate("() => [...document.getElementById('sampleMapColor').options].map(o => o.value)")
        assert options[0] == "" and "species" in options and "island" in options

        with page.expect_response(lambda r: r.url.endswith("/sample-map"), timeout=60000) as colored:
            page.select_option("#sampleMapColor", "species")
        assert colored.value.json()["color_kind"] == "class"
        page.wait_for_timeout(600)
        measurements = ["bill_depth_mm", "bill_length_mm", "body_mass_g", "flipper_length_mm"]
        assert sorted(colored.value.json()["columns"]) == measurements
        # A numeric color column stays a map column, so the color moves no point.
        with page.expect_response(lambda r: r.url.endswith("/sample-map"), timeout=60000) as by_number:
            page.select_option("#sampleMapColor", "body_mass_g")
        assert sorted(by_number.value.json()["columns"]) == measurements
        assert by_number.value.json()["pca"]["explained"] == colored.value.json()["pca"]["explained"]
        page.wait_for_timeout(600)
        assert "The color column body_mass_g is also a map column, and the map uses its values." in _sentences(page)
        with page.expect_response(lambda r: r.url.endswith("/sample-map"), timeout=60000):
            page.select_option("#sampleMapColor", "species")
        page.wait_for_timeout(600)

        with page.expect_response(lambda r: r.url.endswith("/sample-map"), timeout=120000) as tsne:
            page.select_option("#sampleMapType", "tsne")
        assert tsne.value.status == 200 and tsne.value.json()["tsne"]["start"] == "pca"
        page.wait_for_timeout(600)
        text = _sentences(page)
        assert "The distance between two groups and the size of a group have no meaning on a t-SNE map." in text
        assert page.evaluate("() => document.querySelectorAll('#sampleMapWeights tr').length") == 0
        assert "hidden" not in page.get_attribute("#sampleMapPerplexityControl", "class")
        assert page.is_visible("#sampleMapPerplexity") and page.is_visible("#sampleMapSeed")
        assert page.get_attribute("#sampleMapImage", "src").split("?")[0].endswith("sample_map_tsne.png")
        shot = os.environ.get("DIGITERRA_SCREENSHOT_DIR")
        if shot:
            page.locator("#sampleMapPanel").screenshot(path=os.path.join(shot, "sample_map_tsne.png"))

        # A refused value is stated in the panel of the map, and the earlier map stays.
        with page.expect_response(lambda r: r.url.endswith("/sample-map"), timeout=60000) as refused:
            page.fill("#sampleMapPerplexity", "5000")
            page.dispatch_event("#sampleMapPerplexity", "change")
        assert refused.value.status == 400
        page.wait_for_timeout(600)
        assert "perplexity" in page.inner_text("#sampleMapError")
        assert page.inner_text("#errorDiv").strip() == ""
        assert page.evaluate("() => !document.getElementById('sampleMapImage').classList.contains('hidden')")

        links = page.evaluate(
            "() => [...document.querySelectorAll('#sampleMapDownloads a')].map(a => a.getAttribute('href'))"
        )
        assert len(links) == 2
        for link in links:
            assert page.request.get(base_url + link).status == 200
        session.errors[:] = [e for e in session.errors if "400" not in e]
        assert session.errors == []
    finally:
        session.close()

"""Browser test: Join a Second File on Data Exploration.

The page shows the counts of the check before the join, keeps Join the Files off
until a rule for repeated values is selected, and puts the joined table on the page.
"""

import os

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import EXAMPLES, Session, base_url, browser  # noqa: E402, F401

ISLANDS = (
    "island,area_km2,station,sex\nBiscoe,59,Palmer,x\nDream,6.5,Palmer,y\n"
    "Dream,6.6,Palmer B,z\nKing George,1150,Jubany,w\n"
)


def _table(page):
    return page.evaluate(
        "() => Object.fromEntries([...document.querySelectorAll('.join-check-table tr')]"
        ".map(r => [r.children[0].textContent, r.children[1].textContent]))"
    )


def test_the_page_counts_the_matches_and_joins_the_files(browser, base_url, tmp_path):  # noqa: F811
    second = tmp_path / "islands.csv"
    second.write_text(ISLANDS, encoding="utf-8")
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        page.evaluate("() => { const b = document.getElementById('startModelingButton'); if (b) b.click(); }")
        page.set_input_files("#file", os.path.join(EXAMPLES, "penguins.csv"))
        with page.expect_response(lambda r: r.url.endswith("/upload")):
            page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
        page.wait_for_timeout(500)
        page.click('.tab-button[data-tab="processing"]')
        # The two tools for advanced users are last on the page, under one closed line.
        assert page.evaluate("() => document.getElementById('advancedToolsDetails').open") is False
        assert page.evaluate("() => document.getElementById('joinDetails').open") is False

        page.click('.tab-button[data-tab="processing"]')
        page.click("#advancedToolsDetails > summary")
        page.click("#joinDetails > summary")
        with page.expect_response(lambda r: r.url.endswith("/join/check")) as check:
            page.set_input_files("#joinFile", str(second))
        assert check.value.status == 200
        page.wait_for_selector(".join-check-table")
        # island and sex have the same name in both files. island has the matches.
        assert page.input_value(".join-column-first") == "island"
        assert page.input_value(".join-column-second") == "island"
        counts = _table(page)
        assert counts["First file rows with a match"] == "292 of 344"
        assert counts["Second file rows with a match"] == "3 of 4"
        assert counts["Values repeated in the second file"] == "1"
        assert counts["Rows of the joined table"] == "Select a rule for repeated values"
        assert session.visible("joinRepeatedDiv") == "visible"
        assert page.is_disabled("#joinApply")
        # The sentences are in a closed region under the table.
        assert page.is_hidden(".join-notes")
        page.click(".join-match-details > summary")
        notes = page.inner_text(".join-notes")
        assert "values such as Torgersen" in notes and "sex is added as sex (file 2)" in notes

        page.select_option("#joinRepeated", "all")
        assert _table(page)["Rows of the joined table"] == "468"
        page.select_option("#joinKeep", "matching")
        assert _table(page)["Rows of the joined table"] == "416"
        notes = page.text_content(".join-notes")
        assert "The joined table leaves out these rows." in notes and "keeps every match has 416 rows" in notes
        assert "columns are blank" not in notes
        page.select_option("#joinRepeated", "first")
        assert _table(page)["Rows of the joined table"] == "292"
        page.select_option("#joinKeep", "all")
        assert _table(page)["Rows of the joined table"] == "344"
        assert "The added columns are blank in these rows." in page.text_content(".join-notes")
        assert page.is_enabled("#joinApply")

        with page.expect_response(lambda r: r.url.endswith("/join/apply")) as apply:
            page.click("#joinApply")
        assert apply.value.status == 200
        page.wait_for_selector("#joinDone:not(.hidden)")
        assert page.inner_text("#joinDone").startswith("The table was joined with islands.csv on island, and")
        assert page.evaluate("() => window.uploadedColumnNames.length") == 10
        rail = page.inner_text("#narrativeDataBody")
        assert "344 × 10" in rail and "Joined with islands.csv" in rail
        assert session.visible("joinSettings").startswith("hidden")
        assert page.inner_text("#joinDownload a") == "Joined Table CSV"
        saved = page.request.get(base_url + "/download/joined_table.csv")
        assert saved.status == 200 and saved.text().splitlines()[0].endswith("area_km2,station,sex (file 2)")

        # The joined table goes on to Model Preprocessing with the added column H.
        page.evaluate("() => { if (window.moveToModelPreprocess) moveToModelPreprocess(); }")
        page.select_option("#outputType1", "Numeric")
        page.fill("#indicators", "C-E,H")
        page.fill("#predictors", "F")
        with page.expect_response(lambda r: r.url.endswith("/preprocess")) as pre:
            page.click("#narrativeNext")
        assert pre.value.status == 200
        assert "area_km2" in pre.value.json()["indicators"]
        assert session.errors == []
    finally:
        session.close()


def test_a_second_file_with_no_matching_column_leaves_the_join_off(browser, base_url, tmp_path):  # noqa: F811
    second = tmp_path / "other.csv"
    second.write_text("code,value\nA,1\nB,2\n", encoding="utf-8")
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        page.evaluate("() => { const b = document.getElementById('startModelingButton'); if (b) b.click(); }")
        page.set_input_files("#file", os.path.join(EXAMPLES, "penguins.csv"))
        with page.expect_response(lambda r: r.url.endswith("/upload")):
            page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
        page.wait_for_timeout(500)
        page.click('.tab-button[data-tab="processing"]')
        page.click("#advancedToolsDetails > summary")
        page.click("#joinDetails > summary")
        with page.expect_response(lambda r: r.url.endswith("/join/check")):
            page.set_input_files("#joinFile", str(second))
        page.wait_for_selector(".join-pair")
        assert page.input_value(".join-column-first") == ""
        assert page.is_disabled("#joinApply")
        page.select_option(".join-column-first", "island")
        with page.expect_response(lambda r: r.url.endswith("/join/check")):
            page.select_option(".join-column-second", "code")
        page.wait_for_selector(".join-check-table")
        assert _table(page)["First file rows with a match"].startswith("0 of ")
        assert "No row matches." in page.inner_text(".join-notes")
        assert page.is_disabled("#joinApply")
        assert session.errors == []
    finally:
        session.close()


OVERFLOW = """() => {
    const width = document.documentElement.clientWidth;
    const out = [];
    for (const e of document.querySelectorAll('#joinCard *')) {
        if (!e.offsetParent) continue;
        const r = e.getBoundingClientRect();
        const name = e.id || e.className || e.tagName;
        if (r.width > 0 && r.right > width + 2) out.push(name + ' ' + Math.round(r.right));
    }
    return { sideways: document.documentElement.scrollWidth > width + 2, out: [...new Set(out)].slice(0, 40) };
}"""


def test_the_join_card_fits_a_narrow_window_and_lists_no_empty_note(browser, base_url, tmp_path):  # noqa: F811
    long_name = "x" * 150 + " ünïcödé (mg/L)"
    first = tmp_path / "first.csv"
    rows = "\n".join(f"{i},{i * 1.5},{i * 2}" for i in range(1, 41))
    first.write_text(f"id,{long_name},y\n{rows}\n", encoding="utf-8")
    second = tmp_path / "second.csv"
    second.write_text(
        "id,added_" + "y" * 120 + "\n" + "\n".join(f"{i},1" for i in range(2, 41)) + "\n", encoding="utf-8"
    )
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        page.evaluate("() => { const b = document.getElementById('startModelingButton'); if (b) b.click(); }")
        page.set_input_files("#file", str(first))
        with page.expect_response(lambda r: r.url.endswith("/upload")):
            page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
        page.wait_for_timeout(500)
        page.click('.tab-button[data-tab="processing"]')
        page.click("#advancedToolsDetails > summary")
        page.click("#joinDetails > summary")
        with page.expect_response(lambda r: r.url.endswith("/join/check")):
            page.set_input_files("#joinFile", str(second))
        page.wait_for_selector(".join-check-table")
        page.click(".join-match-details > summary")
        # One row of the first file has no match, so the region has one sentence.
        notes = page.evaluate("() => [...document.querySelectorAll('.join-match-details li')].map(e => e.textContent)")
        assert len(notes) == 1 and "1 row of the first file has no match" in notes[0], notes
        markers = page.evaluate(
            "() => [...document.querySelectorAll('.join-match-details *')]"
            ".filter(e => getComputedStyle(e).display === 'list-item')"
            ".map(e => e.tagName + ':' + e.textContent.trim().length)"
        )
        assert markers == [f"LI:{len(notes[0])}"], markers
        if os.environ.get("DIGITERRA_SHOT_DIR"):
            page.locator("#joinCheck").screenshot(path=os.path.join(os.environ["DIGITERRA_SHOT_DIR"], "join_notes.png"))
        # The matching column of the first file is the long name.
        page.select_option(".join-column-first", long_name)
        page.wait_for_timeout(500)
        for width in (1280, 760, 420):
            page.set_viewport_size({"width": width, "height": 860})
            page.wait_for_timeout(300)
            found = page.evaluate(OVERFLOW)
            assert not found["sideways"] and not found["out"], (width, found)
        # The sentence of the join and the download button also fit the narrow window.
        with page.expect_response(lambda r: r.url.endswith("/join/apply")) as applied:
            page.click("#joinApply")
        assert applied.value.status == 200
        page.wait_for_timeout(500)
        found = page.evaluate(OVERFLOW)
        assert not found["sideways"] and not found["out"], found
        if os.environ.get("DIGITERRA_SHOT_DIR"):
            page.locator("#joinCard").screenshot(path=os.path.join(os.environ["DIGITERRA_SHOT_DIR"], "join_420.png"))
    finally:
        session.close()


def _upload(page, path):
    page.evaluate("() => { const b = document.getElementById('startModelingButton'); if (b) b.click(); }")
    page.set_input_files("#file", str(path))
    with page.expect_response(lambda r: r.url.endswith("/upload")):
        page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
    page.wait_for_timeout(500)


def test_the_reason_of_a_column_is_on_the_page_once(browser, base_url, tmp_path):  # noqa: F811
    """The server names the column with 007, and the sheet has the reason at the column."""
    first = tmp_path / "sites.csv"
    rows = "".join(f"{i:03d},{6 + (i % 7) / 10},{i * 2}\n" for i in range(1, 296))
    first.write_text("site,ph,flow\n" + rows, encoding="utf-8")
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        _upload(page, first)
        assert page.is_hidden("#sheetNotes") and page.is_hidden("#uploadNotes")
        page.click("#sheetNextOdd")
        assert page.inner_text("#sheetReason").startswith("site has numbers with a zero in front, such as 001")
    finally:
        session.close()
    # A file with nothing to check has no button and no reason.
    session = Session(browser, base_url, intercept=False)
    try:
        _upload(session.page, os.path.join(EXAMPLES, "penguins.csv"))
        session.page.wait_for_selector("#sheetBox tbody td")
        assert session.page.is_hidden("#sheetNotes") and session.page.is_hidden("#sheetNextOdd")
        assert session.page.inner_text("#sheetReason") == ""
    finally:
        session.close()


def test_the_rule_for_repeated_values_is_hidden_when_no_value_repeats(browser, base_url, tmp_path):  # noqa: F811
    second = tmp_path / "islands.csv"
    second.write_text("island,area_km2\nBiscoe,59\nDream,6.5\nTorgersen,0.2\n", encoding="utf-8")
    session = Session(browser, base_url, intercept=False)
    try:
        page = session.page
        _upload(page, os.path.join(EXAMPLES, "penguins.csv"))
        page.click('.tab-button[data-tab="processing"]')
        page.click("#advancedToolsDetails > summary")
        page.click("#joinDetails > summary")
        # No value of the second file is known yet, so the rule is not on the page.
        assert page.is_hidden("#joinRepeatedDiv")
        with page.expect_response(lambda r: r.url.endswith("/join/check")):
            page.set_input_files("#joinFile", str(second))
        page.wait_for_selector(".join-check-table")
        counts = _table(page)
        assert "Values repeated in the second file" not in counts, counts
        assert counts["Rows of the joined table"] != "Select a rule for repeated values", counts
        assert page.is_hidden("#joinRepeatedDiv")
        assert not page.is_disabled("#joinApply")
    finally:
        session.close()

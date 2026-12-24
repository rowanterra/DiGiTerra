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
        assert session.visible("joinCard") == "visible"
        assert page.evaluate("() => document.getElementById('joinDetails').open") is False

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
        page.select_option("#joinRepeated", "first")
        assert _table(page)["Rows of the joined table"] == "292"
        page.select_option("#joinKeep", "all")
        assert _table(page)["Rows of the joined table"] == "344"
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
        assert page.inner_text("#joinDownload button") == "Joined Table CSV"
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

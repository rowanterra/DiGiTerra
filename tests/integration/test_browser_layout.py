"""Browser test: texts and buttons of the page do not cover each other, get cut off, or break inside a word."""

import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import EXAMPLES, Session, base_url, browser  # noqa: E402, F401

LINE_COUNT = """(e) => { const range = document.createRange(); range.selectNodeContents(e);
    return new Set([...range.getClientRects()].filter((b) => b.width > 2).map((b) => Math.round(b.top))).size; }"""


@pytest.fixture()
def page(browser, base_url):  # noqa: F811
    session = Session(browser, base_url, intercept=False)
    session.page.set_viewport_size({"width": 1280, "height": 860})
    yield session.page
    assert session.errors == []
    session.close()


def _one_line_per_cell(box):
    lines = box.evaluate(f"(e) => [...e.querySelectorAll('th, td')].filter((c) => c.textContent).map({LINE_COUNT})")
    assert lines and set(lines) == {1}, lines


def _example(page, button):
    page.click("#tryExampleMenu")
    page.click(button)
    page.wait_for_function("() => typeof uploadedFileName === 'string' && uploadedFileName.length > 0")
    page.wait_for_selector("#narrativeNext:not(.hidden)")


def _to_modeling(page):
    for tab in ("processing", "model-preprocessing", "modeling"):
        page.click("#narrativeNext")
        page.wait_for_selector(f'#narrativeNav .tab-button.active[data-tab="{tab}"]')


def _gap_above_the_zip_button(page):
    return page.evaluate(
        """() => { const shown = [...document.querySelectorAll('#narrativeNav button')].filter((b) => b.offsetParent);
        return document.getElementById('railResultsButton').getBoundingClientRect().top
            - Math.max(...shown.map((b) => b.getBoundingClientRect().bottom)); }"""
    )


def test_the_zip_button_covers_no_page_of_the_sidebar(page):
    _example(page, "#tryRegressionExample")
    with_continue = _gap_above_the_zip_button(page)
    assert 4 <= with_continue <= 16
    _to_modeling(page)
    # No run yet, so this page has no button that continues.
    assert page.locator("#narrativeNext:not(.hidden)").count() == 0
    assert 4 <= _gap_above_the_zip_button(page) <= 24


def test_a_bold_word_in_a_definition_of_core_concepts_stays_in_its_line(page):
    page.click("#documentationButton")
    page.evaluate("() => { document.getElementById('doc-validation-details').open = true; }")
    display = "(q) => [...document.querySelectorAll(q)].map((e) => getComputedStyle(e).display)"
    assert set(page.evaluate(display, ".doc-concept-item > p strong")) == {"inline"}
    assert set(page.evaluate(display, ".doc-concept-item > strong")) == {"block"}


def test_units_and_decimal_places_of_advanced_are_two_boxes_side_by_side(page):
    _example(page, "#tryRegressionExample")
    _to_modeling(page)
    page.check("#advancedMode", force=True)
    page.wait_for_selector("#advancedUnitName", state="visible")
    units, places = (page.locator(q).bounding_box() for q in ("#advancedUnitName", "#advancedSigfig"))
    assert abs(units["y"] - places["y"]) <= 1
    assert places["x"] - (units["x"] + units["width"]) >= 8


def test_the_list_of_runs_scrolls_and_a_column_name_breaks_only_after_an_underscore(page):
    _example(page, "#tryExampleButton")
    _to_modeling(page)
    page.click("#processButton")
    page.wait_for_selector("#ClassifierResultDiv .run-history", timeout=240000)
    page.evaluate("() => { document.querySelector('#ClassifierResultDiv .run-history details').open = true; }")
    box = page.locator("#ClassifierResultDiv .run-history .run-rows__scroll")
    _one_line_per_cell(box)
    assert "6 features; " in box.locator("tbody td").last.inner_text()

    page.evaluate("""() => document.querySelector('.tab-button[data-tab="historic"]').click()""")
    page.click("#whatIfDetails > summary")
    page.wait_for_selector("#whatIfPrediction")
    names = page.evaluate(
        """() => [...document.querySelectorAll('.what-if-row:not(.what-if-head) .what-if-name')].map((label) => {
            const parts = [...label.childNodes].filter((n) => n.nodeType === 3);
            const lines = parts.map((n) => { const r = document.createRange(); r.selectNodeContents(n);
                return new Set([...r.getClientRects()].map((b) => Math.round(b.top))).size; });
            return [label.textContent, Math.max(...lines), label.scrollWidth <= label.clientWidth + 1]; })"""
    )
    assert {"bill_length_mm", "flipper_length_mm"} <= {n[0] for n in names}
    assert all(lines == 1 and fits for _, lines, fits in names), names


MODEL_LISTS = {
    "#tryRegressionExample": "advancedNModels",
    "#tryExampleButton": "advancedClassModels",
    "#tryClusteringExample": "advancedClModels",
}


@pytest.mark.parametrize("example", MODEL_LISTS)
def test_the_description_of_each_model_is_one_line(page, example):
    _example(page, example)
    _to_modeling(page)
    page.check("#advancedMode", force=True)
    select = "#" + MODEL_LISTS[example]
    page.wait_for_selector(select, state="visible")
    models = page.evaluate(
        "(q) => [...document.querySelectorAll(q + ' option')].map((o) => o.value).filter((v) => v)", select
    )
    assert len(models) >= 12
    lines = {}
    for model in models:
        page.select_option(select, model)
        page.wait_for_function(
            """(m) => !ESTIMATOR_FIELD_MODELS.includes(m)
                || document.querySelector('#advancedEstimatorFields:not(.hidden) .field-note')""",
            arg=model,
        )
        for note in page.locator("[id^='advanced'][id$='Fields'] > .field-note").all():
            if note.is_visible():
                lines[model, note.inner_text()] = note.evaluate(LINE_COUNT)
    assert len(lines) >= 9
    # The note of TabICL has the size of its download and is longer.
    assert {k: n for k, n in lines.items() if n != 1 and not k[0].startswith("TabICL")} == {}


def test_each_hidden_layer_has_its_number_beside_its_box(page):
    _example(page, "#tryRegressionExample")
    _to_modeling(page)
    page.check("#advancedMode", force=True)
    page.select_option("#advancedNModels", "MLP")
    boxes = page.locator("#advancedMLPFields .layer-sizes")
    boxes.wait_for(state="visible")
    assert boxes.locator("label").all_inner_texts() == ["Layer 1", "Layer 2", "Layer 3"]
    for number in (1, 2, 3):
        label = boxes.locator("label").nth(number - 1).bounding_box()
        box = page.locator(f"#advancedHidden_layer_sizes{number}").bounding_box()
        assert label["y"] < box["y"] + box["height"] / 2 < label["y"] + label["height"]
        assert label["x"] + label["width"] < box["x"]


def test_the_label_of_c_says_what_c_is(page):
    _example(page, "#tryRegressionExample")
    _to_modeling(page)
    page.check("#advancedMode", force=True)
    page.select_option("#advancedNModels", "SVM")
    label = page.locator("label[for='advancedC']")
    label.wait_for(state="visible")
    assert label.inner_text() == "C (Error Penalty)"
    # The accepted values are in the explanation of a setting, not in its label.
    names = page.locator("#advancedOptimizationForm [id$='Fields'] label").all_text_contents()
    assert len(names) > 300
    assert [n for n in names if "float" in n or "int " in n or n.strip().endswith(":")] == []
    gamma = page.locator("label[for='advancedGamma']").bounding_box()
    assert gamma["y"] + gamma["height"] <= page.locator("#advancedGamma").bounding_box()["y"]


def test_the_blanks_and_zeros_of_data_exploration_fit_their_lines(page):
    _example(page, "#tryExampleButton")
    page.click("#narrativeNext")
    page.click("#corrForm details > summary")
    page.wait_for_selector("#exploreImputeStrategy", state="visible")
    kept = {"dropMissing": "none", "imputeStrategy": "none", "dropZero": "none", "zeroHandle": "drop"}
    assert page.evaluate("() => exploreCleaning()") == kept
    actions = {"exploreImputeStrategy": "exploreDropMissing", "exploreZeroHandle": "exploreDrop0"}
    for action, columns in actions.items():
        assert not page.locator(f"#{columns}").is_visible()
        page.select_option(f"#{action}", "mean")
        assert page.locator(f"#{columns}").is_visible()
        above, below = (page.locator(f"#{name}").bounding_box()["y"] for name in (action, columns))
        assert above < below
        for name in (columns, action):
            assert page.locator(f"label[for='{name}']").evaluate(LINE_COUNT) == 1
            # The longest choice is narrower than the space for the text in the box.
            spare = page.locator(f"#{name}").evaluate(
                """(e) => { const style = getComputedStyle(e), pen = document.createElement('canvas').getContext('2d');
                pen.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
                const longest = Math.max(...[...e.options].map((o) => pen.measureText(o.text).width));
                return e.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight) - longest; }"""
            )
            assert spare >= 0, name
    page.select_option("#exploreDropMissing", "all")
    with page.expect_request(lambda r: "correlation" in r.url.lower() and r.method == "POST") as sent:
        page.click("#corrForm button[type=submit]")
    body = sent.value.post_data_json
    assert [body[k] for k in kept] == ["all", "mean", "indicator", "mean"]


def test_the_boxes_of_model_preprocessing_start_at_one_edge(page):
    _example(page, "#tryRegressionExample")
    for _ in range(2):
        page.click("#narrativeNext")
    page.wait_for_selector("#outputType1", state="visible")
    page.evaluate("() => document.querySelectorAll('.preprocess-change').forEach((b) => b.offsetParent && b.click())")
    page.wait_for_selector("#seedValue", state="visible")
    boxes = ("scaler", "targetTransform", "trainSize", "groupSplitColumn", "scoreByColumn", "seedValue")
    edges = {name: page.locator(f"#{name}").bounding_box()["x"] for name in boxes}
    assert max(edges.values()) - min(edges.values()) <= 1, edges


def test_a_long_target_name_and_the_hint_for_the_example_file_stay_inside_their_boxes(page, tmp_path):
    """The mine drainage table is not in the repository, so a table with its header is made here."""
    rng = np.random.default_rng(4)
    names = ["pH", *(f"log10_{e}_ugL" for e in ("Fe", "Mn", "SO4", "Al", "REE"))]
    table = pd.DataFrame(rng.normal(3, 1, (80, 6)).round(3), columns=names)
    table.insert(0, "Site", [f"Site {i}" for i in range(80)])
    table.insert(0, "Study", "Made up")
    table.to_csv(tmp_path / "drainage.csv", index=False)
    page.click("#startModelingButton")
    page.set_input_files("#file", str(tmp_path / "drainage.csv"))
    page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
    page.wait_for_selector("#narrativeNext:not(.hidden)")
    _to_modeling(page)
    page.check("#advancedMode", force=True)
    page.select_option("#advancedNModels", label="Extra Trees")
    page.click("#advancedOptimizationSubmitButton")
    page.wait_for_selector(".run-history", timeout=120000)
    page.evaluate("() => { document.querySelector('.run-history details').open = true; }")
    box = page.locator(".run-history .run-rows__scroll")
    _one_line_per_cell(box)
    # The box scrolls with the keyboard, inside the panel, and the model stays in view.
    page.wait_for_function("() => document.querySelector('.run-history .run-rows__scroll').tabIndex === 0")
    assert box.get_attribute("aria-label") == "Runs of this session (1), table"
    model = box.locator("tbody th")
    box.focus()
    page.keyboard.press("End")
    for _ in range(40):
        page.keyboard.press("ArrowRight")
    page.wait_for_function(
        "() => { const e = document.querySelector('.run-history .run-rows__scroll');"
        " return e.scrollLeft > 0 && e.scrollWidth - e.clientWidth - e.scrollLeft < 2; }"
    )
    assert abs(model.bounding_box()["x"] - box.bounding_box()["x"]) <= 1
    assert page.evaluate("() => document.documentElement.scrollWidth - innerWidth") <= 0

    # The downloads are on one line, with the button of the share window in the heading.
    tops = page.locator(".download-row:visible .export-button:visible").evaluate_all(
        "(b) => b.map((e) => Math.round(e.getBoundingClientRect().top))"
    )
    assert len(tops) >= 4 and len(set(tops)) == 1, tops
    assert page.locator(".performance-head .share-model-button:visible").count() == 1

    # The line over the downloads names each button that the zip leaves out.
    note = page.locator(".all-downloads-note").inner_text()
    assert note.startswith("For all of these except Model ZIP, click Download Latest Results (.zip)")
    with page.expect_download() as saved:
        page.click("#railResultsButton")
    with zipfile.ZipFile(saved.value.path()) as archive:
        assert {"model_performance.xlsx", "visualizations.pdf", "model_card.html"} <= set(archive.namelist())

    page.click('#narrativeNav .tab-button[data-tab="historic"]')
    hint, button = page.locator("#presetInferenceNote"), page.locator("#uploadPredictDFButton button[type=submit]")
    # The form is on the page as soon as the server has answered that the session has a model.
    hint.wait_for(state="visible")
    text, above = hint.bounding_box(), button.bounding_box()
    assert abs(text["x"] - above["x"]) <= 1 and text["y"] - above["y"] - above["height"] >= 4
    assert hint.evaluate(LINE_COUNT) == 1


FONT = """(q) => { const s = getComputedStyle(document.querySelector(q));
    return [s.fontFamily, s.fontSize, s.fontWeight]; }"""


def test_the_zip_button_has_the_font_of_the_button_that_continues(page):
    _example(page, "#tryRegressionExample")
    for dark in (False, True):
        page.evaluate("(on) => document.body.classList.toggle('dark-mode', on)", dark)
        assert page.evaluate(FONT, "#railResultsButton") == page.evaluate(FONT, "#narrativeNext")

    page.goto(page.url.split("#")[0].rstrip("/") + "/guided")
    page.set_input_files("#file", f"{EXAMPLES}/diabetes.csv")
    page.click("#uploadForm button[type=submit]")
    page.wait_for_selector("#railNext:not(.hidden)")
    assert page.evaluate(FONT, "#railZip") == page.evaluate(FONT, "#railNext")
    weights = page.evaluate(
        "() => [...document.querySelectorAll('.actions button, #predictBtn')]"
        ".map((b) => getComputedStyle(b).fontWeight)"
    )
    assert set(weights) == {"600"}

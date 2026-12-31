"""Browser tests: column names in messages, the copy button of the code, and the shared model part of Inference."""

import os
import re

from tests.integration.test_browser_advanced import (  # noqa: F401
    EXAMPLES,
    base_url,
    browser,
    live_session,
    session,
)

NAMES_HTML = "([message, names]) => columnNamesHtml(message, names)"


def _badges(page, message, names):
    html = page.evaluate(NAMES_HTML, [message, names])
    return re.findall(r'<code class="column-name">(.*?)</code>', html), html


def test_a_quoted_column_name_is_drawn_as_code(session):  # noqa: F811
    p = session.page
    assert _badges(p, "The column 'sex' is in text format.", ["sex"])[0] == ["sex"]
    # A name with a quote or with markup is matched whole and escaped.
    names, html = _badges(p, "The column 'driver's <b>age</b>' has a blank.", ["driver's <b>age</b>"])
    assert names == ["driver&#39;s &lt;b&gt;age&lt;/b&gt;"]
    assert "<b>" not in html
    # The words before the quotes name a column that the page does not know.
    assert _badges(p, "The columns 'a', 'b' and 'c' have one value.", [])[0] == ["a", "b", "c"]
    # A cell value, a file name and an apostrophe are no column names.
    for message in ("Cells such as '7' are numbers.", "The file 'x.csv' is empty.", "the model's score isn't known"):
        names, html = _badges(p, message, ["7", "s score isn"])
        assert names == [], html
    assert "<img" not in _badges(p, "<img src=x onerror=alert(1)>", [])[1]
    assert not session.errors, session.errors


def test_cell_values_after_such_as_are_no_column_names(session):  # noqa: F811
    p = session.page
    message = (
        "The column 'x' has 3 cells that are not numbers, such as 'y', 'driver's' and 'z'. The column 'y' has none."
    )
    assert _badges(p, message, ["x", "y", "z"])[0] == ["x", "y"]
    assert _badges(p, "Rows repeat (values such as 'y', 'z'). Select 'z'.", ["y", "z"])[0] == ["z"]
    assert not session.errors, session.errors


def test_a_direction_character_in_a_name_turns_no_other_text(session):  # noqa: F811
    p = session.page
    name = "ab\u202ecd"
    badges, html = _badges(p, f"The column '{name}' is in text format, and '{name}x' is not.", [name])
    # The badge keeps the name for a copy. The other text of the message loses the character.
    assert badges == [name]
    assert html.count("\u202e") == 1
    ordered = p.evaluate(
        """(html) => {
            const line = document.createElement('p');
            line.style.cssText = 'position:fixed;top:0;left:0;white-space:nowrap';
            line.innerHTML = html;
            document.body.appendChild(line);
            const text = line.lastChild;
            const left = (i) => {
                const range = document.createRange();
                range.setStart(text, i);
                range.setEnd(text, i + 1);
                return range.getBoundingClientRect().left;
            };
            const out = left(1) < left(4) && left(4) < left(10);
            line.remove();
            return out;
        }""",
        html,
    )
    assert ordered
    assert not session.errors, session.errors


def test_the_preprocessing_page_says_that_a_column_is_in_text_format(session):  # noqa: F811
    p = session.page
    with p.expect_response(lambda r: r.url.endswith("/upload")):
        p.click("#tryExampleMenu")
        p.click("#tryExampleButton")
    p.wait_for_timeout(1500)
    p.evaluate("() => showTab('model-preprocessing')")
    line = p.locator(".preprocess-finding", has_text="in text format")
    line.wait_for(timeout=10000)
    assert "The columns island and sex are in text format and" in " ".join(line.inner_text().split())
    assert line.locator("code.column-name").all_inner_texts() == ["island", "sex"]
    assert not session.errors, session.errors


def test_a_column_of_number_codes_is_not_called_text(session):  # noqa: F811
    p = session.page
    p.evaluate("() => document.getElementById('startModelingButton').click()")
    p.set_input_files("#file", os.path.join(EXAMPLES, "diabetes_example.csv"))
    with p.expect_response(lambda r: r.url.endswith("/upload")):
        p.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
    p.wait_for_timeout(500)
    p.evaluate("() => moveToModelPreprocess()")
    p.select_option("#outputType1", "Numeric")
    p.fill("#indicators", "A-J")
    p.fill("#predictors", "K")
    p.press("#predictors", "Tab")
    line = p.locator(".preprocess-finding", has_text="few different whole numbers")
    line.wait_for(timeout=10000)
    assert "The column sex has few different whole numbers and" in " ".join(line.inner_text().split())
    assert p.locator(".preprocess-finding", has_text="in text format").count() == 0
    assert "will be read as numeric" in " ".join(line.inner_text().split())
    assert p.input_value("#transformerColumn") == "" and p.input_value("#useTransformer") == "No"

    def change(field, value):
        p.evaluate(
            """([id, value]) => { const el = document.getElementById(id); el.value = value;
            el.dispatchEvent(new Event('change', {bubbles: true})); }""",
            [field, value],
        )

    def features(columns, encoded):
        change("indicators", columns)
        p.wait_for_timeout(1000)
        assert p.input_value("#transformerColumn") == encoded, columns
        assert p.input_value("#useTransformer") == ("Yes" if encoded else "No"), columns

    # A choice of categories stays when the features change, and so does a later choice of numbers (2026-12-29).
    change("useTransformer", "Yes")
    change("transformerColumn", "B")
    assert "will be read as categories" in " ".join(line.inner_text().split())
    features("A-E", "B")
    features("A, C", "")
    features("A-J", "B")
    change("useTransformer", "No")
    assert "will be read as numeric" in " ".join(line.inner_text().split())
    features("A-E", "")
    assert not session.errors, session.errors


def test_yes_after_no_names_the_text_columns_again(session):  # noqa: F811
    """After No and a change of the features the field was empty, and Yes left it empty (2026-12-29)."""
    p = session.page
    p.evaluate("() => document.getElementById('startModelingButton').click()")
    p.set_input_files("#file", os.path.join(EXAMPLES, "penguins.csv"))
    with p.expect_response(lambda r: r.url.endswith("/upload")):
        p.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
    p.wait_for_timeout(500)
    p.evaluate("() => moveToModelPreprocess()")

    def change(field, value):
        p.evaluate(
            """([id, value]) => { const el = document.getElementById(id); el.value = value;
            el.dispatchEvent(new Event('change', {bubbles: true})); }""",
            [field, value],
        )

    change("outputType1", "Numeric")
    change("indicators", "B-E, G")
    change("predictors", "F")
    p.locator(".preprocess-finding", has_text="in text format").wait_for(timeout=10000)
    assert p.input_value("#transformerColumn") == "B, G"
    change("useTransformer", "No")
    change("indicators", "B-D, G")
    p.wait_for_timeout(1000)
    assert p.input_value("#transformerColumn") == ""
    change("useTransformer", "Yes")
    assert p.input_value("#transformerColumn") == "B, G"
    change("indicators", "B-E, G")
    p.wait_for_timeout(1000)
    assert p.input_value("#transformerColumn") == "B, G" and p.input_value("#useTransformer") == "Yes"
    assert not session.errors, session.errors


def test_the_stratify_column_follows_a_new_target(session):  # noqa: F811
    p = session.page
    p.evaluate("() => document.getElementById('startModelingButton').click()")
    p.set_input_files("#file", os.path.join(EXAMPLES, "penguins.csv"))
    with p.expect_response(lambda r: r.url.endswith("/upload")):
        p.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
    p.wait_for_timeout(500)
    p.evaluate("() => moveToModelPreprocess()")
    p.select_option("#outputType1", "Classifier")

    def column_after(field, value):
        p.evaluate(
            """([id, value]) => { const el = document.getElementById(id); el.value = value;
            el.dispatchEvent(new Event('change', {bubbles: true})); }""",
            [field, value],
        )
        p.wait_for_timeout(1000)
        return p.input_value("#specificVariableSelect")

    column_after("indicators", "C-F")
    assert column_after("predictors", "A") == "A"
    assert column_after("predictors", "G") == "G"
    # A column that is not the target is a choice, and it stays.
    column_after("specificVariableSelect", "B")
    assert column_after("predictors", "A") == "B"
    assert not session.errors, session.errors


def test_copy_all_code_and_no_shared_model_part_after_a_run(live_session):  # noqa: F811
    s = live_session
    p = s.page
    s.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
    p.select_option("#simpleNModels", "Linear")
    p.click("#processButton", force=True)
    button = p.locator(".run-code-copy")
    button.wait_for(timeout=180000)
    # The region is closed, and one press copies all of the code.
    assert p.evaluate("() => document.querySelector('.run-code-region').open") is False
    p.evaluate(
        """() => { window.copied = null;
        navigator.clipboard.writeText = (t) => { window.copied = t; return Promise.resolve(); }; }"""
    )
    button.click()
    button.click()
    assert button.inner_text() == "Copied"
    assert p.evaluate("() => window.copied === document.querySelector('.run-code-text').textContent")
    p.wait_for_timeout(2800)
    assert button.inner_text() == "Copy All Code"
    # No clipboard at all: the code is selected for the copy keys.
    p.evaluate(
        """() => { navigator.clipboard.writeText = () => Promise.reject(new Error('no'));
        document.execCommand = () => false; }"""
    )
    button.click()
    p.wait_for_timeout(200)
    assert "Ctrl+C" in button.inner_text()
    assert "import pandas" in p.evaluate("() => String(window.getSelection())")

    # Inference with a model of this session has no part for a model file.
    p.evaluate("() => showTab('historic')")
    p.wait_for_timeout(1000)
    assert p.is_visible("#uploadPredictDf")
    assert p.is_hidden("#sharedModelPanel")
    # This server does not open model files, so the welcome screen has no button for one.
    p.reload()
    p.wait_for_load_state("networkidle")
    assert p.is_visible("#tryExampleMenu")
    assert p.is_hidden("#openSharedModelButton")
    assert not s.errors, s.errors

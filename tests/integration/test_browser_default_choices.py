"""Browser tests: the choices that the pages make at the start, and the fields that change them."""

import json

import numpy as np
import pandas as pd
import pytest

from tests.integration.test_browser_advanced import (  # noqa: F401
    Session,
    base_url,
    browser,
    live_session,
    send_file,
    session,
)
from tests.integration.test_browser_preprocess_settings import _set

ROWS = 60


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    """A table with -999 in five cells of two columns."""
    rng = np.random.default_rng(11)
    x = rng.gamma(2, 3, (ROWS, 3)).round(3)
    frame = pd.DataFrame({"iron": x[:, 0], "sulfate": x[:, 1], "calcium": x[:, 2]})
    frame["acidity"] = (2 * x[:, 0] + x[:, 1] + rng.normal(size=ROWS)).round(3)
    frame.loc[[3, 9, 20], "iron"] = -999
    frame.loc[[1, 50], "sulfate"] = -999
    path = tmp_path_factory.mktemp("codes") / "codes.csv"
    frame.to_csv(path, index=False)
    return str(path)


def _upload_guided(p, base, path):
    p.goto(base + "/guided")
    p.set_input_files("#file", path)
    p.click("#uploadForm button[type=submit]")
    p.wait_for_function("() => document.getElementById('uploadStatus').textContent.includes('rows')")
    # The list of models is a second answer of the server, and it can come later.
    p.wait_for_function("() => document.getElementById('model').value")


def test_guided_scales_the_models_that_need_it_and_keeps_a_choice(session, base_url, table):  # noqa: F811
    p = session.page
    _upload_guided(p, base_url, table)
    p.evaluate("() => document.querySelectorAll('section.step').forEach((s) => s.classList.add('current'))")
    values = {}
    for model in p.eval_on_selector_all("#model option", "els => els.map(e => e.value).filter(Boolean)"):
        p.select_option("#model", model)
        values[model] = p.input_value("#scaler")
    assert values["RF"] == "none" and values["SVM"] == "standard" and values["Lasso"] == "standard", values
    p.select_option("#model", "SVM")
    p.select_option("#scaler", "robust")
    p.select_option("#model", "RF")
    assert p.input_value("#scaler") == "robust"
    assert not session.errors, session.errors


def test_guided_sends_the_scaler_and_the_reading_of_the_codes(browser, base_url, table):  # noqa: F811
    session = Session(browser, base_url, intercept=False)  # noqa: F811
    try:
        p = session.page
        _upload_guided(p, base_url, table)
        assert "Step 3 has a choice for it" in p.text_content("#uploadStatus")
        p.evaluate("() => document.querySelectorAll('section.step').forEach((s) => s.classList.add('current'))")
        p.select_option("#model", "SVM")
        assert p.is_visible("#numberCodesBox")
        p.select_option("#numberCodes", "blank")
        with p.expect_request("**/process") as sent:
            p.evaluate("() => document.getElementById('runBtn').click()")
        body = json.loads(sent.value.post_data)
        assert body["scaler"] == "standard" and body["numberCodes"] == "blank"
        p.wait_for_function(
            "() => document.getElementById('result').textContent.includes('read these cells as blanks')", timeout=90_000
        )
        assert not session.errors, session.errors
    finally:
        session.close()


def _open_preprocess(p, path):
    p.evaluate("() => { const b = document.getElementById('startModelingButton'); if (b) b.click(); }")
    before = p.evaluate("() => window.uploadSerial || 0")
    p.set_input_files("#file", path)
    with p.expect_response(lambda r: r.url.endswith("/upload")):
        send_file(p)
    p.wait_for_function("n => (window.uploadSerial || 0) > n", arg=before)
    p.wait_for_timeout(500)
    p.evaluate("() => { if (window.moveToModelPreprocess) moveToModelPreprocess(); }")
    p.select_option("#outputType1", "Numeric")
    for field, letters in (("indicators", "A-C"), ("predictors", "D")):
        p.fill(f"#{field}", letters)
        p.dispatch_event(f"#{field}", "change")
    p.wait_for_selector("#preprocessNumberCodes")


def test_model_preprocessing_has_the_choice_for_the_codes(browser, base_url, table):  # noqa: F811
    session = Session(browser, base_url, intercept=False)  # noqa: F811
    try:
        p = session.page
        _open_preprocess(p, table)
        assert p.input_value("#preprocessNumberCodes") == "number"
        assert p.locator("#blankRowsSentence").count() == 0
        _set(p, "preprocessNumberCodes", "blank")
        p.wait_for_function(
            "() => /^5 rows have a blank/.test((document.getElementById('blankRowsSentence') || {}).textContent || '')"
        )
        assert p.input_value("#preprocessNumberCodes") == "blank"
        with p.expect_response(lambda r: r.url.endswith("/preprocess")):
            p.click("#narrativeNext")
        session.select_advanced("advancedNModels", "RF")
        with p.expect_request(lambda r: r.url.endswith("/process") and r.method == "POST") as sent:
            p.click("#advancedOptimizationSubmitButton", force=True)
        assert sent.value.post_data_json["numberCodes"] == "blank"
        p.wait_for_function(
            "() => document.body.textContent.includes('The run read these cells as blanks')", timeout=120_000
        )
        assert not session.errors, session.errors
        # Another file starts with the numbers as numbers.
        _open_preprocess(p, table)
        assert p.evaluate("() => numberCodesChoice()") == "number"
        # The page draws the line again after the check of the new file.
        p.wait_for_function("() => document.getElementById('preprocessNumberCodes').value === 'number'")
    finally:
        session.close()


def test_automl_keeps_all_rows_until_a_person_selects_the_removal(browser, base_url):  # noqa: F811
    session = Session(browser, base_url)  # noqa: F811
    try:
        p = session.page
        session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
        p.evaluate("() => document.getElementById('automlMode').click()")
        for intensity in ("quick", "medium", "long"):
            _set(p, "automlIntensity", intensity)
            assert p.text_content("#automlDisplayOutlier").strip() == "None"
        _set(p, "automlOutlierMethod", "IsolationForest")
        assert "Isolation Forest" in p.text_content("#automlDisplayOutlier")
    finally:
        session.close()

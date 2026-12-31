"""Browser test: What If on the Inference page predicts a row set with a slider.

The regression example is trained through the routes. The region is opened, a slider is
moved past the range of the column, and the page shows another prediction and the mark.
Skipped automatically when Playwright or the browser is unavailable.
"""

from tests.integration.test_browser_advanced import browser  # noqa: F401
from tests.integration.test_browser_shared_model import (
    REQUEST,
    TRAIN,
    _page,
    _start,
    _wait_for_the_run,
)

EDGE = "(e, value) => { e.value = String(value); e.dispatchEvent(new Event('input', { bubbles: true })); }"
MOVE = "e => { e.value = e.max; e.dispatchEvent(new Event('input', { bubbles: true })); }"


def test_a_slider_changes_the_prediction_and_marks_a_value_outside_the_range(browser, tmp_path):  # noqa: F811
    proc, url = _start(tmp_path)
    try:
        page, errors = _page(browser, url)
        page.click("#tryExampleMenu")
        page.click("#tryRegressionExample")
        page.wait_for_function("() => typeof uploadedFileName === 'string' && uploadedFileName.length > 0")
        assert page.evaluate(TRAIN, REQUEST) == [200, 202]
        _wait_for_the_run(page)
        page.evaluate("() => document.querySelector('.tab-button[data-tab=\"historic\"]').click()")
        page.wait_for_selector("#whatIfPanel", state="visible")
        assert page.is_hidden("#whatIfBody")
        page.click("#whatIfDetails > summary")
        page.wait_for_selector("#whatIfPrediction")
        assert page.locator(".what-if-row:not(.what-if-head)").count() == 10
        assert page.locator(".what-if-slider[type=range]").count() == 10
        start = page.inner_text("#whatIfPrediction")
        assert page.inner_text(".what-if-start .field-note") == (
            "The sliders start at the column medians, and the prediction updates after each change."
        )
        assert start.endswith(" score") and page.locator("#whatIfCaution").count() == 0
        assert page.locator(".what-if-mark:not(.hidden)").count() == 0
        page.wait_for_selector(".what-if-chart")

        # bmi to the end of its slider, which is past the largest value of the file.
        page.locator(".what-if-slider[type=range]").nth(2).evaluate(MOVE)
        page.wait_for_selector("#whatIfCaution")
        assert (
            "Outside the range of the model development file: bmi, so the prediction is an extrapolation."
            in page.inner_text("#whatIfCaution")
        )
        assert page.inner_text("#whatIfPrediction") != start
        assert page.locator(".what-if-mark:not(.hidden)").count() == 1
        assert page.input_value("#whatIfCurveColumn") == "bmi"
        assert "Start row: " + start in page.inner_text(".what-if-result")

        # A typed value moves the slider, and Reset gives the start prediction again.
        page.fill("#whatIfValue0", "60")
        assert page.locator(".what-if-slider[type=range]").nth(0).input_value() == "60"
        page.click("#whatIfReset")
        page.wait_for_function("(text) => document.getElementById('whatIfPrediction').innerText === text", arg=start)
        page.wait_for_function("() => !document.getElementById('whatIfCaution')")

        # The values of a file row, with the measured target of the row.
        page.fill("#whatIfFileRow", "5")
        page.click("#whatIfUseRow")
        page.wait_for_function("() => document.querySelector('.what-if-result').innerText.includes('file row 5')")
        assert "Measured in file row 5: progression " in page.inner_text(".what-if-result")
        assert page.inner_text(".what-if-start .field-note") == (
            "The sliders start at the values of file row 5, and the prediction updates after each change."
        )
        page.fill("#whatIfValue2", "")
        page.wait_for_function("() => !document.querySelector('.what-if-error').classList.contains('hidden')")
        assert page.inner_text(".what-if-error") == "Each column needs a value."
        # No earlier prediction stays under the error.
        assert page.locator("#whatIfPrediction").count() == 0

        # A slider at the smallest or the largest value of its column is inside the range.
        page.click("#whatIfReset")
        page.wait_for_selector("#whatIfPrediction")
        fields = page.evaluate("async () => (await (await fetch('/what-if')).json())")
        for index, field in enumerate(fields["inputs"]):
            for edge in (field["min"], field["max"]):
                page.locator(".what-if-slider[type=range]").nth(index).evaluate(EDGE, edge)
        assert page.locator(".what-if-mark:not(.hidden)").count() == 0
        tiny = {"min": 0.1000000001, "max": 0.123456789}
        at = "([value, field]) => whatIfSliderValue({ value: String(value), step: '0.000117283945' }, field)"
        assert page.evaluate(at, [0.10000001, tiny]) == "0.1000000001"
        assert page.evaluate(at, [0.12345, tiny]) == "0.123456789"
        assert page.evaluate(at, [0.11, tiny]) == "0.11"

        # Another tab trains a model with other columns. The region reads the fields again.
        assert page.evaluate(TRAIN, dict(REQUEST, indicators=[0, 1, 2, 3])) == [200, 202]
        for _ in range(120):
            if page.evaluate("async () => (await (await fetch('/what-if')).json()).token") != fields["token"]:
                break
            page.wait_for_timeout(1000)
        page.fill("#whatIfValue0", "60")
        page.wait_for_function("() => document.querySelectorAll('.what-if-row:not(.what-if-head)').length === 4")
        page.wait_for_selector("#whatIfPrediction")
        assert page.is_hidden(".what-if-error")
        assert not errors
    finally:
        proc.kill()

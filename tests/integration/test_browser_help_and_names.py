"""Browser tests: every setting has an explanation, and a long file name leaves the settings in view.

Skipped automatically when Playwright or the browser is unavailable.
"""

from pathlib import Path

from tests.integration.test_browser_advanced import browser  # noqa: F401
from tests.integration.test_browser_shared_model import _page, _start

ROOT = Path(__file__).resolve().parents[2]

# These controls state in their own words what they do, or the page writes them and does not show them.
EXPLAINED_BY_THEIR_WORDS = {
    "automlMode",
    "simpleMode",
    "advancedMode",
    "joinIgnoreCase",
    "sharePlots",
    "unitToggle",
    "automlUnitToggle",
    "advancedUnitToggle",
    "dropMissing",
    "drop0",
}
# A box without a label of its own belongs to the label or the heading before it.
EXPLAINED_BY_ANOTHER_LABEL = {
    "hidden_layer_sizes2",
    "advancedHidden_layer_sizes2",
    "advancedHidden_layer_sizes3",
    "advancedClass_hidden_layer_sizes2",
    "advancedClass_hidden_layer_sizes3",
    "hidden_layer_sizes3",
    "Class_hidden_layer_sizes2",
    "Class_hidden_layer_sizes3",
    "missScopeInd",
    "missScopeTgt",
    "missScopeAll",
    "zeroScopeInd",
    "zeroScopeTgt",
    "zeroScopeAll",
}

WITHOUT_HELP = """() => [...document.querySelectorAll('input, select, textarea')]
    .filter((c) => c.type !== 'hidden' && c.type !== 'file' && !c.name.endsWith('EntryMode'))
    .filter((c) => !c.getAttribute('aria-describedby'))
    .filter((c) => {
        const label = (c.id && document.querySelector('label[for="' + CSS.escape(c.id) + '"]')) || c.closest('label');
        return !(label && (label.matches('.tipword') || label.querySelector('.tipword')));
    })
    // The switch of More options shows more settings, and each of them has an explanation.
    .filter((c) => !(c.closest('.toggle-container') && /Slider$/.test(c.id)))
    .map((c) => c.id || c.name)"""


def test_every_setting_has_an_explanation(browser, tmp_path):  # noqa: F811
    proc, url = _start(tmp_path)
    try:
        page, errors = _page(browser, url)
        page.wait_for_function("() => document.querySelectorAll('.tipword').length > 500")
        missing = set(page.evaluate(WITHOUT_HELP)) - EXPLAINED_BY_THEIR_WORDS - EXPLAINED_BY_ANOTHER_LABEL
        assert missing == set()
        for heading in ("Missing values (blanks)", "Zeros"):
            assert page.locator(".field-label-block .tipword", has_text=heading).count() == 1
        # "Accepts: float." alone does not explain a setting.
        bare = (
            "() => [...document.querySelectorAll('.tip')].map((t) => t.textContent).filter((t) => /^Accepts/.test(t))"
        )
        assert page.evaluate(bare) == []
        assert not errors, errors
    finally:
        proc.terminate()


def test_a_long_file_name_takes_three_lines_of_the_selections(browser, tmp_path):  # noqa: F811
    proc, url = _start(tmp_path)
    content = (ROOT / "examples" / "diabetes.csv").read_bytes()
    try:
        for name in ("a_long_name_" + "x" * 180 + ".csv", "Site 12 water " * 14 + ".csv"):
            page, errors = _page(browser, url)
            page.set_input_files("#file", files=[{"name": name, "mimeType": "text/csv", "buffer": content}])
            page.evaluate("() => document.querySelector('#file').form.requestSubmit()")
            shown = page.locator(".narrative-item-data strong")
            shown.wait_for(timeout=30000)
            line = page.evaluate("(e) => parseFloat(getComputedStyle(e).lineHeight) || 20", shown.element_handle())
            assert shown.bounding_box()["height"] <= 3.2 * line + 2
            # The whole name stays in the page, for a copy and as the title.
            assert shown.text_content() == name == shown.get_attribute("title")
            assert not errors, errors
    finally:
        proc.terminate()

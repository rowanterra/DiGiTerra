"""Browser tests: a setting is on the page only when it applies, and the names and starting settings stay."""

import csv
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")

from python_scripts.model_registry import MODEL_NAMES  # noqa: E402
from tests.integration.test_browser_advanced import base_url, browser  # noqa: E402, F401
from tests.integration.test_browser_layout import _example, _to_modeling, page  # noqa: E402, F401

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _shown(page, *ids):  # noqa: F811
    return [name for name in ids if page.locator(f"#{name}").is_visible()]


def test_advanced_shows_a_detail_only_for_the_choice_that_reads_it(page):  # noqa: F811
    _example(page, "#tryRegressionExample")
    _to_modeling(page)
    page.check("#advancedMode", force=True)
    page.wait_for_selector("#featureSelectionMethod", state="visible")
    details = (
        "featureSelectionK",
        "advancedSplitColumn",
        "searchCVFolds",
        "searchNIter",
        "advancedCrossValidationFolds",
    )
    assert _shown(page, *details) == []
    for control, value, expected in (
        ("featureSelectionMethod", "SelectKBest", ["featureSelectionK"]),
        ("featureSelectionMethod", "SelectFromModel", []),
        ("advancedSplitMethod", "group", ["advancedSplitColumn"]),
        ("advancedSplitMethod", "random", []),
        ("hyperparameterSearch", "grid", ["searchCVFolds"]),
        ("hyperparameterSearch", "bayesian", ["searchCVFolds", "searchNIter"]),
        ("hyperparameterSearch", "none", []),
        ("advancedCrossValidationType", "ShuffleSplit", ["advancedCrossValidationFolds"]),
    ):
        page.select_option(f"#{control}", value)
        page.wait_for_function(
            """([ids, expected]) => ids.filter((i) => document.getElementById(i).offsetParent)
                .join() === expected.join()""",
            arg=[list(details), expected],
        )
    # A value that the browser refuses would stop the form without a message once its box is hidden.
    page.fill("#advancedCrossValidationFolds", "99")
    page.select_option("#advancedCrossValidationType", "None")
    page.wait_for_function("() => document.getElementById('advancedCrossValidationFolds').value === '5'")


def test_automl_leaves_the_cross_validation_of_advanced_as_it_was(page):  # noqa: F811
    """A look at AutoML turned on K-Fold with 5 folds in Advanced (2026-12-30)."""
    _example(page, "#tryRegressionExample")
    _to_modeling(page)
    for kind, folds in (("None", "5"), ("ShuffleSplit", "7")):
        page.check("#advancedMode", force=True)
        page.wait_for_selector("#advancedCrossValidationType", state="visible")
        page.select_option("#advancedCrossValidationType", kind)
        if kind != "None":
            page.fill("#advancedCrossValidationFolds", folds)
        page.check("#automlMode", force=True)
        page.wait_for_selector("#automlIntensity", state="visible")
        page.check("#advancedMode", force=True)
        page.wait_for_selector("#advancedCrossValidationType", state="visible")
        assert page.input_value("#advancedCrossValidationType") == kind
        assert page.input_value("#advancedCrossValidationFolds") == folds


def test_clustering_has_no_settings_that_need_a_target(page):  # noqa: F811
    _example(page, "#tryClusteringExample")
    _to_modeling(page)
    page.check("#advancedMode", force=True)
    page.wait_for_selector("#outlierMethod", state="visible")
    needs_target = ("featureSelectionMethod", "hyperparameterSearch", "advancedCrossValidationType")
    assert _shown(page, *needs_target) == []
    assert "Clustering has no target" in page.inner_text("#advancedClusterNote")
    page.goto(page.url.split("#")[0].rstrip("/") + "/guided")
    page.wait_for_selector("#file")
    assert not page.locator("#clusterNote").is_visible()


def test_target_transform_shows_for_a_numeric_target_only(page):  # noqa: F811
    _example(page, "#tryRegressionExample")
    for _ in range(2):
        page.click("#narrativeNext")
    page.wait_for_selector("#outputType1", state="visible")
    row = "() => getComputedStyle(document.getElementById('targetTransform').closest('[data-show-when]')).display"
    assert page.evaluate(row) != "none"
    page.select_option("#outputType1", "Classifier")
    page.wait_for_function(f"() => ({row})() === 'none'")


def test_the_run_list_uses_the_model_names_of_the_page(page):  # noqa: F811
    names = page.evaluate(
        """() => Object.fromEntries(['simpleNModels', 'simpleClassModels', 'simpleClModels', 'advancedNModels',
            'advancedClassModels', 'advancedClModels'].flatMap((id) =>
            [...(document.getElementById(id)?.options || [])].filter((o) => o.value)
                .map((o) => [o.value, o.textContent.trim()])))"""
    )
    assert len(names) >= 69
    assert {k: MODEL_NAMES.get(k) for k in names} == names


def test_guided_asks_about_detection_limits_only_for_a_file_that_has_them(page, tmp_path):  # noqa: F811
    page.goto(page.url.split("#")[0].rstrip("/") + "/guided")
    page.wait_for_selector("#file")
    assert not page.locator("#detectionLimitRule").is_visible()
    with (EXAMPLES / "diabetes.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.reader(source))
    for row in rows[1:40]:
        row[4] = "<100"
    censored = tmp_path / "censored.csv"
    with censored.open("w", encoding="utf-8", newline="") as target:
        csv.writer(target).writerows(rows)
    page.set_input_files("#file", str(censored))
    page.click("#uploadForm button[type=submit]")
    page.wait_for_selector("#detectionLimitRule", state="visible", timeout=30000)

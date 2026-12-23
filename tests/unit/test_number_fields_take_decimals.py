"""A number field for a decimal setting accepts a decimal.

A number field with no step accepts whole numbers only. The alpha fields of Ridge,
Lasso and ElasticNet had no step, so the browser refused 0.5 with "the two nearest
valid values are 0 and 1" and the form did not send (found 2026-12-22).
"""

import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# Parts of a field id that name a setting with a decimal value. NAlphas and NSubsamples are counts.
DECIMAL_NAME = re.compile(
    r"alpha(?!s)|tol$|eta0|gamma|epsilon|l1_?ratio|learn|subsample(?!s)|fraction|damping|threshold|bandwidth"
    r"|momentum|smoothing|coef0|impurity|reg_covar|testsize|trainsize|quantilequantile",
    re.IGNORECASE,
)

# Number fields with no step. Each takes whole numbers only.
WHOLE_NUMBER_FIELDS = {
    "quantiles",
    "seedValue",
    "min_samples_split",
    "min_samples_leaf",
    "Class_min_samples_split",
    "Class_min_samples_leaf",
    "advancedMin_samples_split",
    "advancedMin_samples_leaf",
    "advancedClass_min_samples_split",
    "advancedClass_min_samples_leaf",
    "Gaun_components",
    "sigfig",
    "advancedSigfig",
    "automlSigfig",
    "featureSelectionK",
    "searchCVFolds",
    "searchNIter",
    "advancedCrossValidationFolds",
    # guided page
    "featureK",
    "cvFolds",
}


class _NumberFields(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = []

    def handle_starttag(self, tag, attrs):
        found = dict(attrs)
        if tag == "input" and found.get("type") == "number":
            self.fields.append(found)


def _fields(template):
    parser = _NumberFields()
    parser.feed((ROOT / "templates" / template).read_text(encoding="utf-8"))
    assert parser.fields
    return parser.fields


def _takes_decimals(field) -> bool:
    step = field.get("step")
    if step == "any":
        return True
    try:
        return step is not None and float(step) < 1
    except ValueError:
        return False


@pytest.mark.parametrize("template", ["index.html", "guided.html"])
def test_a_field_for_a_decimal_setting_has_a_step_that_takes_decimals(template):
    refused = [
        field.get("id")
        for field in _fields(template)
        if DECIMAL_NAME.search(field.get("id", "")) and not _takes_decimals(field)
    ]
    assert refused == []


@pytest.mark.parametrize("template", ["index.html", "guided.html"])
def test_a_field_with_no_step_is_a_listed_whole_number_field(template):
    """A new decimal field with no step fails here until it gets a step."""
    unlisted = [
        field.get("id")
        for field in _fields(template)
        if field.get("step") is None and field.get("id") not in WHOLE_NUMBER_FIELDS
    ]
    assert unlisted == []


def test_the_alpha_fields_and_eta0_take_a_value_below_one():
    by_id = {field.get("id"): field for field in _fields("index.html")}
    for name in (
        "RidgeAlpha",
        "LassoAlpha",
        "ENAlpha",
        "advancedRidgeAlpha",
        "advancedLassoAlpha",
        "advancedENAlpha",
        "eta0",
    ):
        assert by_id[name].get("step") == "any", name
        assert float(by_id[name].get("min", "0")) <= 0, name


def test_the_guided_page_takes_the_test_fractions_and_seeds_that_the_server_takes():
    by_id = {field.get("id"): field for field in _fields("guided.html")}
    assert float(by_id["testSize"]["step"]) <= 0.01
    assert float(by_id["testSize"]["max"]) == 0.90
    assert int(by_id["seed"]["max"]) == 2**32 - 1

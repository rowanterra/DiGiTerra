"""Browser test: the optional network models are listed on the Advanced form, and a typed setting is sent.

Runs headless Chromium through Playwright against a live app instance. Skipped when
Playwright, the browser or PyTorch is unavailable.
"""

import os

import pytest

from python_scripts.nn import torch_installed
from python_scripts.nn.tabicl_models import tabicl_installed
from tests.integration.test_browser_advanced import Session, base_url, browser  # noqa: F401

pytestmark = pytest.mark.skipif(not torch_installed(), reason="PyTorch is not installed (requirements-nn.txt)")
# TabICL is in the lists when the tabicl package is installed too.
TABICL = tabicl_installed()


@pytest.fixture
def session(browser, base_url):  # noqa: F811
    s = Session(browser, base_url)
    yield s
    s.close()


def test_the_advanced_list_offers_the_networks_and_sends_a_typed_setting(session):
    page = session.page
    session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
    groups = page.evaluate(
        """() => Array.from(document.querySelectorAll('#advancedNModels optgroup[data-nn-models] option'))
            .map((o) => [o.value, o.textContent])"""
    )
    expected = [["TorchMLP", "Neural Network (PyTorch)"], ["TorchResNet", "Residual Network (PyTorch)"]]
    assert groups == expected + ([["TabICL", "TabICL 2 (pretrained)"]] if TABICL else [])
    for select_id in ("simpleNModels", "automlNModels"):
        assert page.evaluate("(id) => document.querySelector('#' + id + ' option[value=TorchMLP]') === null", select_id)
    session.select_advanced("advancedNModels", "TorchMLP")
    page.wait_for_selector("#advancedEstimator_layer_width", state="visible")
    note = page.inner_text("#advancedEstimatorFields .field-note")
    assert note == "The network trains on the CPU. Default values are in gray."
    assert page.get_attribute("#advancedEstimator_layer_width", "placeholder") == "128"
    assert page.evaluate("() => document.getElementById('advancedEstimator_random_state') === null")
    page.fill("#advancedEstimator_layer_width", "32")
    page.dispatch_event("#advancedEstimator_layer_width", "change")
    shot = os.environ.get("DIGITERRA_NN_SCREENSHOT")
    if shot:
        page.locator("#advancedEstimatorFields").scroll_into_view_if_needed()
        page.screenshot(path=shot, full_page=False)
    payload = session.submit_advanced()
    assert payload["models"] == "TorchMLP"
    assert payload["estimatorParams"] == {"layer_width": 32}
    assert not session.errors, session.errors


def test_the_classification_list_offers_the_network_classifiers(session):
    session.upload_and_preprocess("iris.csv", "Classifier", "A-D", "E")
    values = session.page.evaluate(
        """() => Array.from(document.querySelectorAll('#advancedClassModels optgroup[data-nn-models] option'))
            .map((o) => o.value)"""
    )
    assert values == ["TorchMLP_classifier", "TorchResNet_classifier"] + (["TabICL_classifier"] if TABICL else [])
    assert not session.errors, session.errors


@pytest.mark.skipif(not TABICL, reason="tabicl is not installed (requirements-nn.txt)")
def test_the_advanced_list_offers_tabicl_with_its_note_and_sends_the_number_of_passes(session):
    page = session.page
    session.upload_and_preprocess("diabetes.csv", "Numeric", "A-J", "K")
    label = page.evaluate("() => document.querySelector('#advancedNModels optgroup[data-nn-models]').label")
    assert label == "Neural Networks and TabICL (optional install)"
    for select_id in ("simpleNModels", "automlNModels"):
        assert page.evaluate("(id) => document.querySelector('#' + id + ' option[value=TabICL]') === null", select_id)
    session.select_advanced("advancedNModels", "TabICL")
    page.wait_for_selector("#advancedEstimator_n_estimators", state="visible")
    note = page.inner_text("#advancedEstimatorFields .field-note")
    assert "pretrained model" in note and "huggingface.co" in note and "contains the training rows" in note
    assert page.get_attribute("#advancedEstimator_n_estimators", "placeholder") == "8"
    assert page.evaluate("() => document.getElementById('advancedEstimator_random_state') === null")
    page.fill("#advancedEstimator_n_estimators", "4")
    page.dispatch_event("#advancedEstimator_n_estimators", "change")
    shot = os.environ.get("DIGITERRA_TABICL_SCREENSHOT")
    if shot:
        page.locator("#advancedEstimatorFields").scroll_into_view_if_needed()
        page.screenshot(path=shot, full_page=False)
    payload = session.submit_advanced()
    assert payload["models"] == "TabICL"
    assert payload["estimatorParams"] == {"n_estimators": 4}
    assert not session.errors, session.errors

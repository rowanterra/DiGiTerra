"""Browser test: the optional network models are listed on the Advanced form, and a typed setting is sent.

Runs headless Chromium through Playwright against a live app instance. Skipped when
Playwright, the browser or PyTorch is unavailable.
"""

import os

import pytest

from python_scripts.nn import torch_installed
from tests.integration.test_browser_advanced import Session, base_url, browser  # noqa: F401

pytestmark = pytest.mark.skipif(not torch_installed(), reason="PyTorch is not installed (requirements-nn.txt)")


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
    assert groups == [["TorchMLP", "Neural Network (PyTorch)"], ["TorchResNet", "Residual Network (PyTorch)"]]
    for select_id in ("simpleNModels", "automlNModels"):
        assert page.evaluate("(id) => document.querySelector('#' + id + ' option[value=TorchMLP]') === null", select_id)
    session.select_advanced("advancedNModels", "TorchMLP")
    page.wait_for_selector("#advancedEstimator_layer_width", state="visible")
    note = page.inner_text("#advancedEstimatorFields .field-note")
    assert "TorchMLPRegressor settings" in note and "CPU" in note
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
    assert values == ["TorchMLP_classifier", "TorchResNet_classifier"]
    assert not session.errors, session.errors

"""The results offer the graphics that the run has, and a new file or new features empty the category field."""

import os

import pytest

pytest.importorskip("playwright.sync_api")

from tests.integration.test_browser_advanced import EXAMPLES, Session, base_url, browser  # noqa: E402, F401

OFFERED = "() => [...document.querySelectorAll('#clusterImageSelector2 option')].map((o) => o.value)"
BROKEN = "() => [...document.querySelectorAll('.result-graphic')].filter((i) => !i.complete || !i.naturalWidth).length"


@pytest.fixture
def session(browser, base_url):  # noqa: F811
    s = Session(browser, base_url, intercept=False)
    yield s
    s.close()


def _cluster(session, model):
    page = session.page
    session.select_advanced("advancedClModels", model)
    page.click("#advancedOptimizationSubmitButton", force=True)
    page.wait_for_selector("#AdvancedClusterResultDiv #clusterGraphic2", state="attached", timeout=120000)
    page.wait_for_function("() => document.querySelectorAll('.result-graphic').length === 2", timeout=10000)
    page.wait_for_load_state("networkidle")
    assert page.evaluate(BROKEN) == 0


@pytest.mark.parametrize("model, has_test_map", [("kmeans", True), ("dbscan", False)])
def test_a_cluster_run_offers_the_graphics_that_it_has(session, model, has_test_map):
    session.upload_and_preprocess("iris_clustering_example.csv", "Cluster", "A-D", "")
    _cluster(session, model)
    offered = session.page.evaluate(OFFERED)
    assert ("cluster_pca_test" in offered) == has_test_map and "cluster_sizes" in offered
    first, second = (session.page.input_value(f"#clusterImageSelector{n}") for n in ("", "2"))
    assert first == "cluster_pca_train" and second != first


def test_a_cluster_run_with_one_feature_shows_no_broken_picture(session):
    session.upload_and_preprocess("iris_clustering_example.csv", "Cluster", "A", "")
    _cluster(session, "kmeans")
    assert not [name for name in session.page.evaluate(OFFERED) if "pca" in name]


def test_the_category_field_follows_the_file_and_the_features(session):
    page = session.page
    page.evaluate("() => document.getElementById('startModelingButton').click()")
    page.set_input_files("#file", os.path.join(EXAMPLES, "penguins.csv"))
    with page.expect_response(lambda r: r.url.endswith("/upload")):
        page.evaluate("() => document.getElementById('uploadForm').requestSubmit()")
    page.wait_for_timeout(500)
    page.evaluate("() => moveToModelPreprocess()")
    page.select_option("#outputType1", "Numeric")
    names = page.evaluate("() => window.uploadedColumnNames")
    letter = [chr(65 + i) for i in range(len(names))]
    text = next(letter[i] for i, n in enumerate(names) if n in ("island", "sex", "species"))
    numbers = [letter[i] for i, n in enumerate(names) if n.endswith(("_mm", "_g"))]
    field = "(wanted) => document.getElementById('transformerColumn').value === wanted"

    def choose(columns):
        page.fill("#indicators", ", ".join(columns))
        page.dispatch_event("#indicators", "change")
        page.fill("#predictors", numbers[-1])
        page.dispatch_event("#predictors", "change")

    choose([text, numbers[0]])
    page.wait_for_function(field, arg=text, timeout=10000)
    choose(numbers[:2])
    page.wait_for_function(field, arg="", timeout=10000)
    assert page.input_value("#useTransformer") == "No"

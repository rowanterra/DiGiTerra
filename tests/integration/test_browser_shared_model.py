"""Browser test: a model shared from one copy of the app opens in a second copy with no data.

Two app instances run with separate support folders, so each has its own signing key,
as two computers have. The sender trains the regression example, writes the file with
Share This Model, and the recipient opens it from the welcome screen and predicts.
Skipped automatically when Playwright or the browser is unavailable.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile

import pytest

from python_scripts.reporting.bundle import SHARE_REVEALS
from tests.integration.test_browser_advanced import (  # noqa: F401
    ROOT,
    _free_port,
    browser,
)

EXAMPLES = os.path.join(ROOT, "examples")
REQUEST = dict(
    hyperparameters={},
    nonreq=False,
    scaler="standard",
    units="score",
    sigfig=3,
    seedValue=33,
    testSize="0.20",
    stratifyBool=False,
    dropMissing="rows",
    imputeStrategy="none",
    dropZero="none",
    quantileBinDict={"quantile": 0, "bin": 0, "binsLabel": ""},
    useTransformer="No",
    transformerCols=[],
    filename="diabetes_example.csv",
    crossValidationType="None",
    modelingMode="simple",
    indicators=list(range(10)),
    predictors=[10],
    models="Linear",
    outputType="Numeric",
)
TRAIN = """async (d) => {
    const post = (url, body) => fetch(url, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const prepared = await post('/preprocess', { ...d, stratify: 0 });
    const started = await post('/process', d);
    window.startedRun = (await started.json()).session_id;
    return [prepared.status, started.status];
}"""


def _wait_for_the_run(page):
    """Read the progress of the run to its end.

    The model of a run is in the session some seconds before the run ends, and until then the
    app refuses another run. A wait for the model alone failed on a slow computer (2026-12-28).
    """
    last = page.evaluate("""async () => {
        const stream = await (await fetch('/progress/' + window.startedRun)).text();
        return JSON.parse(stream.trim().split('\\n\\n').pop().replace('data: ', ''));
    }""")
    assert last.get("type") == "result" and "error" not in last["data"], last


def _start(support, other_bundles=True):
    port = _free_port()
    env = dict(
        os.environ,
        DIGITERRA_APP_SUPPORT_DIR=str(support),
        DIGITERRA_OUTPUT_DIR=str(support / "vis"),
        DIGITERRA_PORT=str(port),
        DIGITERRA_ALLOW_BUNDLE_IMPORT="1",
        MPLBACKEND="Agg",
    )
    if other_bundles:
        env["DIGITERRA_ALLOW_OTHER_BUNDLES"] = "1"
    proc = subprocess.Popen(
        [sys.executable, os.path.join(ROOT, "app.py")],
        cwd=ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(60):
        try:
            urllib.request.urlopen(url + "/", timeout=1)
            return proc, url
        except Exception:
            time.sleep(0.5)
    proc.kill()
    pytest.skip("app did not start")


@pytest.fixture(scope="module")
def two_apps(tmp_path_factory):
    sender, sender_url = _start(tmp_path_factory.mktemp("sender"))
    recipient, recipient_url = _start(tmp_path_factory.mktemp("recipient"))
    yield sender_url, recipient_url
    sender.kill()
    recipient.kill()


def _page(browser, url):  # noqa: F811
    context = browser.new_context(accept_downloads=True, viewport={"width": 1280, "height": 900})
    page = context.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url + "/")
    page.wait_for_load_state("networkidle")
    return page, errors


@pytest.mark.parametrize("width", [1920, 1280, 390])
def test_the_three_buttons_of_the_welcome_page_have_one_size(browser, two_apps, width):  # noqa: F811
    page, _ = _page(browser, two_apps[1])
    page.set_viewport_size({"width": width, "height": 860})
    page.wait_for_selector("#openSharedModelButton", state="visible")
    found = page.evaluate(
        "() => ['startModelingButton', 'tryExampleMenu', 'openSharedModelButton'].map(id => {"
        " const e = document.getElementById(id), box = e.getBoundingClientRect(), look = getComputedStyle(e);"
        " return [Math.round(box.width), Math.round(box.height), look.borderTopWidth, look.fontSize].join(' '); })"
    )
    assert len(set(found)) == 1, found
    page.context.close()


def test_a_shared_model_opens_from_the_welcome_screen_and_predicts(browser, two_apps, tmp_path):  # noqa: F811
    sender_url, recipient_url = two_apps

    page, errors = _page(browser, sender_url)
    page.click("#tryExampleMenu")
    page.click("#tryRegressionExample")
    page.wait_for_function("() => typeof uploadedFileName === 'string' && uploadedFileName.length > 0")
    assert page.evaluate(TRAIN, REQUEST) == [200, 202]
    _wait_for_the_run(page)
    # The results panel of this page was not drawn by the two requests above, so the
    # test adds the button that the results panel draws.
    page.evaluate(
        "() => { const b = document.createElement('button'); b.className = 'export-button share-model-button';"
        " b.textContent = 'Share This Model'; document.body.appendChild(b); b.click(); }"
    )
    page.wait_for_selector("#sharePopup", state="visible")
    page.click(".share-contents summary")
    page.wait_for_selector("#shareReveals li")
    assert page.locator("#shareReveals li").count() == len(SHARE_REVEALS)
    assert page.is_hidden("#shareRowsWarning")
    page.fill("#shareNote", "Progression score. For teaching.")
    page.fill("#shareSender", "Field lab")
    stated = page.inner_text("#shareSenderCode")
    assert "Sender code of this copy: " in stated, (
        f"the dialog states no sender code ({stated!r}); the cryptography package of requirements.txt signs the file"
    )
    code = stated.split("Sender code of this copy: ")[1][:24]
    assert len(code.replace("-", "")) == 20
    needs = page.inner_text("#shareNeeds")
    assert needs.startswith("The recipient needs DiGiTerra ") and "model_card.html" in needs
    with page.expect_download() as download:
        page.click("#shareDownloadLink")
    path = tmp_path / "shared.zip"
    download.value.save_as(path)
    assert download.value.suggested_filename == "digiterra_Linear_shared_model.zip"
    with zipfile.ZipFile(path) as z:
        assert sorted(z.namelist()) == ["manifest.json", "model.skops", "model_card.html", "model_card.json"]
        assert json.loads(z.read("manifest.json"))["share"]["note"] == "Progression score. For teaching."
        card = z.read("model_card.html").decode("utf-8")
    assert (
        code in card and "How to open this model" in card and "age, sex, bmi, bp, tc, ldl, hdl, tch, ltg, glu" in card
    )

    # In the desktop window the Save dialog of the app saves the file and answers the page.
    page.evaluate(
        """() => { window.calls = []; window.answers = [{ saved: false, cancelled: true }, { saved: true }];
        window.pywebview = { api: { save_file: (...names) => {
            window.calls.push(names.slice(0, 2)); return Promise.resolve(window.answers.shift()); } } }; }"""
    )
    page.click("#shareDownloadLink")
    page.wait_for_function("() => window.calls.length === 1")
    page.wait_for_timeout(200)
    assert page.is_visible("#sharePopup"), "a cancelled save leaves the dialog open"
    page.click("#shareDownloadLink")
    page.wait_for_selector("#sharePopup", state="hidden")
    assert page.inner_text("#saveNotice .save-notice-text") == "The model file was saved."
    assert page.evaluate("() => window.calls") == [["model_bundle.zip", "digiterra_Linear_shared_model.zip"]] * 2
    # Model ZIP and the blank template go through the same Save dialog.
    for href, call in (
        ("/export-bundle", ["model_bundle.zip", "digiterra_Linear_bundle.zip"]),
        ("/model-template.csv", ["model_template.csv", "digiterra_Linear_template.csv"]),
    ):
        page.evaluate(
            """(href) => { window.calls = []; window.answers = [{ saved: true, message: 'Saved ' + href }];
            const link = document.createElement('a'); link.id = 'madeFile'; link.href = href;
            document.body.appendChild(link); link.click(); link.remove(); }""",
            href,
        )
        page.wait_for_function("() => window.calls.length === 1")
        assert page.evaluate("() => window.calls") == [call]
        page.wait_for_function(
            "(t) => document.querySelector('.save-notice-text').textContent === t", arg="Saved " + href
        )
        # The file is in the session folder, where the Save dialog reads it.
        assert page.request.get(sender_url + "/download/" + call[0]).status == 200
    page.evaluate("() => { delete window.pywebview; }")

    # Inference has no part for a model file, because this session trained a model.
    page.evaluate("() => showTab('historic')")
    page.wait_for_timeout(1000)
    assert page.is_visible("#uploadPredictDf")
    assert page.is_hidden("#sharedModelPanel")
    # The welcome screen still opens one, and the part stays after the state is read again.
    page.reload()
    page.wait_for_load_state("networkidle")
    page.click("#openSharedModelButton")
    page.wait_for_timeout(1500)
    assert page.is_visible("#sharedModelPanel")
    assert page.is_hidden("#sharePopup")
    assert not errors

    page, errors = _page(browser, recipient_url)
    page.click("#openSharedModelButton")
    page.wait_for_selector("#sharedModelPanel", state="visible")
    # No model in the session: the prediction upload is not offered.
    assert page.is_hidden("#uploadPredictDf")
    page.set_input_files("#bundleFile", str(path))
    page.wait_for_selector("#openSharedModelConfirm")
    # The note, the target and the sender are in view, and the other parts open on a click.
    short = page.inner_text("#sharedModelPreview")
    assert "Progression score. For teaching." in short and "Not confirmed, because sender code" in short
    assert "R² (test set)" not in short and "18 to 42.2" not in short
    for part in page.locator("#sharedModelPreview details > summary").all():
        part.click()
    text = page.inner_text("#sharedModelPreview")
    assert "Progression score. For teaching." in text
    assert "progression (score), a number for each new row" in text
    assert "From another copy of DiGiTerra" in text
    assert "R² (test set)" in text and "(validation)" not in text
    assert page.locator(".shared-model-columns tbody tr").count() == 10
    assert "18 to 42.2" in page.inner_text(".shared-model-columns")
    # The sender code in the summary is the code that the sender's dialog showed.
    assert f"sender code {code}" in text and "The file gives the name Field lab," in text
    page.fill("#trustSenderName", "Rowan at the field lab")
    page.click("#trustSenderButton")
    page.wait_for_function(
        "() => document.getElementById('sharedModelPreview').innerText.includes('is on the trusted list')"
    )
    assert "Rowan at the field lab" in page.inner_text("#sharedModelPreview")
    page.click("#trustedSendersDetails > summary")
    page.wait_for_selector(".trusted-sender-remove")
    assert code in page.inner_text("#trustedSendersList")
    page.click("#openSharedModelConfirm")
    page.wait_for_selector("#loadedModelCard:not(.hidden)")
    assert page.is_visible("#uploadPredictDf")
    # The left rail names the model in use and keeps Inference open with no table.
    page.wait_for_selector("#narrativeDataBody .narrative-item-model")
    rail = page.inner_text("#narrativeDataBody")
    assert "LinearRegression" in rail and "Predicts progression from 10 feature columns." in rail
    assert page.is_enabled("#narrativeNav .tab-button[data-tab=historic]")
    assert page.is_disabled("#narrativeNav .tab-button[data-tab=modeling]")
    with page.expect_download() as download:
        page.click(".shared-model-template a")
    template = tmp_path / "template.csv"
    download.value.save_as(template)
    assert template.read_text(encoding="utf-8-sig").strip() == "age,sex,bmi,bp,tc,ldl,hdl,tch,ltg,glu"
    page.set_input_files("#predictFile", os.path.join(EXAMPLES, "diabetes_new.csv"))
    page.click("#uploadPredictDFButton button[type=submit]")
    page.wait_for_selector("#predictionResults:not(.hidden)")
    results = page.inner_text("#predictionResults")
    assert "Of the 20 predicted rows of diabetes_new.csv, 1 is unlike the model development data." in results
    # The model file has no training rows. The graphics use the ranges of the record and the new rows.
    assert "No graphic shows training rows because the model file has none." in results
    assert page.eval_on_selector_all("#inferenceGraphicSelect option", "o => o.map(x => x.value)") == [
        "ranges",
        "predictions",
        "measured",
    ]
    shots = os.environ.get("DIGITERRA_SCREENSHOT_DIR")
    for key in ("ranges", "predictions", "measured"):
        page.select_option("#inferenceGraphicSelect", key)
        page.wait_for_function(
            "k => { const i = document.getElementById('inferenceGraphic');"
            " return i.src.includes('file_model_' + k) && i.complete && i.naturalWidth > 0 && i.alt.length > 20 }",
            arg=key,
        )
        assert len(page.inner_text("#inferenceGraphicNote")) > 20
        if shots:
            page.locator("#predictionResults").screenshot(path=os.path.join(shots, f"file_model_{key}.png"))
    # A reload keeps the loaded model and its summary.
    page.reload()
    page.wait_for_load_state("networkidle")
    page.click("#openSharedModelButton")
    page.wait_for_selector("#loadedModelCard:not(.hidden)")
    page.wait_for_selector("#narrativeDataBody .narrative-item-model")
    assert not errors


def test_a_copy_without_the_switch_shows_the_summary_and_does_not_open_the_file(
    browser,  # noqa: F811
    two_apps,
    tmp_path_factory,
    tmp_path,
):
    sender_url, _ = two_apps
    page, _errors = _page(browser, sender_url)
    page.click("#tryExampleMenu")
    page.click("#tryRegressionExample")
    page.wait_for_function("() => typeof uploadedFileName === 'string' && uploadedFileName.length > 0")
    assert page.evaluate(TRAIN, REQUEST) == [200, 202]
    _wait_for_the_run(page)
    path = tmp_path / "shared.zip"
    path.write_bytes(page.request.get(sender_url + "/export-bundle?share=1").body())

    closed, closed_url = _start(tmp_path_factory.mktemp("closed"), other_bundles=False)
    try:
        page, errors = _page(browser, closed_url)
        page.click("#openSharedModelButton")
        page.set_input_files("#bundleFile", str(path))
        page.wait_for_selector(".shared-model-summary")
        assert page.locator("#openSharedModelConfirm").count() == 0
        assert "is not opened" in page.inner_text("#importBundleStatus")
        assert not errors
    finally:
        closed.kill()


def _share(page, tmp_path, name):
    """Write the model file of the run of `page` through Share This Model."""
    page.evaluate(
        "() => { const b = document.createElement('button'); b.className = 'export-button share-model-button';"
        " b.textContent = 'Share This Model'; document.body.appendChild(b); b.click(); }"
    )
    page.wait_for_selector("#sharePopup", state="visible")
    with page.expect_download() as download:
        page.click("#shareDownloadLink")
    path = tmp_path / name
    download.value.save_as(path)
    return path


def _open_and_predict(page, model_file, rows_file):
    """Open a model file in the recipient page, predict a file, and return the graphics of the page."""
    page.evaluate("() => showTab('historic')")
    page.wait_for_selector("#sharedModelPanel", state="visible")
    if not page.evaluate("() => document.getElementById('sharedModelDetails').open"):
        page.click("#sharedModelDetails > summary")
    page.set_input_files("#bundleFile", str(model_file))
    page.wait_for_selector("#openSharedModelConfirm")
    page.click("#openSharedModelConfirm")
    page.wait_for_function(
        "f => (document.getElementById('loadedModelCard').textContent || '').length > 0"
        " && !document.getElementById('openSharedModelConfirm')",
        arg=str(model_file),
    )
    page.wait_for_selector("#uploadPredictDf:not(.hidden)")
    return _predict_rows(page, rows_file)


def _predict_rows(page, rows_file):
    if page.is_hidden("#uploadPredictDFButton button[type=submit]"):
        page.click("#predictionResults button:has-text('Predict another file')")
    page.evaluate("() => { const r = document.getElementById('predictionResults'); r.innerHTML = ''; }")
    page.set_input_files("#predictFile", str(rows_file))
    page.click("#uploadPredictDFButton button[type=submit]")
    page.wait_for_selector("#inferenceGraphicSelect")
    out = {}
    shots = os.environ.get("DIGITERRA_SCREENSHOT_DIR")
    for key in page.eval_on_selector_all("#inferenceGraphicSelect option", "o => o.map(x => x.value)"):
        page.select_option("#inferenceGraphicSelect", key)
        page.wait_for_function(
            "k => { const i = document.getElementById('inferenceGraphic');"
            " return i.src.includes('file_model_' + k) && i.complete && i.naturalWidth > 0 }",
            arg=key,
        )
        out[key] = (
            page.get_attribute("#inferenceGraphic", "alt"),
            page.inner_text("#inferenceGraphicNote"),
            page.inner_text("#inferenceGraphicSelect option:checked"),
        )
        if shots:
            stem = os.path.splitext(os.path.basename(str(rows_file)))[0]
            page.locator("#predictionResults").screenshot(path=os.path.join(shots, f"{stem}_{key}.png"))
    assert "No graphic shows training rows because the model file has none." in page.inner_text("#predictionResults")
    return out


def test_class_and_cluster_models_from_a_file_draw_graphics_on_the_page(browser, two_apps, tmp_path):  # noqa: F811
    """A classifier and a cluster model trained in one copy, opened one after the other in a second copy."""
    import pandas as pd

    sender_url, recipient_url = two_apps
    files = {}
    for kind, button, request in (
        (
            "classes",
            "#tryExampleButton",
            dict(REQUEST, filename="penguins.csv", indicators=[2, 3, 4, 5], predictors=[0], units="",
                 models="Logistic_classifier", outputType="Classifier"),
        ),
        (
            "clusters",
            "#tryClusteringExample",
            dict(REQUEST, filename="iris_clustering_example.csv", indicators=[0, 1, 2, 3], predictors=[], units="",
                 models="kmeans", outputType="Cluster"),
        ),
    ):  # fmt: skip
        page, errors = _page(browser, sender_url)
        page.click("#tryExampleMenu")
        page.click(button)
        page.wait_for_function("() => typeof uploadedFileName === 'string' && uploadedFileName.length > 0")
        assert page.evaluate(TRAIN, request) == [200, 202], kind
        _wait_for_the_run(page)
        files[kind] = _share(page, tmp_path, f"{kind}.zip")
        assert not errors, errors
        page.context.close()

    new = pd.read_csv(os.path.join(EXAMPLES, "penguins_new.csv"))
    key = pd.read_csv(os.path.join(EXAMPLES, "penguins_new_key.csv"))
    with_classes = tmp_path / "penguins_with_species.csv"
    new.merge(key, on="row_id").to_csv(with_classes, index=False)
    far = tmp_path / "penguins_far.csv"
    new.assign(body_mass_g=new["body_mass_g"] * 3).to_csv(far, index=False)

    page, errors = _page(browser, recipient_url)
    page.click("#openSharedModelButton")
    drawn = _open_and_predict(page, files["classes"], os.path.join(EXAMPLES, "penguins_new.csv"))
    assert list(drawn) == ["ranges", "predictions"], drawn
    assert "training range of 4 features" in drawn["ranges"][0]
    assert "for each value of Predicted species" in drawn["predictions"][0]
    drawn = _predict_rows(page, with_classes)
    assert list(drawn) == ["ranges", "predictions", "measured"], drawn
    assert drawn["measured"][2] == "Predicted and measured classes"
    assert f"Count of {len(new)} new rows by measured and predicted species" == drawn["measured"][0]
    drawn = _predict_rows(page, far)
    assert list(drawn) == ["ranges", "predictions"], (
        "the table of an earlier file is not shown for a file without classes"
    )
    assert f"{len(new)} new rows have a value outside a training range" in drawn["ranges"][0]
    assert "red diamond" in drawn["ranges"][1]

    # A second model file in the same session: the graphics are of the cluster model.
    drawn = _open_and_predict(page, files["clusters"], os.path.join(EXAMPLES, "iris_clustering_new.csv"))
    assert list(drawn) == ["ranges", "predictions"], drawn
    assert "training range of 4 features" in drawn["ranges"][0]
    assert "for each value of Predicted cluster" in drawn["predictions"][0]
    assert page.request.get(recipient_url + "/user-visualizations/file_model_measured.png").status == 404
    assert not errors, errors

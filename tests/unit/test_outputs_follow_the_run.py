"""Each file of a session's results belongs to the last finished run.

A run writes some files only for some models, such as the graphics PDF and the
cluster pictures. One session trains each classifier and each cluster model in
turn here, and after each run no file of an earlier run is left.
"""

import json
import time
import uuid

import pandas as pd
import pytest

from app import app
from python_scripts import config
from python_scripts.preprocessing.progress_tracker import get_result
from tests.unit.test_every_model_route import MODELS, OUTPUT_TYPE, _dataset, _hyperparameters


def _run(client, name, kind):
    path = _dataset(kind, name)
    columns = len(pd.read_csv(path, nrows=1).columns)
    if kind == "cluster":
        indicators, predictors = list(range(columns)), []
    else:
        indicators, predictors = list(range(columns - 1)), [columns - 1]
    with open(path, "rb") as handle:
        upload = client.post("/upload", data={"file": (handle, path.name)}, content_type="multipart/form-data")
    assert upload.status_code == 200, upload.get_json()
    prepared = client.post(
        "/preprocess",
        json={
            "indicators": indicators,
            "predictors": predictors,
            "stratify": 0,
            "outputType": OUTPUT_TYPE[kind],
            "detectionLimitRule": "half",
        },
    )
    assert prepared.status_code == 200, prepared.get_json()
    started_at = time.time_ns()
    started = client.post(
        "/process",
        json=dict(
            hyperparameters=_hyperparameters(name),
            nonreq=False,
            scaler="standard",
            units="",
            sigfig=3,
            seedValue=42,
            testSize="0.20",
            stratifyBool=False,
            dropMissing="none",
            imputeStrategy="none",
            dropZero="none",
            quantileBinDict={"quantile": 0, "bin": 0, "binsLabel": ""},
            useTransformer="No",
            transformerCols=[],
            filename=path.name,
            crossValidationType="None",
            modelingMode="simple",
            indicators=indicators,
            predictors=predictors,
            models=name,
        ),
    )
    assert started.status_code in (200, 202), started.get_json()
    run_id = started.get_json()["session_id"]
    result = None
    for _ in range(2400):
        result = get_result(run_id)
        if result is not None:
            break
        time.sleep(0.25)
    assert result is not None, name
    return started_at, result


@pytest.mark.parametrize("kind", ["classification", "cluster"])
def test_no_file_of_an_earlier_run_is_left_after_each_model_in_turn(kind):
    names = [name for name, model_kind in MODELS if model_kind == kind]
    # The models that write the most files run first and again in the middle.
    first = "Logistic_classifier" if kind == "classification" else "kmeans"
    order = [first] + [n for n in names if n != first]
    order = order[: len(order) // 2] + [first] + order[len(order) // 2 :]
    app.config["TESTING"] = True
    with app.test_client() as client:
        sid = uuid.uuid4().hex
        client.set_cookie("digiterra_session", sid)
        earlier: set[str] = set()
        finished = 0
        for name in order:
            started_at, result = _run(client, name, kind)
            if "error" in result:
                # A run that fails leaves the files of the earlier run in place.
                continue
            finished += 1
            token = config.set_session_scope(sid)
            try:
                folder = config.VIS_DIR.session_dir()
            finally:
                config.reset_session_scope(token)
            written = set(json.loads((folder / config.RUN_OUTPUTS_FILE).read_text(encoding="utf-8")))
            assert written, name
            for stale in earlier - written:
                assert not (folder / stale).exists(), f"{stale} of an earlier run is left after {name}"
            for current in written:
                assert (folder / current).stat().st_mtime_ns >= started_at - 2_000_000_000, (name, current)
            pictures = {p.name for p in folder.iterdir() if p.suffix in {".png", ".pdf", ".xlsx"}}
            assert pictures <= written | {"predictor_spread.png", "feature_map.png"}, (name, sorted(pictures - written))
            earlier = written
        assert finished >= len(order) - 2


def test_the_result_states_whether_a_graphics_pdf_exists_and_text_classes_get_a_calibration_picture():
    app.config["TESTING"] = True
    with app.test_client() as client:
        sid = uuid.uuid4().hex
        client.set_cookie("digiterra_session", sid)
        _, result = _run(client, "Logistic_classifier", "classification")
        assert "error" not in result, result
        token = config.set_session_scope(sid)
        try:
            folder = config.VIS_DIR.session_dir()
        finally:
            config.reset_session_scope(token)
        # iris.csv has the species as text.
        assert (folder / "calibration_curve.png").is_file()
        assert result["graphics_pdf"] is (folder / "visualizations.pdf").is_file()

        _, result = _run(client, "GaussianNB_classifier", "classification")
        assert "error" not in result, result
        assert result["graphics_pdf"] is (folder / "visualizations.pdf").is_file()
        served = client.get("/download/visualizations.pdf").status_code
        assert (served == 200) is result["graphics_pdf"]


def test_the_page_hides_the_graphics_pdf_button_when_the_run_wrote_no_pdf():
    from pathlib import Path

    script = Path("static/js/modeling.js").read_text(encoding="utf-8")
    assert "classList.toggle('no-graphics-pdf', !!data && data.graphics_pdf === false)" in script
    assert '.no-graphics-pdf a[href*="visualizations.pdf"]' in Path("static/style.css").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["MultinomialNB_classifier", "ComplementNB_classifier", "CategoricalNB_classifier"])
def test_the_records_state_the_scaler_that_a_naive_bayes_run_used(name, monkeypatch):
    """The trainers changed a standard scaler to MinMax and the records stated standard.

    With cross-validation on, the folds used the standard scaler and the run failed.
    """
    import openpyxl

    from python_scripts import config
    from tests.unit.test_pipelines import _train

    monkeypatch.setenv("DIGITERRA_SHAP_MAX_SECONDS", "1")
    store = {}
    result, _ = _train(
        store,
        "examples/wine.csv",
        list(range(13)),
        [13],
        name,
        scaler="standard",
        crossValidationType="KFold",
        crossValidationFolds=3,
    )
    assert type(store["X_scaler"]).__name__ == "MinMaxScaler"
    record = json.loads((config.VIS_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert record["request"]["scaler"] == "standard"
    assert record["preprocessing"]["feature_scaler"] == "minmax"
    assert "scaler_changed" in {f["code"] for f in result["data_checks"]["warnings"]}
    assert result["cross_validation_file"] and (config.VIS_DIR / result["cross_validation_file"]).is_file()
    sheet = openpyxl.load_workbook(config.VIS_DIR / "model_performance.xlsx")["Preprocessing"]
    cells = " ".join(str(c.value) for row in sheet.iter_rows() for c in row if c.value is not None).lower()
    assert "min-max" in cells and "standard" not in cells


def test_categorical_naive_bayes_predicts_rows_above_the_training_range(monkeypatch):
    """A value above the training range was a category with no count, and the model raised IndexError."""
    from tests.unit.test_pipelines import _train

    monkeypatch.setenv("DIGITERRA_SHAP_MAX_SECONDS", "1")
    frame = pd.read_csv("examples/wine.csv")
    for seed in (1, 2, 3, 4):
        store = {}
        result, _ = _train(
            store, "examples/wine.csv", list(range(13)), [13], "CategoricalNB_classifier", seedValue=seed
        )
        assert "categorical_nb_continuous" in {f["code"] for f in result["data_checks"]["warnings"]}
        rows = frame.iloc[:20, :13] * 1.5
        scaled = store["X_scaler"].transform(rows[store["feature_order"]])
        assert len(store["model"].predict(scaled)) == 20

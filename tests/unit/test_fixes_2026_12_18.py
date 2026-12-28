"""Regression tests for the defects found by the bad-input probes of 2026-12-18.

Each test reproduces one probe that returned a server error, a raw Python
message, a silent acceptance, or a misleading score, and checks the answer now.
"""

import io
import json
import time
import uuid
import zipfile

import numpy as np
import pandas as pd
import pytest

from core.flask_app import app
from python_scripts.app_model_training import parse_seed, validate_training_request
from python_scripts.preprocessing.guardrails import run_guardrails
from python_scripts.preprocessing.progress_tracker import get_result

IRIS = "examples/iris.csv"
DIABETES = "examples/diabetes.csv"


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _upload(client, data: bytes, name="x.csv"):
    return client.post("/upload", data={"file": (io.BytesIO(data), name)}, content_type="multipart/form-data")


def _request(indicators, predictors, model, **kw):
    payload = dict(
        hyperparameters={},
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
        filename="x.csv",
        crossValidationType="None",
        modelingMode="simple",
        indicators=indicators,
        predictors=predictors,
        models=model,
    )
    payload.update(kw)
    return payload


def _train_iris(client):
    with open(IRIS, "rb") as fh:
        assert _upload(client, fh.read(), "iris.csv").status_code == 200
    r = client.post(
        "/preprocess",
        json={"indicators": [0, 1, 2, 3], "predictors": [4], "stratify": 4, "outputType": "Classifier"},
    )
    assert r.status_code == 200, r.get_json()
    r = client.post("/process", json=_request([0, 1, 2, 3], [4], "Logistic_classifier"))
    assert r.status_code in (200, 202), r.get_json()
    sid = r.get_json()["session_id"]
    for _ in range(2400):
        res = get_result(sid)
        if res is not None:
            assert "error" not in res, res
            return
        time.sleep(0.25)
    raise AssertionError("the run did not finish")


def _predict(client, frame: pd.DataFrame):
    return client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(frame.to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )


# --- /preprocess column selections -------------------------------------------


@pytest.mark.parametrize("bad", [["x"], [-1], [0, 99], [True], [1.5]])
def test_preprocess_refuses_unusable_column_selections_with_400(client, bad):
    with open(IRIS, "rb") as fh:
        assert _upload(client, fh.read(), "iris.csv").status_code == 200
    r = client.post("/preprocess", json={"indicators": bad, "predictors": [4], "stratify": 0})
    assert r.status_code == 400, (bad, r.status_code, r.get_json())
    assert "column" in r.get_json()["error"]


# --- /process request fields --------------------------------------------------


@pytest.mark.parametrize("seed", ["x", -1, 2**40, 1.5, True])
def test_bad_seed_is_refused_before_a_run_starts(seed):
    with pytest.raises(ValueError, match="seedValue"):
        validate_training_request(_request([0], [1], "Linear", seedValue=seed))


@pytest.mark.parametrize("seed, expected", [(None, None), ("", None), (0, 0), ("7", 7), (2**32 - 1, 2**32 - 1)])
def test_good_seed_parses(seed, expected):
    assert parse_seed(seed) == expected


def test_unknown_cross_validation_type_is_refused():
    with pytest.raises(ValueError, match="crossValidationType"):
        validate_training_request(_request([0], [1], "Linear", crossValidationType="banana"))


@pytest.mark.parametrize("cv", ["None", "", "KFold", "StratifiedKFold", "RepeatedKFold", "ShuffleSplit"])
def test_offered_cross_validation_types_pass(cv):
    validate_training_request(_request([0], [1], "Linear", crossValidationType=cv, crossValidationFolds=5))


# --- data checks --------------------------------------------------------------


def test_constant_regression_target_blocks():
    df = pd.read_csv(DIABETES)
    df["target"] = 5.0
    report = run_guardrails(df, list(df.columns[:10]), ["target"], "regression")
    assert "constant_target" in {f.code for f in report.blocking}


def test_single_class_target_blocks():
    df = pd.read_csv(IRIS)
    df = df[df["species"] == "setosa"]
    report = run_guardrails(df, list(df.columns[:4]), ["species"], "classification")
    assert "single_class" in {f.code for f in report.blocking}


def test_continuous_target_as_classes_blocks():
    df = pd.read_csv(DIABETES)
    report = run_guardrails(df, list(df.columns[:10]), ["target"], "classification")
    assert "continuous_target_as_classes" in {f.code for f in report.blocking}


@pytest.mark.parametrize("name", ["iris.csv", "wine.csv", "breast_cancer.csv", "penguins.csv"])
def test_real_class_labels_are_not_called_continuous(name):
    df = pd.read_csv(f"examples/{name}")
    target = {"iris.csv": "species", "penguins.csv": "species"}.get(name, df.columns[-1])
    features = [c for c in df.columns if c != target]
    report = run_guardrails(df, features, [target], "classification")
    assert "continuous_target_as_classes" not in {f.code for f in report.findings}


def test_tiny_file_is_not_called_leakage():
    """Five rows with distinct values map one to one onto any target; that is no evidence."""
    df = pd.read_csv(IRIS).sample(5, random_state=0)
    report = run_guardrails(df, list(df.columns[:4]), ["species"], "classification")
    assert not [f for f in report.blocking if f.code == "target_leakage"]
    assert "few_rows" in {f.code for f in report.warnings}


def test_a_real_one_to_one_column_still_blocks():
    df = pd.read_csv(IRIS)
    df["code"] = df["species"].map({"setosa": 1, "versicolor": 2, "virginica": 3})
    report = run_guardrails(df, ["sepal length", "code"], ["species"], "classification")
    assert "target_leakage" in {f.code for f in report.blocking}


# --- CSV reading --------------------------------------------------------------


def test_windows_1252_csv_reads(client):
    data = "nom,val\ncafé,1\nnaïve,2\nœuf,3\n".encode("cp1252")
    r = _upload(client, data)
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["columns"] == ["nom", "val"]


def test_semicolon_csv_with_decimal_commas_reads(client):
    r = _upload(client, b"a;b;c\n1,5;2,5;x\n3,25;4;y\n")
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["columns"] == ["a", "b", "c"]
    assert body["numcols"] == 3


def test_comma_csv_is_unchanged(client):
    r = _upload(client, b"a,b\n1.5,2\n3,4\n")
    assert r.get_json()["columns"] == ["a", "b"]


def test_binary_file_is_still_refused(client):
    r = _upload(client, b"\x00\x01\x02binary\xff\xfe" * 50)
    assert r.status_code == 400


# --- /predict -----------------------------------------------------------------


def test_predict_with_text_in_a_numeric_column_is_400(client):
    _train_iris(client)
    frame = pd.read_csv(IRIS).iloc[:5, :4].astype(object)
    frame.iloc[2, 0] = "n/a"
    r = _predict(client, frame)
    assert r.status_code == 400, r.get_json()
    assert "sepal length" in r.get_json()["error"]


def test_predict_with_a_blank_is_400_naming_the_column(client):
    _train_iris(client)
    frame = pd.read_csv(IRIS).iloc[:5, :4]
    frame.iloc[1, 2] = np.nan
    r = _predict(client, frame)
    assert r.status_code == 400, r.get_json()
    assert "petal length" in r.get_json()["error"]


# --- bundles ------------------------------------------------------------------


def _rewrite_manifest(bundle: bytes, edit) -> bytes:
    zin = zipfile.ZipFile(io.BytesIO(bundle))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "manifest.json":
                manifest = json.loads(data)
                edit(manifest)
                data = json.dumps(manifest, indent=2).encode()
            zout.writestr(info, data)
    return out.getvalue()


def _import(client, data: bytes):
    return client.post(
        "/import-bundle", data={"bundle": (io.BytesIO(data), "b.zip")}, content_type="multipart/form-data"
    )


@pytest.fixture
def import_on(monkeypatch):
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")


def test_edited_run_record_is_refused(client, import_on):
    _train_iris(client)
    bundle = client.get("/export-bundle").data
    assert _import(client, bundle).status_code == 200

    def edit(m):
        m["model"]["seed"] = 7

    r = _import(client, _rewrite_manifest(bundle, edit))
    assert r.status_code == 400, r.get_json()
    assert "run record" in r.get_json()["error"]


def test_removing_the_record_signature_is_refused(client, import_on):
    _train_iris(client)
    bundle = client.get("/export-bundle").data

    def edit(m):
        m["artifact"].pop("record_signature")

    assert _import(client, _rewrite_manifest(bundle, edit)).status_code == 400


def test_downgrading_the_format_is_refused(client, import_on):
    _train_iris(client)
    bundle = client.get("/export-bundle").data

    def edit(m):
        m["format"] = "digiterra-bundle/2"
        m["model"]["seed"] = 7

    r = _import(client, _rewrite_manifest(bundle, edit))
    assert r.status_code == 400
    assert "earlier DiGiTerra" in r.get_json()["error"]


def test_relabelling_a_new_bundle_as_format_1_is_refused(client, import_on):
    """Format 1 is exempt from the record check only for its own pickle member."""
    _train_iris(client)
    bundle = client.get("/export-bundle").data

    def edit(m):
        m["format"] = "digiterra-bundle/1"
        m["model"]["seed"] = 7

    assert _import(client, _rewrite_manifest(bundle, edit)).status_code == 400


def test_a_five_row_classification_run_finishes(client):
    """The test rows can lack a class the training rows have; the plots skip that class."""
    frame = pd.read_csv(IRIS).sample(5, random_state=0)
    assert _upload(client, frame.to_csv(index=False).encode(), "iris5.csv").status_code == 200
    r = client.post(
        "/preprocess",
        json={"indicators": [0, 1, 2, 3], "predictors": [4], "stratify": 4, "outputType": "Classifier"},
    )
    assert r.status_code == 200
    r = client.post("/process", json=_request([0, 1, 2, 3], [4], "Logistic_classifier"))
    sid = r.get_json()["session_id"]
    for _ in range(2400):
        res = get_result(sid)
        if res is not None:
            break
        time.sleep(0.25)
    assert res is not None
    assert "out of bounds" not in str(res.get("error", ""))


def test_the_desktop_wait_outlasts_a_slow_first_start_and_stops_when_the_server_dies():
    """A first launch took about 35 s; the old 10 s wait showed an error window."""
    import socket
    import threading

    from core import desktop

    assert desktop.SERVER_START_TIMEOUT_SECONDS >= 120
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    started = time.time()
    assert desktop._wait_for_server("127.0.0.1", 9, timeout=30, thread=dead) is False
    assert time.time() - started < 5
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        assert desktop._wait_for_server("127.0.0.1", srv.getsockname()[1], timeout=5) is True

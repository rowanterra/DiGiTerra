"""The code that the Results page shows for a run gives the scores of the run.

Each case sends a file through /upload, /preprocess and /process, reads the code from
/run-code, runs the code on the same file and compares its scores with the scores that
the application reported. A model is in TESTED_MODELS only while its case passes here.
A run with a setting that has no code must get the setting in words and no code.
"""

import ast
import contextlib
import io
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app import app
from python_scripts.model_registry import MODEL_REGISTRY
from python_scripts.model_registry import get_model_kwargs as _model_kwargs
from python_scripts.preprocessing.progress_tracker import get_result
from python_scripts.reporting import run_code
from python_scripts.reporting.run_code import TESTED_MODELS

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
OUTPUT_TYPE = {"regression": "Regressor", "classification": "Classifier", "cluster": "Cluster"}
TOLERANCE = 1e-8
DECIMALS = 10
REGRESSION_ROWS = 150


def _default_fills() -> dict:
    """DEFAULT_FILLS of scripts/train_every_model.py, read without running the script."""
    tree = ast.parse((ROOT / "scripts" / "train_every_model.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "DEFAULT_FILLS":
            return ast.literal_eval(node.value)
    raise AssertionError("DEFAULT_FILLS was not found")


FILLS = _default_fills()


def _dataset(kind: str, name: str) -> Path:
    if kind == "cluster":
        return EXAMPLES / "iris_clustering.csv"
    if kind == "classification":
        if name in {"MultinomialNB_classifier", "ComplementNB_classifier", "CategoricalNB_classifier"}:
            return EXAMPLES / "wine.csv"
        return EXAMPLES / "iris.csv"
    return EXAMPLES / "diabetes.csv"


def _hyperparameters(name: str) -> dict:
    empty = _model_kwargs(name, {}, False, 42)
    return {key: FILLS[key] for key, value in empty.items() if value is None and FILLS.get(key) is not None}


def _run(path: Path, name: str, features=None, target=None, **settings):
    """Train ``name`` on ``path`` through the routes. Return (result of the run, answer of /run-code, file text)."""
    kind = MODEL_REGISTRY[name][1]
    header = list(pd.read_csv(path, nrows=1).columns)
    if kind == "cluster":
        indicators, predictors = list(range(len(header))), []
    else:
        indicators = [header.index(c) for c in features] if features else list(range(len(header) - 1))
        predictors = [header.index(target)] if target else [len(header) - 1]
    payload = dict(
        hyperparameters=_hyperparameters(name),
        nonreq=False,
        scaler="standard",
        units="",
        sigfig=DECIMALS,
        seedValue=33,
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
    )
    encode = settings.pop("encode", None)
    if encode:
        payload.update(useTransformer="Yes", transformerCols=[header.index(c) for c in encode])
    payload.update(settings)
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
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
        started = client.post("/process", json=payload)
        assert started.status_code in (200, 202), started.get_json()
        run_id = started.get_json()["session_id"]
        result = None
        for _ in range(2400):
            result = get_result(run_id)
            if result is not None:
                break
            time.sleep(0.25)
        assert result is not None, "the run did not finish"
        assert "error" not in result, result.get("error")
        answer = client.get("/run-code")
        assert answer.status_code == 200
        file_answer = client.get("/download/run_code.py")
        file_text = file_answer.get_data(as_text=True) if file_answer.status_code == 200 else None
        return result, answer.get_json(), file_text


def _scores(code: str, folder: Path, monkeypatch) -> dict:
    """Run the code in ``folder`` and read the scores that the code prints."""
    monkeypatch.chdir(folder)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(code, "run_code.py", "exec"), {"__name__": "__main__"})  # noqa: S102
    scores = {}
    for line in out.getvalue().splitlines():
        label, value = line.rsplit(None, 1)
        scores[label.strip()] = float(value)
    return scores


def _assert_same_scores(result: dict, scores: dict, kind: str):
    if kind == "regression":
        expected = {"Test R2": result["valscore"], "Test RMSE": result["valrmse"], "Test MAE": result["valmae"]}
    else:
        expected = {"Test accuracy": result["accuracy"]}
    for label, value in expected.items():
        assert label in scores, f"the code did not print {label}"
        assert np.isfinite(scores[label])
        assert abs(scores[label] - float(value)) <= TOLERANCE, (label, scores[label], value)


def _check(path, name, monkeypatch, **settings):
    result, answer, file_text = _run(path, name, **settings)
    assert answer["available"], answer["reasons"]
    assert answer["reasons"] == []
    assert file_text == answer["code"], "the file to download is not the code on the page"
    scores = _scores(answer["code"], path.parent, monkeypatch)
    _assert_same_scores(result, scores, MODEL_REGISTRY[name][1])
    return answer


def test_tested_models_are_registered_regression_and_classification_models():
    assert len(TESTED_MODELS) >= 50
    for name in TESTED_MODELS:
        assert name in MODEL_REGISTRY, name
        assert MODEL_REGISTRY[name][0] is not None, name
        assert MODEL_REGISTRY[name][1] in ("regression", "classification"), name


@pytest.mark.parametrize("name", sorted(TESTED_MODELS))
def test_the_code_of_each_tested_model_gives_the_scores_of_the_run(name, tmp_path, monkeypatch):
    kind = MODEL_REGISTRY[name][1]
    path = _dataset(kind, name)
    if kind == "regression":
        # The first rows are enough to compare the scores, and the run is shorter.
        path = tmp_path / "diabetes_rows.csv"
        pd.read_csv(EXAMPLES / "diabetes.csv").head(REGRESSION_ROWS).to_csv(path, index=False)
    _check(path, name, monkeypatch)


@pytest.mark.parametrize("scaler", ["none", "minmax", "robust"])
@pytest.mark.parametrize("name", ["SVM", "K-Nearest", "MLP", "Logistic_classifier", "SVC_classifier"])
def test_the_code_follows_the_scaler_of_the_run(name, scaler, monkeypatch):
    answer = _check(_dataset(MODEL_REGISTRY[name][1], name), name, monkeypatch, scaler=scaler)
    expected = {"none": None, "minmax": "MinMaxScaler", "robust": "RobustScaler"}[scaler]
    assert ("Scaler()" in answer["code"]) == (expected is not None)
    if expected:
        assert f"scaler = {expected}()" in answer["code"]


@pytest.mark.parametrize("test_size, seed", [("0.30", 7), ("0.10", 0)])
def test_the_code_follows_the_test_size_and_the_seed(test_size, seed, monkeypatch):
    answer = _check(EXAMPLES / "diabetes.csv", "RF", monkeypatch, testSize=test_size, seedValue=seed)
    assert f"test_size={float(test_size)!r}, random_state={seed})" in answer["code"]


def test_regression_with_a_category_column_and_blank_rows(monkeypatch):
    answer = _check(
        EXAMPLES / "penguins.csv",
        "SVM",
        monkeypatch,
        features=["species", "island", "bill_length_mm", "bill_depth_mm", "flipper_length_mm"],
        target="body_mass_g",
        encode=["species", "island"],
    )
    assert "OneHotEncoder" in answer["code"]
    assert 'category_columns = ["species", "island"]' in answer["code"]


def test_classification_with_a_category_column_and_every_blank_row_removed(monkeypatch):
    answer = _check(
        EXAMPLES / "penguins.csv",
        "RF_classifier",
        monkeypatch,
        features=["island", "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
        target="species",
        encode=["island"],
        dropMissing="all",
    )
    assert "data = data.dropna()" in answer["code"]


def test_a_text_column_that_is_not_encoded_is_named_as_not_read(monkeypatch):
    answer = _check(
        EXAMPLES / "penguins.csv",
        "Ridge",
        monkeypatch,
        features=["island", "bill_length_mm", "bill_depth_mm", "flipper_length_mm"],
        target="body_mass_g",
    )
    assert 'feature_columns = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]' in answer["code"]
    assert "# island" in answer["code"]


@pytest.mark.parametrize("cleaning", ["none", "target", "indicator", "indicatorAndTarget", "all"])
@pytest.mark.parametrize("model, target", [("Ridge", "target"), ("RF_classifier", "level")])
def test_blanks_in_a_text_column_that_is_not_read(tmp_path, monkeypatch, cleaning, model, target):
    """The run left out a row with a blank in such a feature, and its code kept the row (2026-12-29)."""
    frame = pd.read_csv(EXAMPLES / "diabetes.csv")
    frame.insert(0, "rock", np.where(np.arange(len(frame)) % 5 == 0, None, "shale"))
    if target == "level":
        frame["level"] = np.where(frame.pop("target") > 150, "high", "low")
        # A class that only the rows with a blank have, so the order of the classes shows the rows too.
        frame.loc[range(0, 100, 5), "level"] = "above"
    path = tmp_path / "rocks.csv"
    frame.to_csv(path, index=False)
    names = ["rock", "bmi", "bp", "s5"]
    answer = _check(path, model, monkeypatch, features=names, target=target, dropMissing=cleaning)
    assert ("columns_not_read" in answer["code"]) == cleaning.startswith("indicator")


def test_class_labels_that_are_ranges_keep_the_order_of_the_run(tmp_path, monkeypatch):
    frame = pd.read_csv(EXAMPLES / "diabetes.csv")
    frame["level"] = pd.cut(frame["target"], [-np.inf, 100, 200, np.inf], labels=["<100", "100-200", ">200"]).astype(
        str
    )
    path = tmp_path / "levels.csv"
    frame.drop(columns=["target"]).to_csv(path, index=False)
    answer = _check(path, "Logistic_classifier", monkeypatch)
    assert 'class_order = ["<100", "100-200", ">200"]' in answer["code"]


def test_settings_of_the_estimator_are_in_the_code(monkeypatch):
    answer = _check(
        EXAMPLES / "diabetes.csv",
        "Ridge",
        monkeypatch,
        hyperparameters={"alpha": 12.5},
    )
    assert "model = Ridge(alpha=12.5, random_state=33)" in answer["code"]


def test_classification_stratified_by_the_target(monkeypatch):
    header = list(pd.read_csv(EXAMPLES / "penguins.csv", nrows=1).columns)
    answer = _check(
        EXAMPLES / "penguins.csv",
        "RF_classifier",
        monkeypatch,
        features=["island", "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g", "sex"],
        target="species",
        encode=["island", "sex"],
        stratifyBool=True,
        stratifyColumn=header.index("species"),
    )
    assert 'stratify=data["species"]' in answer["code"]


def test_a_stratify_column_that_the_model_does_not_read_is_stated_and_not_used(monkeypatch):
    header = list(pd.read_csv(EXAMPLES / "penguins.csv", nrows=1).columns)
    answer = _check(
        EXAMPLES / "penguins.csv",
        "Logistic_classifier",
        monkeypatch,
        features=["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
        target="species",
        stratifyBool=True,
        stratifyColumn=header.index("island"),
    )
    assert "stratify=" not in answer["code"]
    assert "# The run did not stratify by island." in answer["code"]


def test_a_stratified_regression_run_gets_no_code():
    _result, answer, _file = _run(
        EXAMPLES / "diabetes.csv",
        "Ridge",
        stratifyBool=True,
        stratifyColumn=2,
        quantileBinDict={"quantile": 4, "bin": 0, "binsLabel": ""},
    )
    assert answer["available"] is False
    assert any("stratified" in reason for reason in answer["reasons"]), answer["reasons"]


@pytest.mark.parametrize(
    "settings, words",
    [
        ({"hyperparameterSearch": "grid", "searchCVFolds": 3}, "hyperparameter search"),
        ({"outlierMethod": "IQR", "outlierAction": "remove"}, "outlier handling"),
        ({"featureSelectionMethod": "SelectKBest", "featureSelectionK": 4}, "feature selection"),
        ({"targetTransform": "log"}, "log transform"),
        ({"imputeStrategy": "mean", "dropMissing": "indicator"}, "filled blank cells"),
        ({"dropZero": "indicator", "zeroHandle": "drop"}, "zeros"),
    ],
)
def test_a_setting_without_tested_code_gets_no_code(settings, words):
    _result, answer, file_text = _run(EXAMPLES / "diabetes.csv", "Ridge", **settings)
    assert answer["available"] is False
    assert answer["code"] is None
    assert file_text is None, "a run with no code must leave no code file to download"
    assert any(words in reason for reason in answer["reasons"]), answer["reasons"]


def test_a_clustering_run_gets_no_code():
    _result, answer, _file = _run(EXAMPLES / "iris_clustering.csv", "kmeans")
    assert answer["available"] is False
    assert answer["reasons"] == ["The code export does not include clustering."]


def test_a_file_with_a_missing_value_code_gets_no_code(tmp_path):
    frame = pd.read_csv(EXAMPLES / "diabetes.csv").astype(object)
    frame.loc[3, "bmi"] = "#DIV/0!"
    path = tmp_path / "codes.csv"
    frame.to_csv(path, index=False)
    _result, answer, _file = _run(path, "Ridge")
    assert answer["available"] is False
    assert any("missing-value code" in reason for reason in answer["reasons"]), answer["reasons"]


def test_a_model_outside_the_tested_list_gets_no_code(monkeypatch):
    monkeypatch.setattr(run_code, "TESTED_MODELS", frozenset())
    _result, answer, _file = _run(EXAMPLES / "diabetes.csv", "Ridge")
    assert answer["available"] is False
    assert answer["reasons"] == ["Code for the model Ridge is not yet compared with DiGiTerra."]


def test_the_code_reads_the_file_by_its_own_name(tmp_path, monkeypatch):
    """The records name this file my_data_final.csv, and the file on the computer has the other name."""
    path = tmp_path / "my data (final).csv"
    pd.read_csv(EXAMPLES / "diabetes.csv").head(REGRESSION_ROWS).to_csv(path, index=False)
    answer = _check(path, "Ridge", monkeypatch)
    assert "my data (final).csv" in answer["code"]


def test_the_code_of_categorical_naive_bayes_keeps_new_values_in_the_training_range(monkeypatch):
    path = _dataset("classification", "CategoricalNB_classifier")
    answer = _check(path, "CategoricalNB_classifier", monkeypatch, scaler="minmax")
    assert "scaler = MinMaxScaler(clip=True)" in answer["code"]


def test_a_session_with_no_run_gets_no_code():
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        answer = client.get("/run-code").get_json()
    assert answer["available"] is False
    assert answer["code"] is None


def test_the_code_has_no_blank_step_numbers_and_compiles(monkeypatch):
    answer = _check(EXAMPLES / "diabetes.csv", "Linear", monkeypatch, scaler="none")
    steps = [line for line in answer["code"].splitlines() if line.startswith("# ") and line[2].isdigit()]
    assert [int(line[2]) for line in steps] == list(range(1, len(steps) + 1))
    compile(answer["code"], "run_code.py", "exec")


@pytest.mark.parametrize(
    "file, name, settings",
    [
        ("diabetes.csv", "Ridge", {"learningCurve": True}),
        ("diabetes.csv", "Ridge", {"scoreByColumn": "sex"}),
        ("penguins.csv", "RF_classifier", {"learningCurve": True, "scoreByColumn": "sex"}),
    ],
)
def test_a_learning_curve_and_scores_by_group_column_leave_the_code_true(file, name, settings, monkeypatch):
    """The two result options change no score, and the region states that the code leaves them out."""
    extra = {"features": ["bill_length_mm", "bill_depth_mm"], "target": "species"} if file == "penguins.csv" else {}
    plain = _check(EXAMPLES / file, name, monkeypatch, **extra)
    answer = _check(EXAMPLES / file, name, monkeypatch, **extra, **settings)
    assert answer["code"] == plain["code"]
    assert "scores by group column" in answer["not_included"]
    assert "learning curve" in answer["not_included"]


# --- The table of the run (audit of 2026-12-24) --------------------------------------------
# The code reads the uploaded file. Each case below has a table or a model that the file does
# not give, so the region gives the reason and no code.


def _session():
    app.config["TESTING"] = True
    client = app.test_client()
    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    return client


def _no_code(client, word):
    answer = client.get("/run-code").get_json()
    assert answer["available"] is False and answer["code"] is None, answer["code"]
    assert any(word in reason for reason in answer["reasons"]), answer["reasons"]
    assert client.get("/download/run_code.py").status_code == 404
    return answer


def test_past_value_features_get_no_code():
    from tests.unit import test_past_values as past

    client, frame = _session(), past._series(n=120)
    past._upload(client, frame)
    columns = client.post("/past-values", json=past.PAST).get_json()["columns"]
    past._train(client, columns, past.PAST_FEATURES, "y")
    _no_code(client, "past-value columns")


def test_past_value_columns_that_the_run_does_not_use_get_no_code():
    from tests.unit import test_past_values as past

    client, frame = _session(), past._series(n=120)
    past._upload(client, frame)
    columns = client.post("/past-values", json=past.PAST).get_json()["columns"]
    past._train(client, columns, ["x"], "y", dropMissing="all")
    _no_code(client, "past-value columns")


def test_a_new_upload_after_the_run_gets_no_code():
    from tests.unit import test_past_values as past

    client, frame = _session(), past._series(n=120)
    past._upload(client, frame, "fileA.csv")
    past._train(client, list(frame.columns), ["x"], "y", model="Ridge")
    first = client.get("/run-code").get_json()
    assert first["available"] and 'read_csv("fileA.csv"' in first["code"]
    past._upload(client, past._series(n=90, seed=5), "fileB.csv")
    _no_code(client, "table changed after the run")


def test_a_model_opened_from_a_file_gets_no_code(monkeypatch):
    from tests.unit import test_past_values as past

    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    sender, frame = _session(), past._series(n=120)
    past._upload(sender, frame, "fileA.csv")
    past._train(sender, list(frame.columns), ["x"], "y", model="Ridge")
    bundle = sender.get("/export-bundle").data

    client = _session()
    past._upload(client, frame, "fileA.csv")
    past._train(client, list(frame.columns), ["x"], "y", model="Linear")
    assert client.get("/run-code").get_json()["available"]
    opened = client.post(
        "/import-bundle", data={"bundle": (io.BytesIO(bundle), "m.zip")}, content_type="multipart/form-data"
    )
    assert opened.status_code == 200, opened.get_json()
    _no_code(client, "opened from a file")
    # A new run in the session has code again.
    past._train(client, list(frame.columns), ["x"], "y", model="Ridge")
    assert client.get("/run-code").get_json()["available"]


@pytest.mark.parametrize("name", ["TorchMLP", "TorchResNet_classifier", "CatBoost", "LightGBM_classifier"])
def test_a_model_of_an_optional_install_gets_no_code(name):
    """Code is written for the names in TESTED_MODELS only, so a model added later has none until a test compares it."""
    from python_scripts.reporting.run_code import _reasons

    assert name not in TESTED_MODELS
    store = {"data_fingerprint": {"filename": "a.csv"}, "predictor_names": ["y"]}
    assert f"Code for the model {name} is not yet compared with DiGiTerra." in _reasons(
        store, {}, "regression", name, None
    )

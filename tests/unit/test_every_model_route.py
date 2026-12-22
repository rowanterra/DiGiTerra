"""Each registered model trains through the routes that the page calls.

scripts/train_every_model.py calls the training function, and its record is made by
hand. This test sends each model through /upload, /preprocess and /process, so a change
that breaks one model fails the suite. The gradient boosting regressor failed in every
run after a change that the earlier tests did not reach, because they trained a few
models only.
"""

import ast
import time
import uuid
from pathlib import Path

import pandas as pd
import pytest

from app import app
from python_scripts.model_registry import MODEL_REGISTRY
from python_scripts.model_registry import get_model_kwargs as _model_kwargs
from python_scripts.preprocessing.progress_tracker import get_result

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
OUTPUT_TYPE = {"regression": "Regressor", "classification": "Classifier", "cluster": "Cluster"}
REGRESSION_ROWS = 150
MODELS = sorted((name, kind) for name, (train, kind) in MODEL_REGISTRY.items() if train is not None)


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
        # The Naive Bayes variants that need counts get wine, which has no negative value.
        if name in {"MultinomialNB_classifier", "ComplementNB_classifier", "CategoricalNB_classifier"}:
            return EXAMPLES / "wine.csv"
        return EXAMPLES / "iris.csv"
    return EXAMPLES / "diabetes.csv"


def _hyperparameters(name: str) -> dict:
    empty = _model_kwargs(name, {}, False, 42)
    return {key: FILLS[key] for key, value in empty.items() if value is None and FILLS.get(key) is not None}


def test_the_registry_has_models_of_each_kind():
    kinds = {kind for _name, kind in MODELS}
    assert kinds == {"regression", "classification", "cluster"}
    assert len(MODELS) >= 60
    assert ("gradient_boosting", "regression") in MODELS


@pytest.mark.parametrize("name, kind", MODELS, ids=[name for name, _kind in MODELS])
def test_the_model_trains_through_the_routes(name, kind, tmp_path):
    path = _dataset(kind, name)
    if kind == "regression":
        # The first rows are enough to show that the model trains, and the run is shorter.
        path = tmp_path / "diabetes_rows.csv"
        pd.read_csv(EXAMPLES / "diabetes.csv").head(REGRESSION_ROWS).to_csv(path, index=False)
    columns = len(pd.read_csv(path, nrows=1).columns)
    if kind == "cluster":
        indicators, predictors = list(range(columns)), []
    else:
        indicators, predictors = list(range(columns - 1)), [columns - 1]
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
        for _ in range(1200):
            result = get_result(run_id)
            if result is not None:
                break
            time.sleep(0.25)
        assert result is not None, "the run did not finish"
        assert "error" not in result, result.get("error")

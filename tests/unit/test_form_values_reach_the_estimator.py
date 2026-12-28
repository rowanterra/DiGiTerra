"""Each value that the Advanced form sends changes the estimator of the run.

Twelve regression models trained with the scikit-learn defaults when a value was
typed and the More options switch was off. The page script is read here for the
keys that each model sends outside and inside the switch, and each key is sent
alone to the function that builds the estimator of a run.
"""

import json
import logging
import re
import uuid
import warnings
import zipfile
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from python_scripts.estimator_params import built_estimator, planned_estimator
from python_scripts.model_registry import MODEL_REGISTRY

ROOT = Path(__file__).resolve().parents[2]
BLOCK = re.compile(r'(?:if|else if)\s*\(\s*selectedModel\s*===\s*["\'](\w+)["\']\s*\)\s*\{')
SWITCH = re.compile(r"if\s*\(\s*(\w*[sS]lider\w*)\s*&&\s*\1\.checked\s*\)\s*\{")
KEY = re.compile(r"hyperparameters\[['\"](\w+)['\"]\]")

# Keys that the form sends and no estimator takes. Each has a reason.
NO_EFFECT = {
    # The run seed is used. The field is not shown.
    ("Lasso", "LassoRandomState"),
    ("MLP", "MLPRandomState"),
    ("MLP_classifier", "MLPRandomState"),
    ("Perceptron", "PerceptronRandomState"),
    ("RF", "RFRandomState"),
    ("RF_classifier", "RFRandomState"),
    ("Ridge", "RidgeRandomState"),
    ("SVC_classifier", "SVMrandomState"),
    ("SVM", "SVMrandomState"),
    ("gradient_boosting", "GBRandomState"),
    # scikit-learn 1.9 has no such parameter for the estimator.
    ("NuSVC_classifier", "C"),
    ("CategoricalNB_classifier", "min_category_count"),
}


def _closing(text: str, start: int) -> int:
    depth, i = 1, start
    while depth and i < len(text):
        depth += text[i] == "{"
        depth -= text[i] == "}"
        i += 1
    return i


def _form_keys() -> dict:
    source = (ROOT / "static" / "js" / "modeling.js").read_text(encoding="utf-8")
    found: dict = {}
    for match in BLOCK.finditer(source):
        block = source[match.end() : _closing(source, match.end())]
        switch = SWITCH.search(block)
        if switch:
            end = _closing(block, switch.end())
            inside, outside = block[switch.end() : end], block[: switch.start()] + block[end:]
        else:
            inside, outside = "", block
        entry = found.setdefault(match.group(1), {"outside": set(), "inside": set(), "split": False})
        entry["outside"] |= set(KEY.findall(outside))
        entry["inside"] |= set(KEY.findall(inside))
        entry["split"] = entry["split"] or bool(switch)
    return {name: entry for name, entry in found.items() if name in MODEL_REGISTRY}


FORM = _form_keys()
CASES = [
    (name, key, switch_on)
    for name, entry in sorted(FORM.items())
    for key in sorted(entry["outside"] | entry["inside"])
    for switch_on in (False, True)
    # A key outside the switch is sent with the switch off. Where the page script has
    # another form for the switch, the split is not known and the key is sent with it on.
    if switch_on or (entry["split"] and key in entry["outside"])
]


def _trial_values(default):
    if isinstance(default, bool):
        return [not default]
    if isinstance(default, int):
        return [default + 1]
    if isinstance(default, float):
        usable = default and default == default and abs(default) < 1e300
        return [default * 0.5 if usable else 0.25]
    return [True, False, 3, 0.3, "x"]


# A hidden layer is accepted only with the layers before it.
SENT_WITH = {
    "hidden_layer_sizes2": {"hidden_layer_sizes1": 100},
    "hidden_layer_sizes3": {"hidden_layer_sizes1": 100, "hidden_layer_sizes2": 100},
}


def test_the_page_script_was_read_for_most_models():
    assert len(FORM) >= 55
    assert sum(1 for entry in FORM.values() if entry["split"]) >= 40
    assert FORM["Quantile"]["outside"] == {"alpha", "quantile"}


@pytest.mark.parametrize("name, key, switch_on", CASES, ids=[f"{n}-{k}-{'on' if s else 'off'}" for n, k, s in CASES])
def test_a_form_value_changes_the_estimator_of_the_run(name, key, switch_on):
    if (name, key) in NO_EFFECT:
        pytest.skip("listed in NO_EFFECT with the reason")
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            others = SENT_WITH.get(key, {})
            default = planned_estimator(name, others, switch_on) if others else built_estimator(name)
            default = default.get_params(deep=False)
            changed = False
            for value in _trial_values(default.get(key, "no such name")):
                try:
                    planned = planned_estimator(name, {**others, key: value}, switch_on).get_params(deep=False)
                except Exception:
                    continue
                if repr(planned) != repr(default):
                    if key in default:
                        assert planned[key] == value
                    changed = True
                    break
    finally:
        logging.disable(logging.NOTSET)
    assert changed, f"{name}: the form value {key} does not reach the estimator"


TWELVE = {
    "AdaBoost": {"n_estimators": 7},
    "Bagging": {"n_estimators": 7},
    "ElasticNetCV": {"l1_ratio": 0.3},
    "HistGradientBoosting": {"max_iter": 7},
    "Huber": {"epsilon": 2.5},
    "LinearSVR": {"C": 0.25},
    "NuSVR": {"nu": 0.25},
    "PassiveAggressive": {"C": 0.25},
    "Quantile": {"quantile": 0.75},
    "RadiusNeighbors": {"radius": 2.5},
    "RANSAC": {"min_samples": 0.6},
    "SGD": {"alpha": 0.01},
}


@pytest.mark.parametrize("name", sorted(TWELVE))
def test_the_twelve_models_take_a_typed_value_with_the_switch_off(name):
    ((key, value),) = TWELVE[name].items()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert planned_estimator(name, {key: value}, False).get_params(deep=False)[key] == value


def test_a_quantile_typed_with_the_switch_off_is_the_quantile_of_the_fitted_model(tmp_path):
    from app import app
    from python_scripts.preprocessing.progress_tracker import get_result
    from tests.unit.test_outputs_follow_the_run import _run  # noqa: F401

    path = tmp_path / "rows.csv"
    pd.read_csv(ROOT / "examples" / "diabetes.csv").head(120).to_csv(path, index=False)
    columns = len(pd.read_csv(path, nrows=1).columns)
    indicators, predictors = list(range(columns - 1)), [columns - 1]
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        with open(path, "rb") as handle:
            assert client.post("/upload", data={"file": (handle, path.name)}).status_code == 200
        prepared = client.post(
            "/preprocess",
            json={"indicators": indicators, "predictors": predictors, "stratify": 0, "outputType": "Regressor"},
        )
        assert prepared.status_code == 200, prepared.get_json()
        started = client.post(
            "/process",
            json=dict(
                hyperparameters={"quantile": 0.75, "alpha": 1.0},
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
                modelingMode="advanced",
                indicators=indicators,
                predictors=predictors,
                models="Quantile",
            ),
        )
        assert started.status_code in (200, 202), started.get_json()
        import time

        result = None
        for _ in range(2400):
            result = get_result(started.get_json()["session_id"])
            if result is not None:
                break
            time.sleep(0.25)
        assert result is not None and "error" not in result, result
        bundle = zipfile.ZipFile(BytesIO(client.get("/export-bundle").data))
        record = json.loads(bundle.read("manifest.json"))
        assert float(record["model"]["params"]["quantile"]) == 0.75


@pytest.mark.parametrize(
    "name, settings",
    [
        ("Logistic_classifier", {"Class_Logistic_penalty": "None", "Class_LogisticSolver": "lbfgs"}),
        ("Perceptron", {"PerceptronPenalty": "None"}),
    ],
)
def test_the_none_option_of_a_penalty_field_fits_a_model_with_no_penalty(name, settings):
    """The page sends the text "None". scikit-learn refused the text, so the run failed."""
    from tests.unit.test_pipelines import _train

    store = {}
    _train(
        store,
        "examples/iris.csv",
        [0, 1, 2, 3],
        [4],
        name,
        modelingMode="advanced",
        nonreq=True,
        hyperparameters=settings,
    )
    assert store["model"].get_params()["penalty"] is None


def test_a_run_with_more_targets_than_the_model_takes_is_refused_with_a_message(monkeypatch):
    """Twelve regression models and every classifier failed inside scikit-learn with two targets."""
    import pandas as pd

    from python_scripts.app_model_training import run_model_training
    from python_scripts.model_registry import MODEL_REGISTRY, ONE_TARGET_REGRESSION
    from python_scripts.preprocessing.progress_tracker import get_result
    from tests.unit.test_pipelines import BASE, _train

    monkeypatch.setenv("DIGITERRA_SHAP_MAX_SECONDS", "1")
    assert len(ONE_TARGET_REGRESSION) == 12 and ONE_TARGET_REGRESSION <= set(MODEL_REGISTRY)
    frame = pd.read_csv("examples/diabetes.csv").head(120)
    classes = pd.read_csv("examples/iris.csv")
    classes["second"] = (classes.iloc[:, 0] > 5.8).map({True: "a", False: "b"})
    cases = [(name, frame, list(range(8)), [9, 10]) for name in sorted(ONE_TARGET_REGRESSION)]
    cases += [(name, classes, [0, 1, 2, 3], [4, 5]) for name in ("RF_classifier", "GaussianNB_classifier")]
    for number, (name, table, features, targets) in enumerate(cases):
        sid = f"pytest-target-count-{number}"
        store = {"data": table.copy()}
        run_model_training(
            sid,
            dict(BASE, indicators=features, predictors=targets, models=name),
            "store",
            lambda _s, store=store: store,
        )
        error = get_result(sid)["error"]
        assert "takes one target column, and the request has 2" in error, (name, error)
        assert "model" not in store
    for name in ("Linear", "RF", "K-Nearest"):
        store = {"data": frame.copy()}
        _train(store, None, list(range(8)), [9, 10], name)
        assert "model" in store

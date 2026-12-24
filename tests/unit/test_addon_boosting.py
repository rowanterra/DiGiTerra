"""LightGBM and CatBoost models of the boosting add-on.

The first part needs neither library: the trees are written by hand as arrays, so the
prediction rules, the checks of a model file and the registry of a base install are
tested on every installation. The second part trains with each library and is skipped
when the library is absent.
"""

import importlib
import importlib.util
import sys
import types

import numpy as np
import pytest

from python_scripts.models import addon_boosting as ab
from python_scripts.reporting import artifact

HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None
HAS_CATBOOST = importlib.util.find_spec("catboost") is not None
needs_lightgbm = pytest.mark.skipif(not HAS_LIGHTGBM, reason="LightGBM is not installed (requirements-boost.txt)")
needs_catboost = pytest.mark.skipif(not HAS_CATBOOST, reason="CatBoost is not installed (requirements-boost.txt)")


# ---------------------------------------------------------------------------
# Hand-written trees


def _lightgbm_trees() -> dict:
    """Two trees. Tree 0: x0 <= 0.5 -> leaf 0 (10), else x1 <= 2 -> leaf 1 (20), else leaf 2 (30).
    Tree 1: one leaf (1.5)."""
    return {
        "node_start": np.array([0, 2, 2], dtype=np.int64),
        "leaf_start": np.array([0, 3, 4], dtype=np.int64),
        "feature": np.array([0, 1], dtype=np.int32),
        "threshold": np.array([0.5, 2.0], dtype=np.float64),
        "left": np.array([-1, -2], dtype=np.int32),
        "right": np.array([1, -3], dtype=np.int32),
        "default_left": np.array([False, True]),
        "missing": np.array([0, 2], dtype=np.int8),
        "leaf_value": np.array([10.0, 20.0, 30.0, 1.5]),
    }


def _lightgbm_model(trees=None) -> ab.LightGBMRegressorModel:
    model = ab.LightGBMRegressorModel()
    model.trees_ = _lightgbm_trees() if trees is None else trees
    model.n_features_in_ = 2
    model.n_outputs_ = 1
    model.link_ = "identity"
    model.link_scale_ = 1.0
    return model


def _catboost_trees() -> dict:
    """One tree of depth 2: bit 0 is x0 > 0.5, bit 1 is x1 > 2. Leaf values 1, 2, 3, 4."""
    return {
        "split_start": np.array([0, 2], dtype=np.int64),
        "leaf_start": np.array([0, 4], dtype=np.int64),
        "feature": np.array([0, 1], dtype=np.int32),
        "border": np.array([0.5, 2.0], dtype=np.float32),
        "nan_true": np.array([False, True]),
        "leaf_value": np.array([[1.0], [2.0], [3.0], [4.0]]),
        "scale": np.array([2.0]),
        "bias": np.array([100.0]),
    }


def _catboost_model(trees=None) -> ab.CatBoostRegressorModel:
    model = ab.CatBoostRegressorModel()
    model.trees_ = _catboost_trees() if trees is None else trees
    model.n_features_in_ = 2
    model.n_outputs_ = 1
    model.link_ = "identity"
    model.link_scale_ = 1.0
    return model


def test_lightgbm_arrays_follow_the_split_rules():
    X = np.array([[0.5, 9.0], [0.6, 2.0], [0.6, 2.1], [np.nan, 0.0], [1.0, np.nan]])
    # Row 3: a blank under the rule "none" is read as 0, and 0 <= 0.5 goes left.
    # Row 4: a blank under the rule "NaN" takes the default side, which is left here.
    assert _lightgbm_model().predict(X).tolist() == [11.5, 21.5, 31.5, 11.5, 21.5]


def test_catboost_arrays_follow_the_split_rules():
    X = np.array([[0.5, 2.0], [0.6, 2.0], [0.5, 2.1], [0.6, 2.1], [np.nan, np.nan]])
    # Leaf index = bit 0 + 2 * bit 1. A blank in x0 is below every border, and a blank
    # in x1 is above every border (nan_true).
    assert _catboost_model().predict(X).tolist() == [102.0, 104.0, 106.0, 108.0, 106.0]


def test_catboost_compares_features_as_32_bit_numbers():
    trees = _catboost_trees()
    trees["border"] = np.array([np.float32(0.1), 2.0], dtype=np.float32)
    # 0.1 as a 64-bit number is below float32(0.1). As a 32-bit number it equals the border.
    assert float(np.float32(0.1)) > 0.1
    assert _catboost_model(trees).predict(np.array([[float(np.float32(0.1)), 0.0], [0.1, 0.0]])).tolist() == [102, 102]


def test_wrong_feature_count_is_refused_with_a_message():
    with pytest.raises(ValueError, match="2"):
        _lightgbm_model().predict(np.zeros((1, 3)))


def _changed(trees: dict, name: str, value) -> dict:
    out = {key: array.copy() for key, array in trees.items()}
    out[name] = value
    return out


LIGHTGBM_FAULTS = {
    "child index beyond the nodes": ("right", np.array([7, -3], dtype=np.int32), "child index outside"),
    "child index that makes a loop": ("right", np.array([0, -3], dtype=np.int32), "child index outside"),
    "leaf index beyond the leaves": ("left", np.array([-9, -2], dtype=np.int32), "leaf index outside"),
    "feature beyond the columns": ("feature", np.array([0, 5], dtype=np.int32), "feature the model does not have"),
    "negative feature": ("feature", np.array([-1, 1], dtype=np.int32), "feature the model does not have"),
    "leaf value that is not finite": ("leaf_value", np.array([10.0, np.nan, 30.0, 1.5]), "not a finite number"),
    "threshold array of another length": ("threshold", np.array([0.5]), "differ in length"),
    "offsets beyond the arrays": ("node_start", np.array([0, 2, 9], dtype=np.int64), "offsets"),
    "unknown missing rule": ("missing", np.array([0, 7], dtype=np.int8), "missing values"),
    "text in place of numbers": ("leaf_value", np.array(["a", "b", "c", "d"]), "not number arrays"),
}


@pytest.mark.parametrize("fault", sorted(LIGHTGBM_FAULTS))
def test_a_faulty_lightgbm_array_is_named_and_gives_no_prediction(fault):
    name, value, words = LIGHTGBM_FAULTS[fault]
    model = _lightgbm_model(_changed(_lightgbm_trees(), name, value))
    assert words in (model.tree_problem() or "")
    with pytest.raises(ValueError, match="did not compute predictions"):
        model.predict(np.zeros((2, 2)))
    with pytest.raises(artifact.ArtifactError, match="did not load the model"):
        artifact.check_structure({"model": model})


CATBOOST_FAULTS = {
    "feature beyond the columns": ("feature", np.array([0, 9], dtype=np.int32), "feature the model does not have"),
    "leaf count that does not match the depth": ("leaf_start", np.array([0, 3], dtype=np.int64), "offsets"),
    "leaf values of another width": ("leaf_value", np.ones((4, 2)), "leaf values do not match"),
    "border that is not finite": ("border", np.array([np.inf, 2.0], dtype=np.float32), "not a finite number"),
    "bias of another length": ("bias", np.array([1.0, 2.0]), "scale and bias"),
}


@pytest.mark.parametrize("fault", sorted(CATBOOST_FAULTS))
def test_a_faulty_catboost_array_is_named_and_gives_no_prediction(fault):
    name, value, words = CATBOOST_FAULTS[fault]
    model = _catboost_model(_changed(_catboost_trees(), name, value))
    assert words in (model.tree_problem() or "")
    with pytest.raises(ValueError, match="did not compute predictions"):
        model.predict(np.zeros((2, 2)))


def test_a_catboost_tree_deeper_than_the_library_builds_is_refused():
    depth = 17
    trees = {
        "split_start": np.array([0, depth], dtype=np.int64),
        "leaf_start": np.array([0, 2**depth], dtype=np.int64),
        "feature": np.zeros(depth, dtype=np.int32),
        "border": np.zeros(depth, dtype=np.float32),
        "nan_true": np.array([False, False]),
        "leaf_value": np.zeros((2**depth, 1)),
        "scale": np.array([1.0]),
        "bias": np.array([0.0]),
    }
    assert "deeper" in _catboost_model(trees).tree_problem()


def test_a_missing_array_or_an_unknown_output_rule_is_refused():
    trees = _lightgbm_trees()
    del trees["left"]
    assert "without its tree arrays" in _lightgbm_model(trees).tree_problem()
    model = _lightgbm_model()
    model.link_ = "exec"
    assert "unknown output rule" in model.tree_problem()
    model = _lightgbm_model()
    del model.trees_
    assert "without its fitted values" in model.tree_problem()


@pytest.mark.parametrize("build", [_lightgbm_model, _catboost_model], ids=["lightgbm", "catboost"])
def test_a_model_file_names_one_digiterra_type_and_predicts_the_same(build):
    model = build()
    X = np.array([[0.1, 1.0], [0.9, 1.0], [0.9, 3.0]])
    data = artifact.dumps({"model": model})
    assert artifact.untrusted_types(data) == []
    import skops.io as sio

    asked = set(sio.get_untrusted_types(data=data))
    assert not [name for name in asked if name.startswith(("lightgbm", "catboost"))], asked
    loaded = artifact.loads(data)
    artifact.check_structure(loaded)
    assert loaded["model"].predict(X).tolist() == model.predict(X).tolist()


def test_a_classifier_whose_labels_do_not_match_its_outputs_is_refused():
    model = ab.LightGBMClassifierModel()
    model.trees_ = _lightgbm_trees()
    model.n_features_in_, model.n_outputs_, model.link_, model.link_scale_ = 2, 1, "sigmoid", 1.0
    model.classes_ = np.array(["a", "b"])
    proba = model.predict_proba(np.array([[0.0, 0.0]]))
    assert proba.shape == (1, 2) and abs(proba.sum() - 1) < 1e-12
    assert model.predict(np.array([[0.0, 0.0]])).tolist() == ["b"]
    model.classes_ = np.array(["a", "b", "c"])
    with pytest.raises(ValueError, match="class labels"):
        model.predict_proba(np.array([[0.0, 0.0]]))


# ---------------------------------------------------------------------------
# Registry and routes


def test_the_base_install_has_69_models_and_the_add_on_models_follow_the_libraries():
    from python_scripts.model_registry import ADDON_MODELS_INSTALLED, BASE_MODELS, MODEL_REGISTRY

    assert len(BASE_MODELS) == 69
    assert not BASE_MODELS & set(ab.ADDON_MODELS)
    expected = {name for name, (package, *_rest) in ab.ADDON_MODELS.items() if importlib.util.find_spec(package)}
    assert set(ADDON_MODELS_INSTALLED) == expected
    # The network models of the other optional install are counted apart.
    from python_scripts.model_registry import NN_MODELS

    assert not BASE_MODELS & NN_MODELS
    assert set(MODEL_REGISTRY) == BASE_MODELS | expected | NN_MODELS


def test_the_add_on_route_states_what_is_installed():
    from app import app

    app.config["TESTING"] = True
    with app.test_client() as client:
        answer = client.get("/addon-models").get_json()
    assert answer["install"] == "pip install -r requirements-boost.txt"
    by_name = {m["name"]: m for m in answer["models"]}
    assert set(by_name) == {"LightGBM", "CatBoost", "LightGBM_classifier", "CatBoost_classifier"}
    assert by_name["LightGBM"]["installed"] is HAS_LIGHTGBM
    assert by_name["CatBoost_classifier"]["installed"] is HAS_CATBOOST
    assert by_name["CatBoost"]["task"] == "regression" and by_name["LightGBM_classifier"]["task"] == "classification"


def test_training_without_the_library_gives_the_install_command(monkeypatch):
    # None in sys.modules makes the import fail, as on a base install.
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    monkeypatch.setitem(sys.modules, "catboost", None)
    X, y = np.random.default_rng(0).normal(size=(40, 2)), np.arange(40.0)
    for model in (ab.LightGBMRegressorModel(), ab.CatBoostRegressorModel()):
        with pytest.raises(ab.AddonNotInstalled, match="pip install -r requirements-boost.txt"):
            model.fit(X, y)


def _worker_answer(monkeypatch, answer, returncode=0, stderr=""):
    """Replace the worker process: write `answer` as out.json, or nothing when it is None."""
    import json
    import os

    def start(folder):
        if answer is not None:
            with open(os.path.join(folder, "out.json"), "w", encoding="utf-8") as f:
                json.dump(answer, f)
        return types.SimpleNamespace(returncode=returncode, stderr=stderr, stdout="")

    monkeypatch.setattr(ab, "library_installed", lambda name: True)
    monkeypatch.setattr(ab, "_start_worker", start)


def test_a_library_that_does_not_load_gives_a_message_with_the_cause(monkeypatch):
    _worker_answer(monkeypatch, {"error": "libomp.dylib not found", "error_kind": "load"})
    with pytest.raises(ab.AddonNotInstalled, match="libomp.dylib not found"):
        ab.LightGBMRegressorModel().fit(np.zeros((30, 2)), np.zeros(30))


def test_a_worker_that_ends_without_a_result_gives_a_message_and_no_model(monkeypatch):
    # A worker that the operating system ended (exit code -11) writes no result.
    _worker_answer(monkeypatch, None, returncode=-11, stderr="Segmentation fault")
    model = ab.LightGBMRegressorModel()
    with pytest.raises(RuntimeError, match=r"ended without a result \(exit code -11\)"):
        model.fit(np.zeros((30, 2)), np.zeros(30))
    assert not hasattr(model, "trees_")


def test_the_message_of_the_library_reaches_the_run(monkeypatch):
    _worker_answer(monkeypatch, {"error": "Check failed: (num_leaves) > (1)", "error_kind": "fit"})
    with pytest.raises(ValueError, match="num_leaves"):
        ab.LightGBMRegressorModel().fit(np.zeros((30, 2)), np.zeros(30))


@pytest.mark.parametrize(
    "kind", [pytest.param("lightgbm", marks=needs_lightgbm), pytest.param("catboost", marks=needs_catboost)]
)
def test_a_fit_does_not_load_the_library_into_this_process(kind):
    # On macOS, LightGBM in a process with PyTorch ended the process (three OpenMP libraries).
    # The check runs in a new Python, so an import by another test does not count.
    import subprocess

    code = (
        "import sys, numpy as np\n"
        "from python_scripts.models import addon_boosting as ab\n"
        "X = np.random.default_rng(0).normal(size=(80, 3)); y = X[:, 0]\n"
        f"m = ab.{'LightGBMRegressorModel' if kind == 'lightgbm' else 'CatBoostRegressorModel'}(random_state=0)\n"
        "m.fit(X, y); m.predict(X)\n"
        "print(sorted(n for n in sys.modules if n.split('.')[0] in ('lightgbm', 'catboost')))\n"
    )
    root = __import__("pathlib").Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "[]"


def test_an_add_on_regression_model_takes_one_target_column():
    from python_scripts.model_registry import check_target_count

    with pytest.raises(ValueError, match="one target column"):
        check_target_count("regression", "CatBoost", 2)
    check_target_count("regression", "LightGBM", 1)


# ---------------------------------------------------------------------------
# With the libraries


def _regression_rows():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(400, 6))
    y = 3 * X[:, 0] + np.sin(2 * X[:, 1]) * 4 + X[:, 2] * X[:, 3] + rng.normal(scale=0.3, size=400)
    return X, y


def _with_blanks(X):
    out = X.copy()
    out[np.random.default_rng(8).random(X.shape) < 0.08] = np.nan
    return out


# The library predicts the rows in `_check_rows` in the worker, with the model that the
# worker trained, so the comparison needs no load of the library into the test process.


@needs_lightgbm
@pytest.mark.parametrize("blanks_in_training", [False, True])
def test_lightgbm_regression_gives_the_predictions_of_the_library(blanks_in_training):
    from importlib import metadata

    X, y = _regression_rows()
    train = _with_blanks(X[:300]) if blanks_in_training else X[:300]
    new = np.vstack([X[300:], _with_blanks(X[300:])])
    model = ab.LightGBMRegressorModel(random_state=3)
    model._check_rows = new
    model.fit(train, y[:300])
    assert model.agreement_ <= 1e-9
    np.testing.assert_allclose(model.predict(new), np.ravel(model._check_raw), rtol=0, atol=1e-9)
    assert np.ptp(model.predict(new)) > 1
    assert model.library_ == f"lightgbm {metadata.version('lightgbm')}"
    assert abs(model.feature_importances_.sum() - 1) < 1e-9 and model.feature_importances_.argmax() == 0
    assert not hasattr(model, "booster_") and not any("lightgbm" in type(v).__module__ for v in vars(model).values())


@needs_catboost
@pytest.mark.parametrize("blanks_in_training", [False, True])
def test_catboost_regression_gives_the_predictions_of_the_library(blanks_in_training):
    X, y = _regression_rows()
    train = _with_blanks(X[:300]) if blanks_in_training else X[:300]
    new = np.vstack([X[300:], _with_blanks(X[300:])])
    model = ab.CatBoostRegressorModel(iterations=150, random_state=3)
    model._check_rows = new
    model.fit(train, y[:300])
    assert model.agreement_ <= 1e-9
    np.testing.assert_allclose(model.predict(new), np.ravel(model._check_raw), rtol=0, atol=1e-9)
    assert np.ptp(model.predict(new)) > 1
    assert not any("catboost" in type(v).__module__ for v in vars(model).values())


def _class_rows(n_classes: int):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(360, 5))
    score = X[:, 0] + 0.8 * X[:, 1] * X[:, 2]
    edges = np.quantile(score, np.linspace(0, 1, n_classes + 1)[1:-1])
    labels = np.array(["low", "mid", "top"][:n_classes] if n_classes == 3 else ["no", "yes"])
    return X, labels[np.digitize(score, edges)]


def _probabilities(raw: np.ndarray, n_classes: int) -> np.ndarray:
    """Probabilities from the raw scores of the library, with SciPy and not with the code under test."""
    from scipy.special import expit, softmax

    if n_classes == 2:
        positive = expit(np.ravel(raw))
        return np.column_stack([1 - positive, positive])
    return softmax(np.asarray(raw).reshape(-1, n_classes), axis=1)


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize(
    "kind", [pytest.param("lightgbm", marks=needs_lightgbm), pytest.param("catboost", marks=needs_catboost)]
)
def test_classification_gives_the_probabilities_of_the_library(kind, n_classes):
    X, y = _class_rows(n_classes)
    if kind == "lightgbm":
        model = ab.LightGBMClassifierModel(random_state=3)
    else:
        model = ab.CatBoostClassifierModel(iterations=120, random_state=3)
    model._check_rows = X[270:]
    model.fit(X[:270], y[:270])
    expected = _probabilities(model._check_raw, n_classes)
    assert list(model.classes_) == sorted(set(y))
    np.testing.assert_allclose(model.predict_proba(X[270:]), expected, rtol=0, atol=1e-12)
    assert list(model.predict(X[270:])) == [model.classes_[i] for i in expected.argmax(axis=1)]
    assert np.mean(model.predict(X[270:]) == y[270:]) > 0.6


def _fitted(kind: str):
    X, y = _regression_rows()
    if kind == "lightgbm":
        return ab.LightGBMRegressorModel(random_state=5).fit(X[:300], y[:300]), X[300:]
    return ab.CatBoostRegressorModel(iterations=100, random_state=5).fit(X[:300], y[:300]), X[300:]


@pytest.mark.parametrize(
    "kind", [pytest.param("lightgbm", marks=needs_lightgbm), pytest.param("catboost", marks=needs_catboost)]
)
def test_a_trained_model_file_opens_without_the_library(kind, monkeypatch):
    model, new = _fitted(kind)
    expected = model.predict(new)
    data = artifact.dumps({"model": model})
    assert artifact.untrusted_types(data) == []

    # Any import of either library after this line fails, as on a base install.
    monkeypatch.setitem(sys.modules, "lightgbm", None)
    monkeypatch.setitem(sys.modules, "catboost", None)
    with pytest.raises(ImportError):
        importlib.import_module(kind)
    loaded = artifact.loads(data)
    artifact.check_structure(loaded)
    assert loaded["model"].predict(new).tolist() == expected.tolist()


@pytest.mark.parametrize(
    "kind", [pytest.param("lightgbm", marks=needs_lightgbm), pytest.param("catboost", marks=needs_catboost)]
)
def test_a_changed_tree_in_a_trained_model_file_is_refused(kind):
    model, new = _fitted(kind)
    loaded = artifact.loads(artifact.dumps({"model": model}))["model"]
    loaded.trees_["feature"][0] = 10_000
    with pytest.raises(artifact.ArtifactError, match="feature the model does not have"):
        artifact.check_structure({"model": loaded})
    with pytest.raises(ValueError, match="did not compute predictions"):
        loaded.predict(new)


@pytest.mark.parametrize(
    "kind", [pytest.param("lightgbm", marks=needs_lightgbm), pytest.param("catboost", marks=needs_catboost)]
)
def test_the_seed_repeats_the_model_and_the_core_count_does_not_change_it(kind):
    X, y = _regression_rows()
    build = (
        (lambda **kw: ab.LightGBMRegressorModel(subsample=0.7, subsample_freq=1, colsample_bytree=0.7, **kw))
        if kind == "lightgbm"
        else (lambda **kw: ab.CatBoostRegressorModel(iterations=80, **kw))
    )
    first = build(random_state=1).fit(X[:300], y[:300]).predict(X[300:])
    again = build(random_state=1).fit(X[:300], y[:300]).predict(X[300:])
    two_cores = build(random_state=1, n_jobs=2).fit(X[:300], y[:300]).predict(X[300:])
    other_seed = build(random_state=2).fit(X[:300], y[:300]).predict(X[300:])
    assert first.tolist() == again.tolist() == two_cores.tolist()
    assert first.tolist() != other_seed.tolist()


@needs_catboost
def test_a_typed_l2_leaf_reg_turns_off_the_automatic_learning_rate():
    X, y = _regression_rows()
    blank = ab.CatBoostRegressorModel(iterations=50, random_state=0).fit(X, y)
    typed = ab.CatBoostRegressorModel(iterations=50, l2_leaf_reg=3.0, random_state=0).fit(X, y)
    assert blank.learning_rate_ > 0.05
    assert abs(typed.learning_rate_ - 0.03) < 1e-6


@needs_lightgbm
def test_lightgbm_with_too_few_rows_predicts_one_value():
    # The page explains this under min_child_samples. The test keeps the explanation true.
    X, y = _regression_rows()
    model = ab.LightGBMRegressorModel(random_state=0).fit(X[:30], y[:30])
    assert len(set(model.predict(X[300:]).tolist())) == 1
    smaller_leaves = ab.LightGBMRegressorModel(min_child_samples=3, random_state=0).fit(X[:30], y[:30])
    assert len(set(smaller_leaves.predict(X[300:]).tolist())) > 1


@needs_lightgbm
def test_an_unsupported_objective_is_refused():
    X, y = _regression_rows()
    with pytest.raises(ValueError, match="not supported"):
        ab.LightGBMRegressorModel(objective="poisson").fit(X, np.abs(y))


@needs_catboost
def test_an_unsupported_loss_function_is_refused():
    X, y = _regression_rows()
    with pytest.raises(ValueError, match="RMSE or MAE"):
        ab.CatBoostRegressorModel(loss_function="Poisson").fit(X, np.abs(y))


@pytest.mark.parametrize(
    ("name", "csv", "features", "target", "param", "value"),
    [
        pytest.param("LightGBM", "examples/diabetes.csv", list(range(10)), [10], "num_leaves", 7, marks=needs_lightgbm),
        pytest.param("CatBoost", "examples/diabetes.csv", list(range(10)), [10], "depth", 4, marks=needs_catboost),
        pytest.param(
            "LightGBM_classifier", "examples/iris.csv", [0, 1, 2, 3], [4], "n_estimators", 20, marks=needs_lightgbm
        ),
        pytest.param(
            "CatBoost_classifier", "examples/iris.csv", [0, 1, 2, 3], [4], "iterations", 40, marks=needs_catboost
        ),
    ],
)
def test_a_typed_value_reaches_the_fitted_add_on_model(name, csv, features, target, param, value):
    from app import app
    from tests.unit.test_pipelines import _train

    store = {}
    _train(store, csv, features, target, name, modelingMode="advanced", estimatorParams={param: value})
    model = store["model"]
    fitted = model.steps[-1][1] if hasattr(model, "steps") else model
    assert fitted.get_params()[param] == value
    answer = app.test_client().get(f"/model-defaults/{name}").get_json()
    assert answer["editable"] is True
    shown = {p["name"]: p["default"] for p in answer["params"]}[param]
    assert shown != value


# --- the worker process: a lost worker, Stop, and the end of DiGiTerra -------


def _long_fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 20))
    return ab.LightGBMRegressorModel(n_estimators=100000), X, X[:, 0] + rng.normal(size=4000)


def _worker_processes() -> list[str]:
    import subprocess

    return subprocess.run(["pgrep", "-f", "addon_fit_worker.py"], capture_output=True, text=True).stdout.split()


@needs_lightgbm
def test_a_worker_that_is_ended_once_from_outside_is_started_again(monkeypatch):
    real, starts = ab._start_worker, []

    def lost_the_first_time(folder):
        starts.append(folder)
        return types.SimpleNamespace(returncode=-9, stderr="") if len(starts) == 1 else real(folder)

    monkeypatch.setattr(ab, "_start_worker", lost_the_first_time)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 3))
    model = ab.LightGBMRegressorModel(n_estimators=5).fit(X, X[:, 0])
    assert len(starts) == 2 and model.predict(X).shape == (120,)


def test_a_worker_lost_twice_is_an_error_of_its_own_kind(monkeypatch):
    monkeypatch.setattr(ab, "library_installed", lambda name: True)
    monkeypatch.setattr(ab, "_start_worker", lambda folder: types.SimpleNamespace(returncode=-9, stderr=""))
    with pytest.raises(ab.AddonWorkerLost, match="exit code -9.*second start"):
        ab.LightGBMRegressorModel().fit(np.zeros((50, 2)), np.zeros(50))


@needs_lightgbm
@pytest.mark.skipif(sys.platform == "win32", reason="the process list is read with pgrep")
def test_stop_ends_the_worker_and_removes_its_folder(monkeypatch):
    import glob
    import tempfile
    import threading
    import time

    from python_scripts.preprocessing.progress_tracker import RunCancelled

    before = set(glob.glob(tempfile.gettempdir() + "/digiterra_addon_fit_*"))
    stop = threading.Event()
    ab.set_stop_check(stop.is_set)
    threading.Timer(2.0, stop.set).start()
    model, X, y = _long_fit()
    started = time.monotonic()
    try:
        with pytest.raises(RunCancelled):
            model.fit(X, y)
    finally:
        ab.set_stop_check(None)
    assert time.monotonic() - started < 20
    assert set(glob.glob(tempfile.gettempdir() + "/digiterra_addon_fit_*")) == before


@needs_lightgbm
@pytest.mark.skipif(sys.platform == "win32", reason="the process list is read with pgrep")
def test_the_worker_ends_and_removes_its_folder_when_the_process_that_started_it_is_ended():
    import glob
    import signal
    import subprocess
    import tempfile
    import time

    before_folders = set(glob.glob(tempfile.gettempdir() + "/digiterra_addon_fit_*"))
    before = set(_worker_processes())
    code = (
        "import numpy as np\n"
        "from python_scripts.models import addon_boosting as ab\n"
        "rng = np.random.default_rng(0); X = rng.normal(size=(4000, 20))\n"
        "ab.LightGBMRegressorModel(n_estimators=100000).fit(X, X[:, 0] + rng.normal(size=4000))\n"
    )
    parent = subprocess.Popen([sys.executable, "-c", code])
    try:
        deadline = time.monotonic() + 30
        while not set(_worker_processes()) - before and time.monotonic() < deadline:
            time.sleep(0.2)
        assert set(_worker_processes()) - before, "the worker did not start"
    finally:
        parent.send_signal(signal.SIGKILL)
        parent.wait()
    deadline = time.monotonic() + 15
    while set(_worker_processes()) - before and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not set(_worker_processes()) - before
    assert set(glob.glob(tempfile.gettempdir() + "/digiterra_addon_fit_*")) == before_folders


def test_a_fold_without_a_fit_is_counted_and_leaves_no_nan_in_the_summary():
    import json

    from python_scripts.helpers import _build_cv_summary

    results = {"fit_time": np.ones(5), "test_r2": np.array([0.5, np.nan, 0.7, 0.6, 0.6])}
    summary, _ = _build_cv_summary(results, {"r2": "r2"})
    rows = summary.to_dict("records")
    json.loads(json.dumps(rows, allow_nan=False))
    assert rows[0]["Mean"] == pytest.approx(0.6)
    assert "Folds without a fit" in rows[1]["Metric"] and rows[1]["Mean"] == 1 and "5 folds" in rows[1]["Metric"]
    complete, _ = _build_cv_summary({"test_r2": np.array([0.5, 0.7])}, {"r2": "r2"})
    assert len(complete) == 1


@needs_lightgbm
@pytest.mark.skipif(sys.platform == "win32", reason="the process list is read with pgrep")
def test_stop_in_the_app_ends_the_fit_and_frees_the_training_slot():
    import time
    import uuid

    import pandas as pd

    from app import app
    from core import jobs
    from python_scripts.preprocessing.progress_tracker import get_result
    from tests.unit.test_features_2026_12_19 import _request, _upload

    rng = np.random.default_rng(5)
    frame = pd.DataFrame(rng.normal(size=(4000, 6)), columns=list("abcdef"))
    frame["y"] = frame["a"] + rng.normal(size=4000)
    before = set(_worker_processes())
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        assert _upload(client, frame).status_code == 200
        body = {"indicators": list(range(6)), "predictors": [6], "stratify": 0, "outputType": "Regressor"}
        assert client.post("/preprocess", json=body).status_code == 200
        request = _request(
            list(range(6)), [6], "LightGBM", modelingMode="advanced", estimatorParams={"n_estimators": 500000}
        )
        r = client.post("/process", json=request)
        assert r.status_code in (200, 202), r.get_json()
        run_id = r.get_json()["session_id"]
        deadline = time.monotonic() + 60
        while not set(_worker_processes()) - before and time.monotonic() < deadline:
            assert get_result(run_id) is None, get_result(run_id)
            time.sleep(0.2)
        assert set(_worker_processes()) - before, "the fit did not start"
        assert client.post("/stop-run").get_json()["stopped"] is True
        deadline = time.monotonic() + 15
        while (run_id in jobs._stopping or set(_worker_processes()) - before) and time.monotonic() < deadline:
            time.sleep(0.2)
        # The thread of the stopped run has ended, so the run no longer counts toward the limit.
        assert run_id not in jobs._stopping
        assert not set(_worker_processes()) - before
        assert get_result(run_id)["cancelled"] is True


def test_a_worker_that_does_not_load_its_library_in_time_is_ended_with_a_message(monkeypatch, tmp_path):
    import time

    # A stand-in worker that never writes started.txt, as the Windows worker did while NumPy loaded.
    stuck = tmp_path / "stuck_worker.py"
    stuck.write_text("import time\ntime.sleep(600)\n", encoding="utf-8")
    monkeypatch.setattr(ab, "_WORKER", str(stuck))
    monkeypatch.setattr(ab, "library_installed", lambda name: True)
    monkeypatch.setenv("DIGITERRA_ADDON_START_SECONDS", "2")
    began = time.monotonic()
    with pytest.raises(ab.AddonWorkerLost, match="did not load its library within 2 seconds"):
        ab.LightGBMRegressorModel().fit(np.zeros((50, 2)), np.zeros(50))
    assert time.monotonic() - began < 30


def test_the_worker_does_not_read_its_standard_input():
    # On Windows, a pending read on the standard input pipe blocked the loading of NumPy
    # in the worker (GitHub run 51545843212), so the worker watches a process id instead.
    import inspect

    from python_scripts.models import addon_fit_worker

    assert "stdin" not in inspect.getsource(addon_fit_worker).replace("standard input", "")
    assert "stdin=subprocess.DEVNULL" in inspect.getsource(ab._start_worker)

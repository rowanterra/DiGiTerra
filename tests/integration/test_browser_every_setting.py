"""Browser test: the settings of every model on the page, in every mode.

For each model of the Simple, Advanced and AutoML lists:
- the page shows the settings of the selected model,
- a run with the starting values builds the estimator that scikit-learn builds by
  default, apart from the values listed in OTHER_START,
- each field, changed alone, changes the estimator of the run.

The page posts the run to an intercepted /process, and planned_estimator builds the
estimator for that request as the trainer does, without a fit.
"""

import inspect
import warnings

import numpy as np
import pytest

from core.files import error_text
from python_scripts.app_model_training import MODEL_REGISTRY
from python_scripts.estimator_params import planned_estimator
from python_scripts.models.regression_models.penalty import PENALTY_ALPHA
from python_scripts.preprocessing.utilities import NON_NEGATIVE_MODELS

from .test_browser_advanced import Session, base_url, browser  # noqa: F401

LISTS = {
    "Numeric": ("synthetic_regression.csv", "A-J", "K", "NModels"),
    "Classifier": ("iris.csv", "A-D", "E", "ClassModels"),
    "Cluster": ("iris_clustering.csv", "A-D", "", "ClModels"),
}

CLUSTER_MODELS = {name for name, (_, kind) in MODEL_REGISTRY.items() if kind == "cluster"}

# The Simple form has the settings of these models. The other models run with their defaults.
SIMPLE_WITH_SETTINGS = {
    "Numeric": {
        "Polynomial",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "RF",
        "gradient_boosting",
        "SVM",
        "MLP",
        "K-Nearest",
    },
    "Classifier": {"Logistic_classifier", "Perceptron", "RF_classifier", "SVC_classifier", "MLP_classifier"},
    "Cluster": {"kmeans", "agglo", "gmm"},
}

# Starting values that are written in another way than the default of scikit-learn 1.9 and
# give the same fit. "deprecated" and "warn" are markers for a parameter left alone.
SMALLER_PENALTY = ("Lasso", "ElasticNet", "LassoLars", "Quantile")
SAME_FIT = {
    "criterion": ("friedman_mse", "deprecated"),
    "penalty": ("l2", "deprecated"),
    "probability": (False, "deprecated"),
    "copy": (False, "warn"),
    "max_samples": (1.0, None),
    "alphas": ([0.1, 1, 10], (0.1, 1.0, 10.0)),
    "gcv_mode": ("auto", None),
}

SHOWN = """() => {
    const shown = (e) => {
        for (let n = e; n && n.nodeType === 1; n = n.parentElement) {
            if (getComputedStyle(n).display === 'none') return false;
        }
        return true;
    };
    const mode = document.querySelector('input[name="modelingMode"]:checked').value;
    const root = document.getElementById(`${mode}ModelingSection`);
    const panels = [...root.querySelectorAll('[id$="Fields"]')]
        .filter((p) => !p.parentElement.closest('[id$="Fields"]'));
    const fields = panels.filter(shown).flatMap((p) => [...p.querySelectorAll('input, select')]);
    return fields.map((e) => ({
        id: e.id, kind: e.tagName === 'SELECT' ? 'select' : e.type, value: e.value, shown: shown(e),
        placeholder: e.placeholder || '', min: e.min || '', max: e.max || '',
        first: e.options && e.options.length ? e.options[0].text : '',
        options: [...(e.options || [])].map((o) => o.value),
    }));
}"""

SET = """([id, value]) => {
    const e = document.getElementById(id);
    if (e.type === 'checkbox') e.checked = value; else e.value = value;
    e.dispatchEvent(new Event('change', { bubbles: true }));
}"""


class Form(Session):
    """The Modeling page for one task, with the run of each mode."""

    def choose_mode(self, mode):
        self.mode = mode
        self.page.check(f"#{mode}Mode", force=True)

    def models(self, select):
        return self.page.evaluate(
            """(id) => [...document.getElementById(id).options]
                .filter((o) => o.value && !o.disabled).map((o) => o.value)""",
            select,
        )

    def choose_model(self, select, model):
        self.page.select_option("#" + select, model)
        self.page.wait_for_timeout(120)
        # The page draws the fields of some models from an answer of the server, which can come later.
        self.page.wait_for_function(
            "() => !ESTIMATOR_FIELD_MODELS.includes(advancedSelectedModel())"
            " || document.getElementById('advancedEstimatorFields').childElementCount"
        )

    def set(self, field, value):
        self.page.evaluate(SET, [field, value])

    def run(self):
        # The page starts no run before the last one has ended.
        self.page.wait_for_function("() => !aRunIsGoingOn()", timeout=10000)
        before = len(self.payloads)
        form = {"simple": "processForm", "advanced": "advancedOptimizationForm", "automl": "automlForm"}[self.mode]
        self.page.evaluate("(id) => document.getElementById(id).requestSubmit()", form)
        for _ in range(200):
            if len(self.payloads) > before:
                return self.payloads[-1]
            self.page.wait_for_timeout(20)
        raise AssertionError("no run was posted")


def _params(payload):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = planned_estimator(
            payload["models"], payload["hyperparameters"], payload["nonreq"], payload["estimatorParams"]
        )
    defaults = {n: p.default for n, p in inspect.signature(type(model).__init__).parameters.items() if n != "self"}
    return {n: v for n, v in model.get_params(deep=False).items() if n != "random_state"}, defaults


def _same(a, b):
    return a is b or (a == b and isinstance(a, bool) == isinstance(b, bool))


def _other_than_default(payload):
    params, defaults = _params(payload)
    # The alpha of 1 sets every coefficient to 0 on scaled data, so these models start with a smaller one.
    if params.get("alpha") == PENALTY_ALPHA and payload["models"] in SMALLER_PENALTY:
        params = {name: value for name, value in params.items() if name != "alpha"}
    return {
        name: (value, defaults[name])
        for name, value in params.items()
        if name in defaults and not _same(value, defaults[name]) and SAME_FIT.get(name) != (value, defaults[name])
    }


# Another value for the text fields. The other text fields take a whole number.
TEXT = {
    "minkowski": "manhattan",
    "rbf": "linear",
    "k-means++": "random",
    "random": "k-means++",
    "loss": "accuracy",
}


def _another_value(field):
    """A value that the field does not have at the start and that the page accepts."""
    start = field["value"]
    if field["kind"] == "select":
        shown = start or field["options"][0]
        default = "Default, " in field["first"]
        return (
            next(o for o in reversed(field["options"]) if o not in ("", shown))
            if not default
            else ("false" if "True" in field["first"] else "true")
        )
    if field["kind"] == "number":
        low, high = (float(field[side]) if field[side] else None for side in ("min", "max"))
        try:
            number = float(start or field["placeholder"])
        except ValueError:
            return "0.5" if high == 1 else "3"
        whole = number == int(number) and high is None
        other = [number + 1, number * 2] if whole else [number / 2, number * 2, 0.5]
        other = [v for v in other if v != number and (low is None or v >= low) and (high is None or v <= high)]
        return str(int(other[0]) if whole else other[0])
    if "ClassWeight" in field["id"] or "class_weight" in field["id"]:
        return "balanced"
    return TEXT.get(start, "7")


@pytest.fixture(params=list(LISTS))
def form(request, browser, base_url):  # noqa: F811
    file, features, target, _ = LISTS[request.param]
    f = Form(browser, base_url)
    f.task = request.param
    f.upload_and_preprocess(file, request.param, features, target)
    yield f
    f.close()


@pytest.mark.parametrize("mode", ["simple", "advanced"])
def test_the_page_shows_the_settings_and_the_run_uses_them(form, mode):
    form.choose_mode(mode)
    select = mode + LISTS[form.task][3]
    faults = []
    for model in form.models(select):
        form.choose_model(select, model)
        fields = form.page.evaluate(SHOWN)
        if not fields:
            if mode == "advanced" or model in SIMPLE_WITH_SETTINGS[form.task]:
                faults.append(f"{model}: no settings on the page")
            continue
        if other := _other_than_default(form.run()):
            faults.append(f"{model}: starts with {other}")
        for switch in [f["id"] for f in fields if f["kind"] == "checkbox"]:
            form.set(switch, True)
        start = form.run()
        if other := _other_than_default(start):
            faults.append(f"{model} with More options: starts with {other}")
        base, _ = _params(start)
        for kernel in [f["id"] for f in fields if f["id"].lower().endswith("kernel")]:
            form.set(kernel, "poly")
            base, _ = _params(form.run())
        for field in form.page.evaluate(SHOWN):
            if field["kind"] == "checkbox":
                continue
            if not field["shown"]:
                faults.append(f"{model}: {field['id']} is hidden")
            value = _another_value(field)
            second_layer = field["id"][:-1] + "2" if field["id"].lower().endswith("hidden_layer_sizes3") else None
            if second_layer:
                form.set(second_layer, "5")
            form.set(field["id"], value)
            try:
                changed, _ = _params(form.run())
            except Exception as error:
                faults.append(f"{model}: {field['id']} = {value!r} stops the run: {error}")
            else:
                if all(_same(changed[name], base[name]) for name in base):
                    faults.append(f"{model}: {field['id']} = {value!r} does not reach the model")
            form.set(field["id"], field["value"])
            if second_layer:
                form.set(second_layer, "")
    assert not form.errors, form.errors
    assert not faults, "\n".join(faults)


def _small_data(task):
    """Sixty scaled rows with four features, as a run gives them to the estimator."""
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 4))
    y = X[:, 0] - 2 * X[:, 1] + rng.normal(scale=0.3, size=60)
    if task == "Classifier":
        return X, np.digitize(y, np.quantile(y, [1 / 3, 2 / 3]))
    return X, (y - y.mean()) / y.std()


def _fit(payload, data):
    X, y = data
    if payload["models"] in NON_NEGATIVE_MODELS:
        X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = planned_estimator(
            payload["models"], payload["hyperparameters"], payload["nonreq"], payload["estimatorParams"]
        )
        model.fit(X) if payload["models"] in CLUSTER_MODELS else model.fit(X, y)


@pytest.mark.parametrize("mode", ["simple", "advanced"])
def test_each_choice_of_each_list_can_be_fitted(form, mode):
    """A choice on the page can be fitted, or the page names the other setting that the choice needs."""
    form.choose_mode(mode)
    data = _small_data(form.task)
    faults = []
    for model in form.models(mode + LISTS[form.task][3]):
        form.choose_model(mode + LISTS[form.task][3], model)
        for switch in [f["id"] for f in form.page.evaluate(SHOWN) if f["kind"] == "checkbox"]:
            form.set(switch, True)
        for field in [f for f in form.page.evaluate(SHOWN) if f["kind"] == "select"]:
            for option in field["options"]:
                form.set(field["id"], option)
                try:
                    _fit(form.run(), data)
                except Exception as error:
                    # A choice that needs another setting too has a sentence that names that setting.
                    if error_text(error) == str(error):
                        faults.append(f"{model}: {field['id']} = {option!r}: {type(error).__name__} {str(error)[:160]}")
            form.set(field["id"], field["value"])
    assert not faults, "\n".join(faults)

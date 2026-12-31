"""The guided page and the two small routes it needs.

/guided serves one page with a Guided and a Full mode. /column-types tells
the page which uploaded columns are numeric and how many distinct values
each holds, so it can propose a target and a task. /model-defaults/<name>
returns the estimator's own parameter names and defaults for every trainable
model, so the page's hyperparameter table cannot drift from the library.
"""

from __future__ import annotations

import functools
import inspect

import numpy as np
import pandas as pd
from flask import Blueprint, jsonify, render_template

from core.citation import citation
from core.constants import HTTP_BAD_REQUEST, HTTP_NOT_FOUND
from core.helpers import with_prefix
from core.state import get_session_storage
from python_scripts import config
from python_scripts.estimator_params import RUN_SEED, built_estimator
from python_scripts.model_registry import _PASSTHROUGH_CLASSIFIERS, MODEL_REGISTRY, NN_MODELS, page_name
from python_scripts.models.addon_boosting import ADDON_MODELS, addon_status
from python_scripts.models.addon_boosting import INSTALL_COMMAND as BOOST_INSTALL_COMMAND
from python_scripts.nn import INSTALL_COMMAND
from python_scripts.nn.trainers import NN_MODEL_INFO, SMALL_TABLE_ROWS, TABICL_MODELS, estimator_module
from python_scripts.preprocessing.column_view import SKIPPED_KINDS
from routes.table_view import columns_of_the_table

bp = Blueprint("guided", __name__)

# Registry name -> scikit-learn class of the estimator the trainer builds. The
# classifiers in model_registry._PASSTHROUGH_CLASSIFIERS read these names through the
# trainer; every other model has the typed values set on the built estimator by
# python_scripts.estimator_params. Multi-output wrappers take the inner class.
_SKLEARN_CLASS = {
    "AdaBoost_classifier": ("sklearn.ensemble", "AdaBoostClassifier"),
    "Bagging_classifier": ("sklearn.ensemble", "BaggingClassifier"),
    "BernoulliNB_classifier": ("sklearn.naive_bayes", "BernoulliNB"),
    "CategoricalNB_classifier": ("sklearn.naive_bayes", "CategoricalNB"),
    "ComplementNB_classifier": ("sklearn.naive_bayes", "ComplementNB"),
    "DecisionTree_classifier": ("sklearn.tree", "DecisionTreeClassifier"),
    "ExtraTrees_classifier": ("sklearn.ensemble", "ExtraTreesClassifier"),
    "GaussianNB_classifier": ("sklearn.naive_bayes", "GaussianNB"),
    "GradientBoosting_classifier": ("sklearn.ensemble", "GradientBoostingClassifier"),
    "HistGradientBoosting_classifier": ("sklearn.ensemble", "HistGradientBoostingClassifier"),
    "KNeighbors_classifier": ("sklearn.neighbors", "KNeighborsClassifier"),
    "LDA_classifier": ("sklearn.discriminant_analysis", "LinearDiscriminantAnalysis"),
    "LinearSVC_classifier": ("sklearn.svm", "LinearSVC"),
    "MultinomialNB_classifier": ("sklearn.naive_bayes", "MultinomialNB"),
    "NuSVC_classifier": ("sklearn.svm", "NuSVC"),
    "PassiveAggressive_classifier": ("sklearn.linear_model", "PassiveAggressiveClassifier"),
    "QDA_classifier": ("sklearn.discriminant_analysis", "QuadraticDiscriminantAnalysis"),
    "Ridge_classifier": ("sklearn.linear_model", "RidgeClassifier"),
    "SGD_classifier": ("sklearn.linear_model", "SGDClassifier"),
    "Linear": ("sklearn.linear_model", "LinearRegression"),
    "BayesianRidge": ("sklearn.linear_model", "BayesianRidge"),
    "ARDRegression": ("sklearn.linear_model", "ARDRegression"),
    "Ridge": ("sklearn.linear_model", "Ridge"),
    "Lasso": ("sklearn.linear_model", "Lasso"),
    "ElasticNet": ("sklearn.linear_model", "ElasticNet"),
    "SVM": ("sklearn.svm", "SVR"),
    "RF": ("sklearn.ensemble", "RandomForestRegressor"),
    "ExtraTrees": ("sklearn.ensemble", "ExtraTreesRegressor"),
    "MLP": ("sklearn.neural_network", "MLPRegressor"),
    "K-Nearest": ("sklearn.neighbors", "KNeighborsRegressor"),
    "gradient_boosting": ("sklearn.ensemble", "GradientBoostingRegressor"),
    "AdaBoost": ("sklearn.ensemble", "AdaBoostRegressor"),
    "Bagging": ("sklearn.ensemble", "BaggingRegressor"),
    "DecisionTree": ("sklearn.tree", "DecisionTreeRegressor"),
    "ElasticNetCV": ("sklearn.linear_model", "ElasticNetCV"),
    "HistGradientBoosting": ("sklearn.ensemble", "HistGradientBoostingRegressor"),
    "Huber": ("sklearn.linear_model", "HuberRegressor"),
    "LARS": ("sklearn.linear_model", "Lars"),
    "LARSCV": ("sklearn.linear_model", "LarsCV"),
    "LassoCV": ("sklearn.linear_model", "LassoCV"),
    "LassoLars": ("sklearn.linear_model", "LassoLars"),
    "LinearSVR": ("sklearn.svm", "LinearSVR"),
    "NuSVR": ("sklearn.svm", "NuSVR"),
    "OMP": ("sklearn.linear_model", "OrthogonalMatchingPursuit"),
    "PassiveAggressive": ("sklearn.linear_model", "PassiveAggressiveRegressor"),
    "Quantile": ("sklearn.linear_model", "QuantileRegressor"),
    "RadiusNeighbors": ("sklearn.neighbors", "RadiusNeighborsRegressor"),
    "RANSAC": ("sklearn.linear_model", "RANSACRegressor"),
    "RidgeCV": ("sklearn.linear_model", "RidgeCV"),
    "SGD": ("sklearn.linear_model", "SGDRegressor"),
    "TheilSen": ("sklearn.linear_model", "TheilSenRegressor"),
    "Logistic_classifier": ("sklearn.linear_model", "LogisticRegression"),
    "MLP_classifier": ("sklearn.neural_network", "MLPClassifier"),
    "RF_classifier": ("sklearn.ensemble", "RandomForestClassifier"),
    "SVC_classifier": ("sklearn.svm", "SVC"),
    "kmeans": ("sklearn.cluster", "KMeans"),
    "gmm": ("sklearn.mixture", "GaussianMixture"),
    "agglo": ("sklearn.cluster", "AgglomerativeClustering"),
    "dbscan": ("sklearn.cluster", "DBSCAN"),
    "birch": ("sklearn.cluster", "Birch"),
    "spectral": ("sklearn.cluster", "SpectralClustering"),
    "affinity_propagation": ("sklearn.cluster", "AffinityPropagation"),
    "bisecting_kmeans": ("sklearn.cluster", "BisectingKMeans"),
    "hdbscan": ("sklearn.cluster", "HDBSCAN"),
    "meanshift": ("sklearn.cluster", "MeanShift"),
    "minibatch_kmeans": ("sklearn.cluster", "MiniBatchKMeans"),
    "optics": ("sklearn.cluster", "OPTICS"),
    "Polynomial": ("python_scripts.models.regression_models.train_polynomial", "PolynomialRegression"),
    "Perceptron": ("sklearn.linear_model", "Perceptron"),
    # Models of the boosting add-on. The classes are DiGiTerra's, with the parameter names of the library.
    "LightGBM": ("python_scripts.models.addon_boosting", "LightGBMRegressorModel"),
    "CatBoost": ("python_scripts.models.addon_boosting", "CatBoostRegressorModel"),
    "LightGBM_classifier": ("python_scripts.models.addon_boosting", "LightGBMClassifierModel"),
    "CatBoost_classifier": ("python_scripts.models.addon_boosting", "CatBoostClassifierModel"),
}
# The optional networks are DiGiTerra classes with the scikit-learn interface.
_SKLEARN_CLASS.update({name: (estimator_module(name), info[1]) for name, info in NN_MODEL_INFO.items()})

# Explanations of the network settings for the Advanced form.
_NN_PARAM_HELP = {
    "n_layers": "Number of hidden layers of the dense network, or of residual blocks of the residual network.",
    "layer_width": "Number of units in each hidden layer.",
    "dropout": "Share of units left out at random in each training step, from 0 to below 1. "
    "A larger value reduces overfitting.",
    "learning_rate": "Step size of the AdamW optimizer.",
    "weight_decay": "Penalty on large weights in the AdamW optimizer. A larger value reduces overfitting.",
    "batch_size": "Rows in one training step. With auto the size is one tenth of the fitting rows, "
    "at least 16 and at most 256.",
    "max_epochs": "Largest number of passes over the fitting rows.",
    "patience": "The fit stops when the validation loss has not improved for this number of passes, "
    "and keeps the weights of the best pass.",
    "validation_fraction": "Share of the training rows held out and used to choose the stopping pass. "
    "The test rows are not used for this.",
    "n_estimators": "Number of passes over the table, each with another order of the columns and another "
    "scaling. The prediction is the mean of the passes. A larger number takes more time. From 1 to 32. "
    "A table with few feature columns has few distinct passes: with 3 columns, 6 or more passes "
    "give the same predictions.",
}

_TABICL_NOTE = (
    "TabICL 2 is a pretrained model. DiGiTerra does not train its weights on the table. "
    "The first run downloads the weights file, about 110 MB, from huggingface.co. "
    "The model file of a run contains the training rows. Default values are shown in gray."
)


@bp.route("/guided")
def guided():
    """Render the guided page."""
    return render_template(
        "guided.html",
        api_root=config.URL_PREFIX,
        static_root=with_prefix("/static"),
        full_page=with_prefix("/"),
        citation=citation(),
    )


@bp.route("/models")
def models():
    """Every trainable model, grouped by task, in registry order."""
    out = {"regression": [], "classification": [], "cluster": []}
    for name, (train_fn, task) in MODEL_REGISTRY.items():
        # The networks are offered on the Advanced form of the full page only.
        if train_fn is None or name in NN_MODELS:
            continue
        out[task].append({"name": name, "label": page_name(name), "editable": name in _SKLEARN_CLASS})
    return jsonify(out)


@bp.route("/nn-models")
def nn_models():
    """The optional network models that this installation offers, for the Advanced model lists."""
    models = [
        {
            "name": name,
            "task": NN_MODEL_INFO[name][0],
            "label": NN_MODEL_INFO[name][2],
            "pretrained": name in TABICL_MODELS,
        }
        for name in NN_MODEL_INFO
        if name in NN_MODELS
    ]
    return jsonify(
        {
            "installed": bool(models),
            "install_command": INSTALL_COMMAND,
            "small_table_rows": SMALL_TABLE_ROWS,
            "models": models,
        }
    )


@bp.route("/addon-models")
def addon_models():
    """Models of the boosting add-on, and whether the library of each is installed."""
    status = addon_status()
    listed = [
        {
            "name": name,
            "label": label,
            "task": task,
            "library": package,
            "installed": name in MODEL_REGISTRY,
            "version": status[package]["version"],
        }
        for name, (package, label, task, _) in ADDON_MODELS.items()
    ]
    return jsonify({"models": listed, "install": BOOST_INSTALL_COMMAND})


@bp.route("/column-types")
def column_types():
    """Type, distinct count and missing count of every uploaded column."""
    store = get_session_storage()
    df = store.get("data")
    if df is None:
        return jsonify({"error": "Upload a file first."}), HTTP_BAD_REQUEST
    cols = []
    n = len(df)
    kinds = columns_of_the_table(store)
    for i, c in enumerate(df.columns):
        s = df[c]
        # pandas counts True and False as numbers, and a model reads them as two categories.
        true_false = bool(pd.api.types.is_bool_dtype(s))
        numeric = bool(pd.api.types.is_numeric_dtype(s)) and not true_false
        distinct = int(s.nunique(dropna=True))
        cols.append(
            {
                "index": i,
                "name": str(c),
                "numeric": numeric,
                "true_false": true_false,
                "distinct": distinct,
                "skipped": kinds[i]["kind"] in SKIPPED_KINDS,
                "missing": int(s.isna().sum()),
                # A numeric column with few distinct values reads as a class label;
                # the page proposes classification for it and regression otherwise.
                "looks_categorical": (not numeric) or (distinct <= max(2, min(10, n // 20))),
            }
        )
    return jsonify({"rows": n, "columns": cols})


@functools.cache
def _built_params(name: str) -> dict:
    """get_params of the estimator the trainer builds from an empty form."""
    return built_estimator(name).get_params(deep=False)


def _display(param: str, value):
    """A JSON value for the Default column; the run seed is named, objects are written as repr."""
    if param == "random_state" and value == RUN_SEED:
        return "run seed"
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return repr(value)


@bp.route("/model-defaults/<name>")
def model_defaults(name: str):
    """Parameter names, kinds and the values a blank field leaves, for one model."""
    if name not in MODEL_REGISTRY or MODEL_REGISTRY[name][0] is None:
        return jsonify({"error": f"Unknown model {name!r}."}), HTTP_NOT_FOUND
    if name not in _SKLEARN_CLASS:
        return jsonify(
            {
                "name": name,
                "editable": False,
                "note": "This model's trainer uses its own parameter names. Its settings are edited on the full page.",
                "params": [],
            }
        )
    module, cls = _SKLEARN_CLASS[name]
    est_cls = getattr(__import__(module, fromlist=[cls]), cls)
    # The Default column shows the value a blank field leaves in place, which is the
    # value the trainer sets, not always scikit-learn's (see built_estimator).
    built = _built_params(name)
    params = []
    for p in inspect.signature(est_cls.__init__).parameters.values():
        if p.name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        library = None if p.default is inspect.Parameter.empty else p.default
        value = built.get(p.name, library)
        # The kind follows the value a blank field leaves; the input type must accept it.
        probe = value if value is not None else library
        kind = "text"
        if isinstance(probe, bool):
            kind = "bool"
        elif isinstance(probe, (int, np.integer)):
            kind = "int"
        elif isinstance(probe, (float, np.floating)):
            kind = "float"
        entry = {"name": p.name, "default": _display(p.name, value), "kind": kind}
        if name in NN_MODELS and p.name in _NN_PARAM_HELP:
            entry["help"] = _NN_PARAM_HELP[p.name]
        params.append(entry)
    return jsonify(
        {
            "name": name,
            "editable": True,
            "estimator": cls,
            # The package that defines the parameters, for the note above the fields.
            "library": ADDON_MODELS[name][1]
            if name in ADDON_MODELS
            else "DiGiTerra"
            if name in NN_MODELS
            else "scikit-learn",
            "params": params,
            # A sentence for the note above the fields, in place of the sentence of the library.
            "note": _TABICL_NOTE if name in TABICL_MODELS else None,
            # The Advanced-form path reads these names for the pass-through classifiers;
            # every model also takes them by scikit-learn name as estimatorParams.
            "passthrough": name in _PASSTHROUGH_CLASSIFIERS,
        }
    )

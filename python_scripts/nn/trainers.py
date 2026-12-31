"""Trainers and registry entries of the neural network models.

A trainer has the signature of the trainers in python_scripts/models and calls the
same regression or classification pipeline, so a network run has the data checks,
the split, the records and the baseline comparison of every other model.
"""

from __future__ import annotations

from python_scripts.nn import torch_installed
from python_scripts.nn.tabicl_models import WEIGHTS_FILES, tabicl_installed

# Registry name -> (task, class name, label in the model list).
NN_MODEL_INFO: dict[str, tuple[str, str, str]] = {
    "TorchMLP": ("regression", "TorchMLPRegressor", "Neural Network (PyTorch)"),
    "TorchResNet": ("regression", "TorchResNetRegressor", "Residual Network (PyTorch)"),
    "TorchMLP_classifier": ("classification", "TorchMLPClassifier", "Neural Network Classifier (PyTorch)"),
    "TorchResNet_classifier": ("classification", "TorchResNetClassifier", "Residual Network Classifier (PyTorch)"),
    "TabICL": ("regression", "PretrainedTabICLRegressor", "TabICL 2 (pretrained)"),
    "TabICL_classifier": ("classification", "PretrainedTabICLClassifier", "TabICL 2 Classifier (pretrained)"),
}
# The pretrained models. Their classes are in python_scripts.nn.tabicl_models, and the
# classes of the other names are in python_scripts.nn.estimators.
TABICL_MODELS: frozenset = frozenset({"TabICL", "TabICL_classifier"})


def estimator_module(name: str) -> str:
    """The module that defines the estimator class of a model name."""
    return "python_scripts.nn.tabicl_models" if name in TABICL_MODELS else "python_scripts.nn.estimators"


# Training rows below which a run of a network gets the small-table warning.
SMALL_TABLE_ROWS = 1000

# The grid of a hyperparameter search for a network: 12 combinations.
SEARCH_GRID = {"learning_rate": [0.0003, 0.001, 0.003], "dropout": [0.0, 0.2], "layer_width": [64, 256]}
# TabICL has one setting. A search compares three values of it.
TABICL_SEARCH_GRID = {"n_estimators": [4, 8, 16]}


def search_grid(name: str) -> dict:
    """The grid of a hyperparameter search for a model of this package."""
    grid = TABICL_SEARCH_GRID if name in TABICL_MODELS else SEARCH_GRID
    return {setting: list(values) for setting, values in grid.items()}


def _estimator(name: str, seed):
    import importlib

    return getattr(importlib.import_module(estimator_module(name)), NN_MODEL_INFO[name][1])(random_state=seed)


def _regression_trainer(name: str):
    def train(
        model_type,
        train_data,
        target_variables,
        use_stratified_split,
        X,
        y,
        stratifyColumn,
        units,
        X_scaler_type,
        y_scaler_type,
        seed,
        quantileBinDict,
        sigfig,
        useTransformer,
        categorical_cols,
        testSize,
        feature_selection_method="none",
        feature_selection_k=None,
        outlier_method="none",
        outlier_action="remove",
        hyperparameter_search="none",
        search_cv_folds=5,
        search_n_iter=50,
        progress_tracker=None,
        **kwargs,
    ):
        from python_scripts.preprocessing.run_regression_pipeline import run_regression

        return run_regression(
            _estimator(name, kwargs.get("random_state", seed)),
            name,
            train_data,
            target_variables,
            use_stratified_split,
            X,
            y,
            stratifyColumn,
            units,
            X_scaler_type,
            y_scaler_type,
            seed,
            sigfig,
            quantileBinDict,
            useTransformer,
            categorical_cols,
            testSize,
            feature_selection_method=feature_selection_method,
            feature_selection_k=feature_selection_k,
            outlier_method=outlier_method,
            outlier_action=outlier_action,
            hyperparameter_search=hyperparameter_search,
            search_cv_folds=search_cv_folds,
            search_n_iter=search_n_iter,
            progress_tracker=progress_tracker,
            modeling_mode=kwargs.get("modeling_mode", "simple"),
        )

    train.__name__ = f"train_{name.lower()}"
    return train


def _classification_trainer(name: str):
    def train(
        train_data,
        target_variables,
        use_stratified_split,
        X,
        y,
        stratifyColumn,
        units,
        X_scaler_type,
        seed,
        quantileBinDict,
        sigfig,
        useTransformer,
        categorical_cols,
        testSize,
        feature_selection_method="none",
        feature_selection_k=None,
        outlier_method="none",
        outlier_action="remove",
        hyperparameter_search="none",
        search_cv_folds=5,
        search_n_iter=50,
        **kwargs,
    ):
        from python_scripts.preprocessing.run_classification_pipeline import run_classification

        return run_classification(
            _estimator(name, kwargs.get("random_state", seed)),
            name,
            train_data,
            target_variables,
            use_stratified_split,
            X,
            y,
            stratifyColumn,
            units,
            X_scaler_type,
            seed,
            sigfig,
            quantileBinDict,
            useTransformer,
            categorical_cols,
            testSize,
            feature_selection_method=feature_selection_method,
            feature_selection_k=feature_selection_k,
            outlier_method=outlier_method,
            outlier_action=outlier_action,
            hyperparameter_search=hyperparameter_search,
            search_cv_folds=search_cv_folds,
            search_n_iter=search_n_iter,
            modeling_mode=kwargs.get("modeling_mode", "simple"),
            progress_tracker=kwargs.get("progress_tracker"),
        )

    train.__name__ = f"train_{name.lower()}"
    return train


def registry_entries() -> dict:
    """Entries for MODEL_REGISTRY: the networks when PyTorch is installed, and TabICL when tabicl is too."""
    if not torch_installed():
        return {}
    with_tabicl = tabicl_installed()
    out = {}
    for name, (task, _cls, _label) in NN_MODEL_INFO.items():
        if name in TABICL_MODELS and not with_tabicl:
            continue
        maker = _regression_trainer if task == "regression" else _classification_trainer
        out[name] = (maker(name), task)
    return out


def small_table_message(model_name: str, training_rows) -> str | None:
    """The warning for a network fitted to a small table, or None."""
    if model_name not in NN_MODEL_INFO or model_name in TABICL_MODELS:
        return None
    try:
        rows = int(training_rows)
    except (TypeError, ValueError):
        return None
    if rows >= SMALL_TABLE_ROWS:
        return None
    return (
        f"The network was fitted to {rows} training rows. On a table with fewer than {SMALL_TABLE_ROWS} rows, "
        "Random Forest and gradient boosting usually score as well as a network or better. "
        "Compare the test scores of this run with a run of one of those models."
    )


def tabicl_message(model_name: str, training_rows) -> str | None:
    """The note of a TabICL run: the model file contains the training rows. None for another model."""
    if model_name not in TABICL_MODELS:
        return None
    try:
        rows = int(training_rows)
    except (TypeError, ValueError):
        return None
    megabytes = round(WEIGHTS_FILES[NN_MODEL_INFO[model_name][0]][2] / 1e6)
    return (
        f"TabICL is a pretrained model, and DiGiTerra did not train its weights on this table. "
        f"A prediction reads the {rows} training rows, and the model file contains these rows. "
        f"A computer that opens the model file needs the TabICL weights file ({megabytes} MB)."
    )

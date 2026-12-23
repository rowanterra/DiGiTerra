"""Trainers and registry entries of the neural network models.

A trainer has the signature of the trainers in python_scripts/models and calls the
same regression or classification pipeline, so a network run has the data checks,
the split, the records and the baseline comparison of every other model.
"""

from __future__ import annotations

from python_scripts.nn import torch_installed

# Registry name -> (task, class name in python_scripts.nn.estimators, label in the model list).
NN_MODEL_INFO: dict[str, tuple[str, str, str]] = {
    "TorchMLP": ("regression", "TorchMLPRegressor", "Neural Network (PyTorch)"),
    "TorchResNet": ("regression", "TorchResNetRegressor", "Residual Network (PyTorch)"),
    "TorchMLP_classifier": ("classification", "TorchMLPClassifier", "Neural Network Classifier (PyTorch)"),
    "TorchResNet_classifier": ("classification", "TorchResNetClassifier", "Residual Network Classifier (PyTorch)"),
}

# Training rows below which a run of a network gets the small-table warning.
SMALL_TABLE_ROWS = 1000

# The grid of a hyperparameter search for a network: 12 combinations.
SEARCH_GRID = {"learning_rate": [0.0003, 0.001, 0.003], "dropout": [0.0, 0.2], "layer_width": [64, 256]}


def _estimator(name: str, seed):
    from python_scripts.nn import estimators

    return getattr(estimators, NN_MODEL_INFO[name][1])(random_state=seed)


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
    """Entries for MODEL_REGISTRY: every network when PyTorch is installed, none when it is not."""
    if not torch_installed():
        return {}
    out = {}
    for name, (task, _cls, _label) in NN_MODEL_INFO.items():
        maker = _regression_trainer if task == "regression" else _classification_trainer
        out[name] = (maker(name), task)
    return out


def small_table_message(model_name: str, training_rows) -> str | None:
    """The warning for a network fitted to a small table, or None."""
    if model_name not in NN_MODEL_INFO:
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

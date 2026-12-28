"""Trainer of the LightGBM regression model of the boosting add-on (requirements-boost.txt)."""

from python_scripts.models.addon_boosting import LightGBMRegressorModel
from python_scripts.preprocessing.run_regression_pipeline import run_regression


def train_lightgbm_regressor(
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
    # The Advanced form and the guided page send the settings under the parameter names
    # of the estimator, and python_scripts.estimator_params sets them before the fit.
    model = LightGBMRegressorModel(random_state=kwargs.get("random_state", seed))

    return run_regression(
        model,
        "LightGBM",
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
    )

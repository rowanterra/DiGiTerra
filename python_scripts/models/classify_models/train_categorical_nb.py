import logging

from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import CategoricalNB

from python_scripts.preprocessing.run_classification_pipeline import run_classification

logger = logging.getLogger(__name__)


def train_categorical_nb(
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
    # CategoricalNB reads each value as a whole-number category code of 0 or more. A scaled
    # column is in 0 to 1, so the codes are 0 and 1. The scaler limits new values to the
    # training range and the model counts two categories for each column. Without these two
    # settings a test or new row with a larger value raised IndexError (2026-12-22).
    effective_scaler = X_scaler_type
    min_categories = kwargs.get("min_categories", None)
    if X_scaler_type != "none":
        effective_scaler = "minmax_clip"
        min_categories = max(2, int(min_categories or 0))

    base = CategoricalNB(
        alpha=kwargs.get("alpha", 1.0),
        fit_prior=kwargs.get("fit_prior", True),
        class_prior=kwargs.get("class_prior", None),
        min_categories=min_categories,
        force_alpha=kwargs.get("force_alpha", True),
    )
    model = base if (target_variables is not None and len(target_variables) == 1) else MultiOutputClassifier(base)

    return run_classification(
        model,
        "CategoricalNB",
        train_data,
        target_variables,
        use_stratified_split,
        X,
        y,
        stratifyColumn,
        units,
        effective_scaler,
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

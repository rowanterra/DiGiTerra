import logging

from sklearn.multioutput import MultiOutputClassifier
from sklearn.naive_bayes import CategoricalNB

from python_scripts.estimator_params import capturing
from python_scripts.preprocessing.run_classification_pipeline import run_classification
from python_scripts.preprocessing.utilities import scaler_step_for_model

logger = logging.getLogger(__name__)


MOST_CATEGORY_CODES = 100_000


def no_scaling_message(detail: str) -> str:
    return (
        "Categorical Naive Bayes with scaling set to None reads each feature value as a category code, "
        f"a whole number of 0 or more. {detail} Select a scaler in Model Preprocessing, "
        "or select Gaussian Naive Bayes for measured values."
    )


def _categories_in(X) -> int:
    """The number of category codes that covers each numeric feature value of the file."""
    numbers = X.select_dtypes(include="number") if hasattr(X, "select_dtypes") else None
    if numbers is None or numbers.empty:
        return 2
    lowest, highest = numbers.min().min(), numbers.max().max()
    if lowest < 0:
        column = str(numbers.min().idxmin())
        raise ValueError(no_scaling_message(f"The column '{column}' has a value below 0."))
    if highest >= MOST_CATEGORY_CODES:
        column = str(numbers.max().idxmax())
        raise ValueError(
            no_scaling_message(
                f"The column '{column}' has the value {highest:g}, above the limit of {MOST_CATEGORY_CODES}."
            )
        )
    return max(2, int(highest) + 1)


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
    # The Advanced form sends its field as min_category_count, a name that the estimator does not
    # have, so the value is raised here to the codes of the file and not set after this step.
    min_categories = kwargs.get("min_categories", kwargs.get("min_category_count"))
    if X_scaler_type != "none":
        effective_scaler = scaler_step_for_model("CategoricalNB_classifier", X_scaler_type)
        min_categories = max(2, int(min_categories or 0))
    elif capturing():
        # The table of defaults builds the estimator on a frame of eight rows, with no file
        # of a run. The number of categories comes from the file, so the table shows the
        # value of the empty form, and the results page shows the value of the fitted model.
        pass
    else:
        # With no scaling the values are the category codes themselves. The model counts
        # the codes of the training rows, and a test row with a larger code raised
        # "index 1680 is out of bounds for axis 1 with size 1548" (wine.csv, 2026-12-23).
        # The number of categories is set from the largest code in the file, so each row
        # of the file has a place in the table of counts.
        # The largest code is read from the training and test rows together. The value sets
        # the size of the table and the smoothing term only. The counts and the class
        # frequencies come from the training rows.
        min_categories = max(int(min_categories or 0), _categories_in(X))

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

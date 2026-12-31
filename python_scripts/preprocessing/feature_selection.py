"""Feature selection utilities for DiGiTerra."""

from contextvars import ContextVar

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_classif, f_regression
from sklearn.preprocessing import StandardScaler

from core.jobs import job_n_jobs

# How the selection of a regression run with several targets reads them. The choice travels in a
# context variable, as the fill plan does, because the train_* wrappers pass a fixed argument list.
SELECTION_TARGETS = ("all", "first")
_SELECTION_TARGETS: ContextVar = ContextVar("digiterra_selection_targets", default="all")


def parse_selection_targets(value) -> str:
    """The choice of a request. An empty value is the default, all targets equally."""
    choice = str(value or "all").strip().lower()
    if choice not in SELECTION_TARGETS:
        raise ValueError("Targets for Feature Selection must be 'all' or 'first'.")
    return choice


def set_selection_targets(choice: str) -> None:
    """Make the choice active for this run. Each run sets it, so none keeps the choice of an earlier one."""
    _SELECTION_TARGETS.set(parse_selection_targets(choice))


def get_selection_targets() -> str:
    return _SELECTION_TARGETS.get()


def describe_selection_targets(choice: str, targets) -> str | None:
    """The choice in words, or None for one target, where the choices are the same."""
    names = [str(t) for t in targets]
    if len(names) < 2:
        return None
    return f"First target only ({names[0]})" if choice == "first" else "All targets equally"


def _mean_f_score(X, Y):
    """The strength of the linear relation of each feature with all targets, for SelectKBest.

    For one target the F value ranks the features by their squared correlation with it. With
    several targets the squared correlations are averaged, so each target counts equally, also
    a target that one feature follows almost exactly.
    """
    rows = len(X)
    f_values = np.column_stack([f_regression(X, y)[0] for y in np.asarray(Y, dtype=float).T])
    with np.errstate(invalid="ignore"):
        shares = np.where(np.isinf(f_values), 1.0, f_values / (f_values + rows - 2))
    return shares.mean(axis=1)


def _targets(y_train):
    """One target as it is, and several targets each scaled to a standard deviation of 1.

    The trees of RFE and SelectFromModel split on the summed error of the targets, so a
    target in large units would decide alone.
    """
    if getattr(y_train, "ndim", 1) == 1:
        return y_train
    values = np.asarray(y_train, dtype=float)
    if values.shape[1] == 1:
        return values.ravel()
    return StandardScaler().fit_transform(values)


def number_of_features(method: str, k: int | None) -> int | None:
    """The number that the results state. Select From Model keeps features by their importance and reads no number."""
    return None if method == "SelectFromModel" else k


def apply_feature_selection(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series | pd.DataFrame,
    method: str,
    k: int | None = None,
    problem_type: str = "regression",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, object | None]:
    """
    Apply feature selection to training and test data.

    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training target, or a table with one column for each target. With several
            targets, each one counts equally.
        method: Selection method ('SelectKBest', 'RFE', 'SelectFromModel', or 'none')
        k: Number of features to select (for SelectKBest and RFE)
        problem_type: 'regression', 'classification', or 'clustering'

    Returns:
        Tuple of (X_train_selected, X_test_selected, selector_object)
    """
    if method == "none" or method is None:
        return X_train, X_test, None

    selector = None
    y_train = _targets(y_train)
    several = getattr(y_train, "ndim", 1) == 2

    if method == "SelectKBest":
        if k is None or k <= 0:
            raise ValueError("SelectKBest requires k > 0")
        if k >= X_train.shape[1]:
            # Don't select if k >= number of features
            return X_train, X_test, None

        if several:
            score_func = _mean_f_score
        elif problem_type == "regression":
            score_func = f_regression
        elif problem_type == "classification":
            score_func = f_classif
        else:  # clustering
            # Use f_regression as default for clustering
            score_func = f_regression

        selector = SelectKBest(score_func=score_func, k=min(k, X_train.shape[1]))
        X_train_selected = pd.DataFrame(
            selector.fit_transform(X_train, y_train),
            index=X_train.index,
            columns=X_train.columns[selector.get_support()],
        )
        X_test_selected = pd.DataFrame(
            selector.transform(X_test), index=X_test.index, columns=X_train.columns[selector.get_support()]
        )

    elif method == "RFE":
        if k is None or k <= 0:
            raise ValueError("RFE requires k > 0")
        if k >= X_train.shape[1]:
            return X_train, X_test, None

        # Use a simple estimator for RFE
        if problem_type == "regression":
            estimator = RandomForestRegressor(n_estimators=50, random_state=seed, n_jobs=job_n_jobs())
        else:  # classification
            estimator = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=job_n_jobs())

        selector = RFE(estimator=estimator, n_features_to_select=min(k, X_train.shape[1]))
        X_train_selected = pd.DataFrame(
            selector.fit_transform(X_train, y_train),
            index=X_train.index,
            columns=X_train.columns[selector.get_support()],
        )
        X_test_selected = pd.DataFrame(
            selector.transform(X_test), index=X_test.index, columns=X_train.columns[selector.get_support()]
        )

    elif method == "SelectFromModel":
        # Use model-based selection
        if problem_type == "regression":
            estimator = RandomForestRegressor(n_estimators=50, random_state=seed, n_jobs=job_n_jobs())
        else:  # classification
            estimator = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=job_n_jobs())

        selector = SelectFromModel(estimator=estimator)
        X_train_selected = pd.DataFrame(
            selector.fit_transform(X_train, y_train),
            index=X_train.index,
            columns=X_train.columns[selector.get_support()],
        )
        X_test_selected = pd.DataFrame(
            selector.transform(X_test), index=X_test.index, columns=X_train.columns[selector.get_support()]
        )

    else:
        raise ValueError(f"Unknown feature selection method: {method}")

    return X_train_selected, X_test_selected, selector

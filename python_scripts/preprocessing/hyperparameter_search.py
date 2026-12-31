"""Hyperparameter search utilities for DiGiTerra."""

import logging
from contextvars import ContextVar

import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor

from core.jobs import job_n_jobs
from python_scripts.preprocessing.guardrails import SVM_SEARCH_ITERATIONS, SVM_WITHOUT_A_LIMIT
from python_scripts.preprocessing.search_workers import ScoreUnlessStopped
from python_scripts.preprocessing.splitting import get_split_plan

logger = logging.getLogger(__name__)


def get_param_grid(model_name: str, problem_type: str = "regression") -> dict[str, list]:
    """
    Get parameter grid for a given model.

    Args:
        model_name: Name of the model
        problem_type: 'regression', 'classification', or 'clustering'

    Returns:
        Dictionary of parameter grids
    """
    grids = {}

    from python_scripts.nn.trainers import NN_MODEL_INFO, search_grid

    if model_name in NN_MODEL_INFO:
        return search_grid(model_name)

    if problem_type == "regression":
        if model_name in ["Ridge", "ridge", "RidgeRegressor"]:
            grids = {"alpha": [0.1, 1.0, 10.0, 100.0], "solver": ["auto", "svd", "cholesky", "lsqr", "sparse_cg"]}
        elif model_name in ["Lasso", "lasso", "LassoRegressor"]:
            grids = {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0], "max_iter": [1000, 2000, 5000]}
        elif model_name in ["RF", "RandomForest", "random_forest", "RandomForestRegressor"]:
            grids = {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 5, 10, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            }
        elif model_name in ["ExtraTrees", "ExtraTreesRegressor"]:
            grids = {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 5, 10, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2", None],
            }
        elif model_name in ["MLP", "MLPRegressor"]:
            grids = {
                "hidden_layer_sizes": [(50,), (100,), (50, 50), (100, 50)],
                "alpha": [0.0001, 0.001, 0.01],
                "learning_rate": ["constant", "adaptive"],
            }
        elif model_name in ["gradient_boosting", "GradientBoosting", "GradientBoostingRegressor"]:
            grids = {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 0.2], "max_depth": [3, 5, 7]}
        elif model_name in ["SVM", "SVR", "SVRRegressor", "SVR"]:
            grids = {
                "C": [0.1, 1.0, 10.0, 100.0],
                "gamma": ["scale", "auto", 0.001, 0.01, 0.1],
                "kernel": ["rbf", "linear", "poly"],
            }
        elif model_name in ["Linear", "LinearRegression"]:
            grids = {"fit_intercept": [True, False], "positive": [True, False]}
        elif model_name in ["BayesianRidge", "BayesianRidgeRegressor"]:
            grids = {
                "alpha_1": [1e-6, 1e-5, 1e-4],
                "alpha_2": [1e-6, 1e-5, 1e-4],
                "lambda_1": [1e-6, 1e-5, 1e-4],
                "lambda_2": [1e-6, 1e-5, 1e-4],
            }
        elif model_name in ["ARDRegression", "ARD"]:
            grids = {
                "alpha_1": [1e-6, 1e-5, 1e-4],
                "alpha_2": [1e-6, 1e-5, 1e-4],
                "lambda_1": [1e-6, 1e-5, 1e-4],
                "lambda_2": [1e-6, 1e-5, 1e-4],
            }
        elif model_name in ["ElasticNet", "ElasticNetRegressor"]:
            grids = {
                "alpha": [0.001, 0.01, 0.1, 1.0, 10.0],
                "l1_ratio": [0.1, 0.5, 0.7, 0.9],
                "max_iter": [1000, 2000, 5000],
            }
        elif model_name in ["K-Nearest", "KNN", "KNeighborsRegressor"]:
            grids = {
                "n_neighbors": [3, 5, 7, 9, 11],
                "weights": ["uniform", "distance"],
                "p": [1, 2],  # Manhattan or Euclidean
            }
        elif model_name in ["Perceptron"]:
            # Note: Perceptron is actually a classifier, but if used for regression, use SGD-like params
            grids = {
                "penalty": ["l2", "l1", "elasticnet", None],
                "alpha": [0.0001, 0.001, 0.01],
                "max_iter": [1000, 2000, 5000],
            }
        elif model_name in ["LogisticRegression", "Logistic"]:
            grids = {
                "C": [0.1, 1.0, 10.0, 100.0],
                "penalty": ["l1", "l2", "elasticnet", None],
                "solver": ["lbfgs", "liblinear", "saga"],
                "max_iter": [100, 200, 500],
            }

    elif problem_type == "classification":
        if model_name in ["Logistic_classifier", "LogisticClassifier", "LogisticRegression"]:
            # Both solvers take both penalties. lbfgs does not take l1, and a randomized or
            # Bayesian search that drew only such pairs ended with an error.
            grids = {"C": [0.1, 1.0, 10.0, 100.0], "penalty": ["l1", "l2"], "solver": ["liblinear", "saga"]}
        elif model_name in ["RF_classifier", "RandomForest", "RandomForestClassifier"]:
            grids = {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 10, None], "min_samples_split": [2, 5, 10]}
        elif model_name in ["ExtraTrees_classifier", "ExtraTreesClassifier"]:
            grids = {
                "n_estimators": [50, 100, 200],
                "max_depth": [3, 5, 10, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", "log2", None],
            }
        elif model_name in ["SVC_classifier", "SVC", "SVCClassifier"]:
            grids = {"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", "auto", 0.001, 0.01], "kernel": ["rbf", "linear"]}
        elif model_name in ["MLP_classifier", "MLPClassifier"]:
            grids = {
                "hidden_layer_sizes": [(50,), (100,), (50, 50)],
                "alpha": [0.0001, 0.001, 0.01],
                "learning_rate": ["constant", "adaptive"],
            }
        elif model_name in ["GaussianNB_classifier", "GaussianNB"]:
            grids = {"var_smoothing": [1e-9, 1e-8, 1e-7, 1e-6]}
        elif model_name in ["Perceptron", "Perceptron_classifier"]:
            grids = {
                "penalty": ["l2", "l1", "elasticnet", None],
                "alpha": [0.0001, 0.001, 0.01],
                "eta0": [0.1, 1.0],
            }
        elif model_name in ["SGD_classifier", "SGDClassifier"]:
            grids = {
                "loss": ["hinge", "log_loss", "modified_huber", "squared_hinge"],
                "penalty": ["l2", "l1", "elasticnet"],
                "alpha": [0.0001, 0.001, 0.01],
                "learning_rate": ["constant", "optimal", "invscaling", "adaptive"],
            }

    # Models of the boosting add-on. Regression and classification take the same grid.
    if model_name == "LightGBM":
        grids = {
            "n_estimators": [100, 300],
            "learning_rate": [0.03, 0.1],
            "num_leaves": [7, 15, 31],
            "min_child_samples": [5, 20],
        }
    elif model_name == "CatBoost":
        grids = {"iterations": [300, 1000], "depth": [4, 6, 8], "learning_rate": [0.03, 0.1]}

    # Default grid if model not found - use safe defaults that work for most models
    if not grids:
        # Don't use 'alpha' as default for regression - it doesn't work for tree-based models
        # Use n_estimators for ensemble models, or C for linear models
        model_name_lower = model_name.lower() if model_name else ""
        if problem_type == "regression":
            # Try to infer from model name if possible - check for tree-based models first
            if any(keyword in model_name_lower for keyword in ["tree", "forest", "boosting", "extra", "random"]):
                grids = {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 10, None]}
            elif any(keyword in model_name_lower for keyword in ["svm", "svr", "svc"]):
                grids = {"C": [0.1, 1.0, 10.0, 100.0], "gamma": ["scale", "auto"]}
            elif any(keyword in model_name_lower for keyword in ["knn", "neighbor", "nearest"]):
                grids = {"n_neighbors": [3, 5, 7, 9, 11]}
            else:
                # Default for linear models
                grids = {"alpha": [0.1, 1.0, 10.0]}  # Safe for linear models
        else:
            # Classification defaults
            if any(keyword in model_name_lower for keyword in ["tree", "forest", "boosting", "extra", "random"]):
                grids = {"n_estimators": [50, 100, 200], "max_depth": [3, 5, 10, None]}
            else:
                grids = {"C": [0.1, 1.0, 10.0]}

    return grids


def settings_with_enough_rows(grid: dict, rows: int) -> dict:
    """The grid without a number of neighbors above the rows of the smallest training part of a fold.

    A model cannot find 11 neighbors among 10 rows, and the Bayesian search ended with an error
    at the first such setting. With no value that fits, the number of rows is the one value left.
    """
    out = {}
    for name, values in grid.items():
        if name.split("__")[-1] == "n_neighbors" and isinstance(values, (list, tuple)):
            values = [v for v in values if v <= rows] or [max(1, rows)]
        out[name] = values
    return out


def with_enough_rows_in_each_search(estimator, rows: int):
    """An estimator for cross-validation whose searches fit the rows of the smallest outer fold.

    rows: the row count of the smallest training part of the outer folds.
    """
    from sklearn.base import clone
    from sklearn.model_selection import TimeSeriesSplit

    out = clone(estimator)
    params = out.get_params(deep=True)
    for name, count in _searches_of(out):
        if isinstance(params[name], TimeSeriesSplit):
            smallest = rows - count * (rows // (count + 1))
        else:
            smallest = rows - -(-rows // count)
        limit_neighbors_of_search(out, name, smallest)
    return out


def check_rows_for_folds(cv, y) -> None:
    """Refuse a search whose folds cannot be made, with the number of folds that the table allows."""
    folds = cv.get_n_splits()
    most = len(y)
    if isinstance(cv, StratifiedKFold):
        labels = np.asarray(y).reshape(len(y), -1)[:, 0]
        most = int(np.unique(labels, return_counts=True)[1].max())
    if folds <= most:
        return
    rows = f"{most} training {'row' if most == 1 else 'rows'}"
    held = f"The largest class has {rows}." if isinstance(cv, StratifiedKFold) else f"The run has {rows}."
    advice = f"Choose at most {most} search folds, or run without a search." if most >= 2 else "Run without a search."
    raise ValueError(f"The hyperparameter search uses {folds} folds. {held} {advice}")


def limit_neighbors_of_search(estimator, cv_name: str, rows: int) -> None:
    """Apply settings_with_enough_rows to the search whose cv setting is cv_name."""
    params = estimator.get_params(deep=True)
    for grid_name in ("param_grid", "param_distributions", "search_spaces"):
        name = cv_name[: -len("cv")] + grid_name
        if isinstance(params.get(name), dict):
            estimator.set_params(**{name: settings_with_enough_rows(params[name], rows)})


# What the last search of the run left out, as a sentence for the page and the run record.
_LEFT_OUT: ContextVar = ContextVar("digiterra_search_left_out", default=None)


def set_search_left_out(sentence: str | None) -> None:
    _LEFT_OUT.set(sentence)


def search_left_out() -> str | None:
    """The sentence on the settings without a score, or None when every setting has one."""
    return _LEFT_OUT.get()


# The names of these models in the model registry.
SVM_MODELS = ("SVM", "NuSVR", "SVC_classifier", "NuSVC_classifier")


def _is_an_svm(model) -> bool:
    # An unfitted ensemble has no truth value, because its length is the number of its fitted trees.
    inner = getattr(model, "estimator", None)
    return type(model if inner is None else inner).__name__ in SVM_WITHOUT_A_LIMIT


def note_for_a_slow_search(model_name: str, x_scaler) -> str:
    """The sentence for the progress of a run whose searches are slow because the columns have no scaler."""
    if model_name not in SVM_MODELS or str(x_scaler or "none").lower() != "none":
        return ""
    return "Without a scaler, an SVM search can take very long. With the standard scaler it is much shorter."


def with_a_limit_for_a_search(model, param_grid: dict):
    """The model with an iteration limit for each fit of a search, when it is an SVM that has none.

    Without a scaler, a linear SVM on columns of very different size can go on for hours, and a search
    fits it many times. A fit that converges below the limit is the same with it and without it.
    """
    from sklearn.base import clone

    wrapped = isinstance(model, (MultiOutputRegressor, MultiOutputClassifier))
    name = "estimator__max_iter" if wrapped else "max_iter"
    if not _is_an_svm(model) or model.get_params()[name] != -1 or name in param_grid:
        return model
    return clone(model).set_params(**{name: SVM_SEARCH_ITERATIONS})


def apply_hyperparameter_search(
    model,
    X_train,
    y_train,
    search_type: str,
    param_grid: dict[str, list] | None = None,
    cv_folds: int = 5,
    n_iter: int = 50,
    scoring: str | None = None,
    problem_type: str = "regression",
    model_name: str | None = None,
    progress_tracker=None,
    seed: int = 42,
    x_scaler: str | None = None,
    y_scaler: str | None = None,
):
    """
    Apply hyperparameter search to a model.

    Args:
        model: Base model instance
        X_train: Training features
        y_train: Training target (can be array or Series)
        search_type: 'grid', 'randomized', or 'none'
        param_grid: Parameter grid (if None, will be generated)
        cv_folds: Number of CV folds
        n_iter: Number of iterations for randomized search
        scoring: Scoring metric (None for default)
        problem_type: 'regression', 'classification', or 'clustering'
        x_scaler: Kind of the scaler that the caller applied to X_train. Each fold fits
            a scaler of this kind on its own training rows (fold_scaling.py).
        y_scaler: The same for y_train. A log kind names the scaler after the logarithm.

    Returns:
        Fitted model (either GridSearchCV/RandomizedSearchCV wrapper or original model)
    """
    set_search_left_out(None)
    if search_type == "none" or search_type is None:
        return model

    # Convert y_train to array if needed
    if hasattr(y_train, "to_numpy"):
        # to_numpy, because .values of a text column of pandas 3 is not a NumPy array.
        y_train_array = y_train.to_numpy()
    else:
        y_train_array = y_train

    # Check if model is wrapped in MultiOutputRegressor/MultiOutputClassifier
    is_multioutput = isinstance(model, (MultiOutputRegressor, MultiOutputClassifier))
    inner_model_name = None
    if is_multioutput:
        # Get the inner estimator class name
        inner_estimator = model.estimator
        inner_model_name = inner_estimator.__class__.__name__

    if param_grid is None:
        # Use provided model_name or infer from model class
        if model_name is None:
            if is_multioutput:
                model_name = inner_model_name
            else:
                model_name = model.__class__.__name__
        param_grid = get_param_grid(model_name, problem_type)
        if problem_type == "classification" and "liblinear" in param_grid.get("solver", []):
            # liblinear fits two classes only. With more classes each of its settings failed,
            # and the Bayesian search ended with an error.
            targets = np.asarray(y_train_array)
            targets = targets.reshape(len(targets), -1)
            if any(len(np.unique(targets[:, i])) > 2 for i in range(targets.shape[1])):
                param_grid["solver"] = [s for s in param_grid["solver"] if s != "liblinear"]

    # If model is wrapped in MultiOutputRegressor/MultiOutputClassifier,
    # prefix all parameter names with 'estimator__' (unless already prefixed)
    if is_multioutput and param_grid:
        # Check if parameters are already prefixed
        needs_prefix = not any(k.startswith("estimator__") for k in param_grid.keys())
        if needs_prefix:
            param_grid = {f"estimator__{k}": v for k, v in param_grid.items()}

    # The fallback grids are guesses by name (C for an unlisted classifier), so a
    # parameter the estimator does not take is dropped here rather than failing
    # the whole search inside joblib.
    if param_grid:
        valid = set(model.get_params().keys())
        dropped = [k for k in param_grid if k not in valid]
        if dropped:
            logger.warning(
                "Dropped search parameter(s) %s: not accepted by %s.",
                ", ".join(dropped),
                inner_model_name if is_multioutput else model.__class__.__name__,
            )
            param_grid = {k: v for k, v in param_grid.items() if k in valid}

    if not param_grid:
        # No grid available, return original model
        final_model_name = (
            model_name if model_name else (inner_model_name if is_multioutput else model.__class__.__name__)
        )
        logger.warning(f"No parameter grid available for {final_model_name}. Skipping hyperparameter search.")
        model.fit(X_train, y_train_array)
        return model

    model = with_a_limit_for_a_search(model, param_grid)

    # Set default scoring
    if scoring is None:
        if problem_type == "regression":
            scoring = "neg_mean_squared_error"
        elif problem_type == "classification":
            scoring = "accuracy"
        else:
            scoring = "neg_mean_squared_error"

    # An integer cv builds unshuffled folds, so a file sorted by target gives folds
    # whose target distributions barely overlap. Build the splitter explicitly.
    if problem_type == "classification":
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    else:
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    # A grouped run tunes on grouped folds, so the rows of one group are not on both
    # sides of a fold. The labels come from the split, one per training row.
    fit_groups = None
    random_cv = cv
    plan = get_split_plan()
    if plan is not None and plan.method == "group" and plan.train_groups is not None:
        labels = np.asarray(plan.train_groups)
        n_groups = len(np.unique(labels))
        if len(labels) == len(y_train_array) and n_groups >= 2:
            cv = GroupKFold(n_splits=min(cv_folds, n_groups), shuffle=True, random_state=seed)
            fit_groups = labels
            search_note = " The hyperparameter search used grouped folds on the same column."
        else:
            search_note = (
                " The hyperparameter search used random folds, because the training rows changed after the split."
            )
            logger.warning(
                "Grouped folds not used in the search: %d labels for %d rows.", len(labels), len(y_train_array)
            )
        if search_note not in plan.note:
            plan.note += search_note
    elif plan is not None and plan.method == "time":
        # The training rows arrive in time order (split_indices), and row removal keeps
        # the order. Each fold trains on earlier rows and scores later rows. The same
        # splitter serves a clone inside cross-validation, whose rows are also in time order.
        from sklearn.model_selection import TimeSeriesSplit

        cv = TimeSeriesSplit(n_splits=cv_folds)
        random_cv = cv
        search_note = " The hyperparameter search used time-ordered folds on the same column."
        if search_note not in plan.note:
            plan.note += search_note

    check_rows_for_folds(cv, y_train_array)
    rows_of_folds = [len(train) for train, _ in cv.split(X_train, y_train_array, fit_groups)]
    param_grid = settings_with_enough_rows(param_grid, min(rows_of_folds))

    # The Bayesian search places each setting on an axis, and a value with several
    # numbers, such as the hidden layer sizes (50, 50), has no place on an axis. The
    # search stopped with "Not all points are within the bounds of the space". Such a
    # space is searched at random with the same number of candidates.
    if search_type == "bayesian" and any(
        isinstance(value, (tuple, list)) for values in param_grid.values() for value in values
    ):
        search_type = "randomized"
        bayes_note = (
            " The Bayesian search does not take a setting with several numbers, such as the hidden layer "
            "sizes. A randomized search was used instead."
        )
        logger.warning(bayes_note.strip())
        if plan is not None and bayes_note not in plan.note:
            plan.note += bayes_note

    # Each fold fits the scalers of the run on its own training rows. Without a scaler the
    # search is the one of scikit-learn.
    from python_scripts.preprocessing.fold_scaling import (
        FoldScaledGridSearchCV,
        FoldScaledRandomizedSearchCV,
        ScaledInFold,
        fold_scalers,
    )

    scalers = fold_scalers(x_scaler, y_scaler)
    candidate, grid_search, randomized_search = model, GridSearchCV, RandomizedSearchCV
    if scalers != (None, None):
        candidate = ScaledInFold(model, *scalers)
        grid_search, randomized_search = FoldScaledGridSearchCV, FoldScaledRandomizedSearchCV

    if job_n_jobs() == 1:
        scoring = ScoreUnlessStopped(scoring)

    if search_type == "grid":
        search_model = grid_search(candidate, param_grid, cv=cv, scoring=scoring, n_jobs=job_n_jobs(), verbose=1)
    elif search_type == "randomized":
        search_model = randomized_search(
            candidate,
            param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=job_n_jobs(),
            verbose=1,
            random_state=seed,
        )
    elif search_type == "bayesian":
        # Bayesian optimization requires scikit-optimize
        try:
            if scalers == (None, None):
                from skopt import BayesSearchCV as bayes_search
            else:
                from python_scripts.preprocessing.fold_scaling import FoldScaledBayesSearchCV as bayes_search

            search_model = bayes_search(
                candidate,
                param_grid,
                n_iter=n_iter,
                cv=cv,
                scoring=scoring,
                n_jobs=job_n_jobs(),
                verbose=1,
                random_state=seed,
            )
        except ImportError:
            logger.warning("scikit-optimize not installed. Falling back to randomized search.")
            search_model = randomized_search(
                candidate,
                param_grid,
                n_iter=n_iter,
                cv=cv,
                scoring=scoring,
                n_jobs=job_n_jobs(),
                verbose=1,
                random_state=seed,
            )
    else:
        raise ValueError(f"Unknown search type: {search_type}")

    total_combinations = len(param_grid)
    if search_type == "grid":
        # Calculate total combinations
        from itertools import product

        param_values = [v if isinstance(v, list) else [v] for v in param_grid.values()]
        total_combinations = len(list(product(*param_values)))

    logger.info(f"Starting {search_type} hyperparameter search with {total_combinations} parameter combinations...")

    # Update progress during hyperparameter search
    search_complete = None
    if progress_tracker:
        import threading
        import time

        start_time = time.time()
        search_complete = threading.Event()  # Event to signal when search is done
        progress_tracker.update_stage(
            "hyperparameter_search",
            "running",
            5,
            f"Starting {search_type} search ({total_combinations} combinations, {cv_folds} CV folds)...",
        )

        # Use a thread to periodically update progress based on elapsed time
        # This is an approximation since sklearn doesn't provide callbacks
        def update_progress_estimate():
            while not search_complete.is_set():
                elapsed = time.time() - start_time
                # Estimate: assume each combination takes roughly the same time
                # This is a rough approximation
                if total_combinations > 0:
                    # Estimate 10% overhead, then distribute progress
                    estimated_total_time = total_combinations * cv_folds * 0.5  # Rough estimate: 0.5s per CV fold
                    if estimated_total_time > 0:
                        progress = min(90, 5 + (elapsed / estimated_total_time) * 85)
                        progress_tracker.update_stage(
                            "hyperparameter_search",
                            "running",
                            progress,
                            f"Searching... ({int(elapsed)}s elapsed, ~{total_combinations} combinations)",
                        )
                # wait with a timeout so the cancel event is checked periodically
                search_complete.wait(timeout=2)  # Check every 2 seconds

        progress_thread = threading.Thread(target=update_progress_estimate, daemon=True)
        progress_thread.start()

    # The progress thread must stop whether the search finishes or raises;
    # otherwise it keeps writing "Searching..." after the run has failed.
    try:
        if fit_groups is not None:
            search_model.fit(X_train, y_train_array, groups=fit_groups)
        else:
            search_model.fit(X_train, y_train_array)
    finally:
        if search_complete:
            search_complete.set()

    if fit_groups is not None:
        # Cross-validation fits a clone of this search on each outer fold, and a clone
        # has no group labels for the rows of that fold. cross_validate_groups gives
        # each clone grouped folds of its own.
        search_model.cv = random_cv

    finalizing = "Finalizing best parameters..."
    scores = np.asarray(search_model.cv_results_.get("mean_test_score", []), dtype=float)
    without_score = int(np.isnan(scores).sum())
    if without_score:
        # scikit-learn leaves a candidate with a failed fit without a score and ranks it last.
        left_out = (
            f"The hyperparameter search left out {without_score} of {len(scores)} settings, because a fit failed."
        )
        set_search_left_out(left_out)
        finalizing = f"{left_out} {finalizing}"
        logger.warning("Hyperparameter search: %d of %d candidates have no score.", without_score, len(scores))
    if progress_tracker:
        progress_tracker.update_stage("hyperparameter_search", "running", 95, finalizing)

    logger.info(f"Best parameters found: {search_model.best_params_}")
    logger.info(f"Best score: {search_model.best_score_}")
    return search_model


def _estimate_param_combinations(model_name: str, n_iter: int, search_type: str) -> int:
    """Estimate number of parameter combinations for progress tracking."""
    if search_type == "grid":
        # This is a rough estimate - actual count depends on param_grid
        return 50  # Default estimate
    elif search_type in ["randomized", "bayesian"]:
        return n_iter
    return 50


def fit_with_plan_folds(model, X_train, y_train, seed=None, cv_folds: int = 5):
    """Fit a model. An estimator with built-in cross-validation gets the folds of the split plan.

    LassoCV, RidgeCV, ElasticNetCV, LarsCV and LassoLarsCV choose their penalty on
    folds of their own. With a grouped or time-ordered run and no cv setting from the
    request, the folds here are grouped or time-ordered, so the choice of the penalty
    follows the same boundaries as the holdout. The cv setting is put back after the
    fit, because cross-validation fits a clone of the model on rows with other positions.
    """
    plan = get_split_plan()
    builtin = "cv" in getattr(model, "get_params", dict)() and not hasattr(model, "best_estimator_")
    if not builtin or model.cv is not None or plan is None or plan.is_random():
        return model.fit(X_train, y_train)
    n = len(y_train)
    folds, note = None, ""
    if plan.method == "group" and plan.train_groups is not None:
        labels = np.asarray(plan.train_groups)
        n_groups = len(np.unique(labels))
        if len(labels) == n and n_groups >= 2:
            splitter = GroupKFold(n_splits=min(cv_folds, n_groups), shuffle=True, random_state=seed)
            folds = list(splitter.split(np.zeros(n), groups=labels))
            note = " The built-in penalty search of the model used grouped folds on the same column."
    elif plan.method == "time":
        from sklearn.model_selection import TimeSeriesSplit

        if n > cv_folds:
            folds = list(TimeSeriesSplit(n_splits=cv_folds).split(np.zeros(n)))
            note = " The built-in penalty search of the model used time-ordered folds on the same column."
    if folds is None:
        return model.fit(X_train, y_train)
    model.cv = folds
    try:
        model.fit(X_train, y_train)
    finally:
        model.cv = None
    if note not in plan.note:
        plan.note += note
    return model


def _searches_of(estimator) -> list[tuple[str, int]]:
    """(name of the cv setting, fold count) of each part of an estimator that chooses settings on folds.

    A part is a hyperparameter search, or a model such as LassoCV that chooses its penalty and
    has no cv setting from the request. A model inside a search is left out, because the search
    fits it on rows with other positions.
    """
    params = estimator.get_params(deep=True)
    searches, builtin = [], []
    for name, value in params.items():
        if name != "cv" and not name.endswith("__cv"):
            continue
        owner = params[name[: -len("__cv")]] if name != "cv" else estimator
        if hasattr(owner, "refit") and hasattr(owner, "estimator"):
            searches.append((name, getattr(value, "n_splits", None) or 5))
        elif value is None:
            builtin.append((name, 5))
    inside = tuple(name[: -len("cv")] for name, _ in searches)
    return searches + [(name, count) for name, count in builtin if not name.startswith(inside or ("\0",))]


def with_time_ordered_penalty_search(estimator, smallest_fold: int):
    """A clone whose built-in penalty search uses time-ordered folds, for rows that are in time order.

    smallest_fold: the row count of the smallest training part. With too few rows for the
    folds the estimator keeps the folds of scikit-learn, as in fit_with_plan_folds.
    """
    from sklearn.base import clone
    from sklearn.model_selection import TimeSeriesSplit

    out = clone(estimator)
    params = out.get_params(deep=True)
    for name, count in _searches_of(out):
        if params[name] is None and smallest_fold > count:
            out.set_params(**{name: TimeSeriesSplit(n_splits=count)})
    return out


def chooses_settings_on_folds(estimator) -> bool:
    """True for an estimator that contains a hyperparameter search or a built-in penalty search."""
    return bool(_searches_of(estimator))


def cross_validate_groups(estimator, X, y, groups, folds, scoring, seed=None, **options) -> dict:
    """scikit-learn's cross_validate on given folds, with the groups kept whole in the inner search too.

    A search inside a fold has no group labels of its own, so its folds had rows of one group
    on both sides. Here each outer fold is scored on its own, and the search in it gets folds
    made from the labels of the training rows of that outer fold.
    """
    from sklearn.base import clone
    from sklearn.model_selection import cross_validate

    labels = np.asarray(groups)
    parts = []
    for train, test in folds:
        fold_estimator = clone(estimator)
        fold_labels = labels[train]
        n_groups = len(np.unique(fold_labels))
        for name, count in _searches_of(fold_estimator) if n_groups >= 2 else []:
            splitter = GroupKFold(n_splits=min(count, n_groups), shuffle=True, random_state=seed)
            inner = list(splitter.split(np.zeros(len(train)), groups=fold_labels))
            fold_estimator.set_params(**{name: inner})
            limit_neighbors_of_search(fold_estimator, name, min(len(part) for part, _ in inner))
        parts.append(cross_validate(fold_estimator, X, y, scoring=scoring, cv=[(train, test)], **options))
    return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

"""Model training orchestration for DiGiTerra.

Extracted from app.py so route logic stays thin. get_storage is injected
to avoid circular imports (app.py passes _get_session_storage).
"""

import contextlib
import copy
import logging
import random
import time

import numpy as np
import pandas as pd

from core import constants as _constants
from core.constants import MAX_CV_FOLDS, MAX_SEARCH_CV_FOLDS, MAX_SEARCH_ITERATIONS, MAX_TEST_SIZE, MIN_TEST_SIZE
from core.json_text import readable
from core.state import MemoryBudgetExceeded, admit_model, discard_model
from core.table_change import column_of, refusal_of_columns
from python_scripts import config as _config
from python_scripts.estimator_params import form_estimator_params, reset_estimator_params, set_estimator_params
from python_scripts.helpers import (
    fit_xlsx_column_widths,
    preprocess_data,
    run_cross_validation,
    score_names,
    unpack_classification_result,
    write_to_excelClassifier,
    write_to_excelCluster,
    write_to_excelRegression,
)
from python_scripts.model_registry import CLUSTER_MODELS, MODEL_REGISTRY, check_target_count, get_model_kwargs
from python_scripts.models.addon_boosting import set_stop_check
from python_scripts.nn.trainers import small_table_message, tabicl_message
from python_scripts.plotting.graphics_pdf import begin_run_pdf, end_run_pdf
from python_scripts.plotting.plot_style import begin_graphics_of_run, graphic, graphics_not_drawn
from python_scripts.preprocessing import search_workers
from python_scripts.preprocessing.applicability import get_applicability, set_applicability
from python_scripts.preprocessing.detection_limits import describe as describe_detection_limits
from python_scripts.preprocessing.feature_selection import set_selection_targets
from python_scripts.preprocessing.few_rows import note_training_rows, with_training_rows
from python_scripts.preprocessing.guardrails import (
    Finding,
    class_not_in_test_set_finding,
    dated_rows_finding,
    log_back_transform_finding,
    near_perfect_finding,
    no_coefficients_finding,
    not_converged_finding,
    overfit_finding,
    repeated_samples_finding,
    rows_removed_severity,
    run_guardrails,
    small_test_set_finding,
)
from python_scripts.preprocessing.holdout_rows import (
    TEST_ROWS_FILE,
    add_sheets,
    get_holdout_rows,
    holdout_sheets,
    score_range_text,
    set_holdout_rows,
    summarize_holdout,
    table_file_rows,
    write_holdout_file,
)
from python_scripts.preprocessing.hyperparameter_search import (
    note_for_a_slow_search,
    search_left_out,
    set_search_left_out,
)
from python_scripts.preprocessing.join_tables import describe_joins
from python_scripts.preprocessing.learning_curve import (
    CURVE_FILE,
    curve_sheet,
    curve_text,
    learning_curve_values,
    plot_curve,
)
from python_scripts.preprocessing.learning_curve import wanted as curve_wanted
from python_scripts.preprocessing.past_values import STORE_KEY as PAST_VALUES_KEY
from python_scripts.preprocessing.past_values import describe as describe_past_values
from python_scripts.preprocessing.past_values import forecast_distance, reset_last_value, set_last_value
from python_scripts.preprocessing.progress_tracker import STOPPED_MESSAGE, RunCancelled, get_tracker, set_result
from python_scripts.preprocessing.read_as_number import recorded_units
from python_scripts.preprocessing.repairs import split_without_strata, start_repairs
from python_scripts.preprocessing.split_fill import FillPlan, reset_fill_plan, set_fill_plan
from python_scripts.preprocessing.splitting import SplitPlan, reset_split_plan, set_split_plan
from python_scripts.preprocessing.target_transform import (
    check_positive_target,
    limited_count,
    parse_target_transform,
    reset_limited_count,
    target_scaler_kind,
)
from python_scripts.preprocessing.uncertainty import (
    get_conformal,
    get_conformal_shortfall,
    min_validation_rows,
    set_conformal,
)
from python_scripts.preprocessing.utilities import scaler_for_model, scaler_step_for_model
from python_scripts.reporting.bundle import build_manifest, data_record, serialized_size, write_run_record
from python_scripts.reporting.run_history import (
    HISTORY_FILE,
    HISTORY_KEY,
    add_entry,
    build_entry,
    model_label,
    next_number,
    page_entries,
    random_split_text,
    write_history_file,
)
from python_scripts.reporting.workbook_style import table_facts

DEFAULT_CV_FOLDS = 5


def _spread(values) -> float | None:
    """The standard deviation of the scores of the targets. None for one target, or when a score has no limit."""
    scores = np.asarray(values, dtype=float)
    if len(scores) < 2 or not np.isfinite(scores).all():
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        spread = float(np.std(scores))
    return spread if np.isfinite(spread) else None


def _columns_of_the_rows(data: dict, columns) -> list[str]:
    """The columns that split the rows, stratify them or group their scores.

    A name that the table does not have is left out here, and the step that uses the column refuses it.
    """
    asked = [data.get("scoreByColumn")]
    if str(data.get("splitMethod") or "random").strip().lower() != "random":
        asked.append(data.get("splitColumn"))
    if data.get("stratifyBool"):
        value = data.get("stratifyColumn")
        asked.extend(value if isinstance(value, (list, tuple)) else [value])
    names = []
    for value in asked:
        if value not in ("", None):
            with contextlib.suppress(ValueError):
                names.append(column_of("Column", value, columns))
    return names


def _log_finding(finding: Finding) -> None:
    level = logging.INFO if finding.severity == "note" else logging.WARNING
    logger.log(level, "data check %s (%s): %s", finding.code, finding.severity, finding.message)


def _log_without_raising(level: int, message: str, exc_info: bool = False) -> None:
    """Write a log line. A handler that cannot write the line does not stop the caller."""
    try:
        logger.log(level, message, exc_info=exc_info)
    except Exception:  # noqa: BLE001 - the run reports its result with or without the log line
        try:
            logger.log(level, message.encode("ascii", "backslashreplace").decode("ascii"))
        except Exception:  # noqa: BLE001
            pass


DEFAULT_SEARCH_ITERATIONS = 50
# The number that the empty field Number of Features (K) shows.
DEFAULT_SELECTED_FEATURES = 10
MAX_SELECTED_FEATURES = 1_000_000
RANDOM_SEED_MAX = 1000


# The names of these fields on the page, for the messages.
FIELD_LABELS = {
    "sigfig": "Decimal places",
    "seedValue": "The seed",
    "testSize": "Test Size",
    "crossValidationFolds": "Number of Folds",
    "searchCVFolds": "CV Folds for Search",
    "searchNIter": "Number of Iterations",
}


def _int_in_range(raw_value, name: str, minimum: int, maximum: int, default: int) -> int:
    """Parse a request integer and reject one outside [minimum, maximum]."""
    name = FIELD_LABELS.get(name, name)
    if raw_value in (None, ""):
        return default
    try:
        value = int(raw_value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number between {minimum} and {maximum}.") from None
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


REQUIRED_TRAINING_FIELDS = [
    "indicators",
    "predictors",
    "hyperparameters",
    "models",
    "nonreq",
    "scaler",
    "units",
    "sigfig",
    "seedValue",
    "testSize",
    "stratifyBool",
    "dropMissing",
    "imputeStrategy",
    "dropZero",
    "quantileBinDict",
    "useTransformer",
    "transformerCols",
]


def _truthy(value) -> bool:
    return str(value if value is not None else "").strip().lower() in ("1", "true", "yes", "on")


def _cluster_score(value, digits: int) -> str:
    """A cluster score as the page shows it. One cluster, or one row in each cluster, has no score."""
    if value is None or not np.isfinite(value):
        return "not defined (one cluster, or one row in each cluster)"
    return f"{round(float(value), digits):.{digits}f}"


def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def validate_training_request(data: dict) -> None:
    """Check the cheap request fields. Raises ValueError with a message for the client.

    The route calls this before it creates a thread, so a request with an
    out-of-range value costs nothing but the parse.
    """
    missing = [f for f in REQUIRED_TRAINING_FIELDS if f not in data]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")
    parse_target_transform(data.get("targetTransform"))
    if _truthy(data.get("allowUnsafe")):
        if not _constants.ALLOW_UNSAFE_OVERRIDE:
            raise ValueError("The data-check override is not available on this deployment.")
        reason = str(data.get("allowUnsafeReason") or "").strip()
        if len(reason) < _constants.MIN_OVERRIDE_REASON_CHARS:
            raise ValueError(
                "Reason for Overriding must state why the run goes on past the data warning, in at least "
                f"{_constants.MIN_OVERRIDE_REASON_CHARS} characters."
            )
    model_name = data.get("models")
    compare = str(data.get("modelingMode", "simple")) == "automl" and _blank(model_name)
    if _blank(model_name) and not compare:
        raise ValueError("No model selected. Choose a model from the list before running.")
    if compare:
        if str(data.get("taskType", "")) not in ("Numeric", "Classifier"):
            raise ValueError("Choose a model, or a regression or classification task for AutoML to compare candidates.")
        return
    if model_name == "TerraFORMER" or model_name not in MODEL_REGISTRY or MODEL_REGISTRY[model_name][0] is None:
        raise ValueError(f"Invalid or unsupported model: {model_name!r}.")
    _float_in_range(data.get("testSize", "0.20"), "testSize", MIN_TEST_SIZE, MAX_TEST_SIZE, 0.2)
    parse_seed(data.get("seedValue"))
    cv_type = data.get("crossValidationType", "None")
    if cv_type not in CROSS_VALIDATION_TYPES:
        allowed = ", ".join(sorted(t for t in CROSS_VALIDATION_TYPES if t))
        raise ValueError(f"crossValidationType {cv_type!r} is not one DiGiTerra offers. Use one of: {allowed}.")
    # Folds matter only when cross-validation runs; a cleared field with it off
    # must not block the run (browser review of 2026-09-24).
    if cv_type not in ("None", "", None):
        _int_in_range(
            data.get("crossValidationFolds", DEFAULT_CV_FOLDS),
            "crossValidationFolds",
            2,
            MAX_CV_FOLDS,
            DEFAULT_CV_FOLDS,
        )
    _int_in_range(data.get("searchCVFolds", 5), "searchCVFolds", 2, MAX_SEARCH_CV_FOLDS, 5)
    _int_in_range(
        data.get("searchNIter", DEFAULT_SEARCH_ITERATIONS),
        "searchNIter",
        1,
        MAX_SEARCH_ITERATIONS,
        DEFAULT_SEARCH_ITERATIONS,
    )


# The values the classic and guided pages send. A blank is what the classic page
# sends when the Advanced list was left unset, and it means no cross-validation.
CROSS_VALIDATION_TYPES = frozenset(
    {
        "None",
        "",
        None,
        "KFold",
        "StratifiedKFold",
        "RepeatedKFold",
        "RepeatedStratifiedKFold",
        "ShuffleSplit",
        "StratifiedShuffleSplit",
    }
)
MAX_SEED = 2**32 - 1


def parse_seed(raw_value) -> int | None:
    """Return the seed as an int, or None for a blank. Raises ValueError for anything else.

    scikit-learn accepts 0 to 2**32 - 1 as a random_state, so the same range is
    checked here, where the message can name the field.
    """
    if raw_value in (None, ""):
        return None
    message = f"{FIELD_LABELS['seedValue']} must be a whole number from 0 to {MAX_SEED}."
    if isinstance(raw_value, bool):
        raise ValueError(message)
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not value.is_integer() or not 0 <= value <= MAX_SEED:
        raise ValueError(message)
    return int(value)


def _float_in_range(raw_value, name: str, minimum: float, maximum: float, default: float) -> float:
    """Parse a request number and reject one outside [minimum, maximum]."""
    name = FIELD_LABELS.get(name, name)
    if raw_value in (None, ""):
        return default
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number between {minimum:.2f} and {maximum:.2f}.") from None
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum:.2f} and {maximum:.2f}.")
    return value


logger = logging.getLogger(__name__)


def _safe_select_columns(df, column_names_or_indices):
    """Safely select columns from a dataframe, handling duplicate column names.

    If column_names_or_indices contains duplicate names and the dataframe has
    duplicate columns, selects by position using the original indices.

    Args:
        df: DataFrame to select from
        column_names_or_indices: List of column names or indices

    Returns:
        DataFrame with selected columns
    """
    # Check if we have duplicate column names in the selection
    if isinstance(column_names_or_indices, list) and len(column_names_or_indices) != len(set(column_names_or_indices)):
        # Has duplicates in selection - need to use position-based selection
        # Convert names to indices
        indices = []
        for name in column_names_or_indices:
            # Find all positions where this name appears
            matches = [i for i, col in enumerate(df.columns) if col == name]
            if matches:
                indices.append(matches[0])  # Take first occurrence
            else:
                raise ValueError(f"Column '{name}' not found in dataframe")
        return df.iloc[:, indices]
    else:
        # No duplicates or single column - use normal selection
        try:
            return df[column_names_or_indices]
        except KeyError as e:
            # If selection fails due to duplicates, try position-based
            if "not unique" in str(e).lower():
                # Convert to indices and use iloc
                indices = [
                    df.columns.get_loc(name) if isinstance(name, str) else name for name in column_names_or_indices
                ]
                # Handle duplicate names by taking first occurrence
                seen = {}
                unique_indices = []
                for _i, name in enumerate(column_names_or_indices):
                    if name not in seen:
                        seen[name] = True
                        if isinstance(name, str):
                            # Get first occurrence of this column name
                            pos = df.columns.tolist().index(name)
                            unique_indices.append(pos)
                        else:
                            unique_indices.append(name)
                return df.iloc[:, unique_indices]
            raise


def _json_safe_params(obj):
    """Recursively sanitize params from model.get_params() for JSON.
    An estimator becomes the name of its class, such as SVR, and an array becomes its shape.
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        # RANSAC and OPTICS have an infinite setting. JSON has no such number, so the text is "inf".
        return readable(float(obj))
    if isinstance(obj, int):
        return obj
    if isinstance(obj, dict):
        return {k: _json_safe_params(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe_params(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return f"array with the shape {obj.shape}"
    return obj.__name__ if isinstance(obj, type) else type(obj).__name__


def _params_of_all(params: dict | None) -> list[str]:
    """Names of the parameters where 1.0 means all features or all rows.

    JavaScript writes 1.0 as 1, which scikit-learn reads as one feature or one row, so
    the page needs the names to show 1.0.
    """
    return [
        name
        for name, value in (params or {}).items()
        if name.rsplit("__", 1)[-1] in ("max_features", "max_samples") and isinstance(value, float) and value == 1.0
    ]


# A modeling column with a value in at most this share of the rows is named when no rows are left.
MOSTLY_BLANK_SHARE = 0.1


def _strata_note(column: str | None) -> Finding | None:
    """The data check of a run whose split could not keep the mix of the stratify column."""
    if column is None:
        return None
    return Finding(
        code="split_without_strata",
        severity="warn",
        message=(
            f"The split did not keep the mix of the column `{column}`. Every group needs at least two rows, the "
            "training set and the test set each need at least as many rows as there are groups, and no value may lie "
            "outside the groups. The rows were split without the column."
        ),
        columns=[column],
    )


def _no_rows_message(rows_before: int, blank_columns: dict, targets: list, filename: str) -> str:
    """Why the cleaning left no rows. blank_columns maps a mostly blank column to its count of filled rows."""
    if rows_before == 0:
        return "The file has no data rows. Upload a file that contains data."
    if not blank_columns:
        return (
            f"No rows are left for the model, because each of the {rows_before:,} rows has a blank or a removed value "
            "in a modeling column. The settings on Model Preprocessing remove such a row. "
            "Select a fill for missing values, or leave out the columns with the most blanks, then train again."
        )
    parts = []
    for name, filled in list(blank_columns.items())[:5]:
        where = "no value in any row" if not filled else f"a value in {filled:,} of {rows_before:,} rows"
        parts.append(f"The column '{name[:60]}' has {where}.")
    message = "No rows are left for the model. " + " ".join(parts)
    if any(c in targets for c in blank_columns):
        message += " A target needs a value in each row that the model uses. Select a target that has values."
    else:
        message += " Leave such a column out of the features, or select a fill for missing values, then train again."
    if filename.lower().endswith((".xlsx", ".xlsm")):
        message += (
            " A formula cell with no saved result reads as a blank. If the column has formulas, "
            "open the workbook in a spreadsheet program, save it, and upload it again."
        )
    return message


class StagedStore:
    """What a run writes, kept apart from the session until the run commits.

    A read falls through to the session. A write stays here, so a run that fails or
    that the user stops leaves the session's earlier model and its settings as they
    were. commit() copies the writes into the session in one step.
    """

    _MISSING = object()

    def __init__(self, base):
        self._base = base
        self._staged = {}

    def __contains__(self, key):
        return key in self._staged or key in self._base

    def __getitem__(self, key):
        if key in self._staged:
            return self._staged[key]
        return self._base[key]

    def get(self, key, default=None):
        if key in self._staged:
            return self._staged[key]
        return self._base.get(key, default)

    def __setitem__(self, key, value):
        self._staged[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self._staged[key] = default
        return self[key]

    def keys(self):
        return list(dict.fromkeys([*self._base.keys(), *self._staged.keys()]))

    def __iter__(self):
        return iter(self.keys())

    def items(self):
        return [(key, self[key]) for key in self.keys()]

    def commit(self):
        for key, value in self._staged.items():
            self._base[key] = value
        self._staged = {}
        return self._base


def run_model_training(session_id: str, data: dict, storage_session_id: str, get_storage):
    """Run model training (session storage is obtained via get_storage(storage_session_id)).
    See app.py _run_model_training for full doc.
    """
    tracker = get_tracker(session_id)
    tracker.start()
    # A LightGBM or CatBoost fit runs in a worker process, which Stop ends.
    set_stop_check(lambda: tracker.cancelled)
    search_workers.run_starts(session_id, lambda: tracker.cancelled)
    session_store = get_storage(storage_session_id)
    store = StagedStore(session_store)

    try:
        # The plots and files of the run go into a staging folder until the run commits.
        _config.begin_output_staging()
        # A file of the earlier run that is open in another program ends the run here,
        # before the fit, with a message that names the file.
        _config.refuse_held_outputs()
        set_holdout_rows(None)
        set_search_left_out(None)
        # Input validation
        missing_fields = [field for field in REQUIRED_TRAINING_FIELDS if field not in data]
        if missing_fields:
            raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")

        if "data" not in store:
            raise ValueError("No data uploaded. Please upload a file first.")

        # A column that is named twice counts once.
        for field in ("indicators", "predictors", "transformerCols"):
            if isinstance(data[field], list):
                data = {**data, field: list(dict.fromkeys(data[field]))}

        # getting all the parameters from the front end
        selected_indicators = data["indicators"]
        selected_predictors = data["predictors"]
        hyperparameters = data["hyperparameters"]
        modelName = data["models"]
        modeling_mode_early = str(data.get("modelingMode", "simple"))
        # AutoML with no model named compares a candidate set by cross-validation
        # and trains the one that scores best; the comparison is drawn and recorded.
        compare_models = modeling_mode_early == "automl" and _blank(modelName)
        if _blank(modelName) and not compare_models:
            raise ValueError("No model selected. Choose a model from the dropdown before running.")
        if compare_models:
            # The page sends the task with a blank model; the placeholder names the
            # registry entry whose task is compared, and the winner replaces it.
            task_type = str(data.get("taskType", ""))
            if task_type == "Cluster":
                raise ValueError(
                    "Choose a clustering model. Candidate models are compared for regression and classification only."
                )
            modelName = "RF" if task_type == "Numeric" else "RF_classifier"
        nonreq = data["nonreq"]
        raw_params = data.get("estimatorParams") or {}
        if not isinstance(raw_params, dict):
            raise ValueError("estimatorParams must be an object of parameter names and values.")
        # A copy, so the request recorded in the manifest stays as the page sent it.
        estimator_params = dict(raw_params)
        scaler = data["scaler"]
        requested_scaler = scaler
        units = data["units"]
        # A cleared field arrives as "", null or 0 depending on the form; 0 decimal
        # places is a choice only when typed, so the blank forms fall to the default.
        sigfig = _int_in_range(data["sigfig"], "sigfig", 0, 15, 3)
        # Seed 0 is a seed. Only a blank or null means "draw one" (review of 2026-09-24).
        seed = parse_seed(data["seedValue"])
        testSize = _float_in_range(data.get("testSize", "0.20"), "testSize", MIN_TEST_SIZE, MAX_TEST_SIZE, 0.2)
        stratifyBool = data["stratifyBool"]
        drop_missing = data["dropMissing"]
        impute_strategy = data["imputeStrategy"]
        drop_zero = data["dropZero"]
        zero_handle = data.get("zeroHandle")
        if zero_handle is None:
            # Backward compatibility: older clients only sent dropZero + implicit row-drop behavior
            zero_handle = "drop" if drop_zero != "none" else "none"
        elif isinstance(zero_handle, str) and zero_handle in {"0", "0.01"}:
            zero_handle = float(zero_handle)
        if drop_zero == "none":
            zero_handle = "none"
        quantileBinDict = data["quantileBinDict"]
        useTransformer = data["useTransformer"]
        transformerCols = data["transformerCols"]
        cross_validation_type = data.get("crossValidationType", "None")
        if cross_validation_type in ("", None):
            cross_validation_type = "None"
        cross_validation_folds = _int_in_range(
            data.get("crossValidationFolds", DEFAULT_CV_FOLDS) if cross_validation_type != "None" else None,
            "crossValidationFolds",
            2,
            MAX_CV_FOLDS,
            DEFAULT_CV_FOLDS,
        )

        # Advanced features parameters
        hyperparameter_search = data.get("hyperparameterSearch", "none")
        search_cv_folds = _int_in_range(data.get("searchCVFolds", 5), "searchCVFolds", 2, MAX_SEARCH_CV_FOLDS, 5)
        search_n_iter = _int_in_range(
            data.get("searchNIter", DEFAULT_SEARCH_ITERATIONS),
            "searchNIter",
            1,
            MAX_SEARCH_ITERATIONS,
            DEFAULT_SEARCH_ITERATIONS,
        )
        feature_selection_method = data.get("featureSelectionMethod", "none")
        feature_selection_k = None
        if feature_selection_method != "none":
            feature_selection_k = _int_in_range(
                data.get("featureSelectionK"),
                "Number of Features (K)",
                1,
                MAX_SELECTED_FEATURES,
                DEFAULT_SELECTED_FEATURES,
            )
        # Set for each run. The pipeline reads the choice for a regression run with several targets.
        set_selection_targets(data.get("featureSelectionTargets"))
        outlier_method = data.get("outlierMethod", "none")
        outlier_action = data.get("outlierAction", "remove")
        modeling_mode = data.get("modelingMode", "simple")  # 'simple', 'advanced', or 'automl'

        # Normalize cross_validation_type for comparison (handle both 'None' and 'none')
        cv_type_normalized = str(cross_validation_type).strip() if cross_validation_type else "None"
        cv_enabled = cv_type_normalized.lower() not in ["none", ""]

        # Stratified folds keep the mix of the classes. A numeric target has no classes, so the
        # run uses plain K-Fold, and the records state the type that was used.
        stratified_type = None
        if (
            cv_enabled
            and "Stratified" in cv_type_normalized
            and (MODEL_REGISTRY.get(modelName) or (None, None))[1] == "regression"
        ):
            stratified_type = cv_type_normalized
            cross_validation_type = "KFold"
            data = {**data, "crossValidationType": "KFold"}

        # Clustering has no target, so the stages that score against one cannot run.
        # Outlier handling works on X alone and is passed through.
        is_cluster_run = modelName in CLUSTER_MODELS
        skipped_options = []
        if is_cluster_run:
            not_applicable = [
                ("feature_selection", "feature_selection_method", feature_selection_method != "none"),
                ("hyperparameter_search", "hyperparameter_search", hyperparameter_search != "none"),
                ("cross_validation", "cross_validation", cv_enabled),
            ]
            for _stage, option, requested in not_applicable:
                if requested:
                    skipped_options.append({"option": option, "reason": "Not applicable to clustering"})
                    logger.info(
                        "%s requested for cluster model %s; skipped (no target to score against).", option, modelName
                    )
            feature_selection_method = "none"
            feature_selection_k = None
            hyperparameter_search = "none"
            cv_enabled = False

        # Set up progress tracking based on selected features
        tracker.set_stage_enabled("outlier_handling", outlier_method != "none")
        tracker.set_stage_enabled("feature_selection", feature_selection_method != "none")
        tracker.set_stage_enabled("hyperparameter_search", hyperparameter_search != "none")
        tracker.set_stage_enabled("cross_validation", cv_enabled)
        if is_cluster_run:
            for stage in ("feature_selection", "hyperparameter_search", "cross_validation"):
                tracker.update_stage(stage, "skipped", 100, "Not applicable to clustering")

        # Advanced features are now implemented - log when used
        if hyperparameter_search != "none":
            logger.info(f"Using hyperparameter search ({hyperparameter_search}) with {search_cv_folds} CV folds.")
            tracker.update_stage(
                "hyperparameter_search",
                "pending",
                0,
                f"Will search {search_n_iter} iterations with {search_cv_folds} CV folds",
            )
        if feature_selection_method != "none":
            logger.info(f"Using feature selection ({feature_selection_method}) with k={feature_selection_k}.")
            tracker.update_stage(
                "feature_selection",
                "pending",
                0,
                f"Selecting features using {feature_selection_method}",
            )
        if outlier_method != "none":
            logger.info(f"Using outlier handling ({outlier_method}) with action: {outlier_action}.")
            tracker.update_stage(
                "outlier_handling", "pending", 0, f"Detecting outliers using {outlier_method} ({outlier_action})"
            )
        if cv_enabled:
            logger.info(f"Using cross-validation ({cross_validation_type}) with {cross_validation_folds} folds.")
            tracker.update_stage(
                "cross_validation",
                "pending",
                0,
                f"Will run {cross_validation_type} with {cross_validation_folds} folds",
            )

        # Data preprocessing
        tracker.update_stage("data_preprocessing", "running", 10, "Loading data...")
        df = store["data"]
        trained_on = copy.deepcopy(data_record(store))
        # A session saved by an earlier version can have a table with repeated row labels.
        # The split selects rows by label, so the labels have to differ.
        if not df.index.is_unique:
            df = df.reset_index(drop=True)
        if store.get("detection_limits_pending") and (store.get("detection_limits") or {}).get("rule") is None:
            raise ValueError(
                "The file has values below a detection limit, and no rule is selected for them. "
                "Select the rule on Model Preprocessing, then train again."
            )

        # Select columns by position to avoid issues with duplicate column names
        # Convert indices to list if single value, ensure they're integers
        if isinstance(selected_predictors, (int, np.integer)):
            selected_predictors = [selected_predictors]
        if isinstance(selected_indicators, (int, np.integer)):
            selected_indicators = [selected_indicators]

        try:
            # Use take() to select by position, then convert to list to avoid duplicate name issues
            predictor_names = df.columns.take(selected_predictors).tolist()
            indicator_names = df.columns.take(selected_indicators).tolist()
        except (KeyError, IndexError):
            # Fallback to direct indexing if take() fails
            try:
                predictor_names = df.columns[selected_predictors].tolist()
                indicator_names = df.columns[selected_indicators].tolist()
            except Exception as e2:
                raise ValueError(
                    f"Column selection failed: {e2}. Duplicate column names in the CSV are the usual cause."
                ) from e2

        # Past-value columns that this run uses as features. The prediction file gets the
        # same columns from its own earlier rows.
        past_summary = store.get(PAST_VALUES_KEY) or None
        past_features = [c for c in indicator_names if past_summary and c in past_summary.get("new_columns", [])]
        past_config = None
        if past_features:
            past_config = {
                "spec": dict(past_summary["spec"]),
                "new_columns": list(past_summary["new_columns"]),
                "last_value_columns": dict(past_summary.get("last_value_columns") or {}),
                "horizon_text": past_summary.get("horizon_text"),
                "features": [str(c) for c in past_features],
            }

        # Numbers such as -999 that stand for a missing value. They stay numbers unless the
        # person selected blanks, and the run then warns that it read them as measurements.
        from python_scripts.preprocessing.missing_codes import (
            blank_number_codes,
            describe_number_codes,
            number_codes,
            numbers_read_as_text,
            text_in_first_row,
        )

        codes_found = number_codes(df, [*indicator_names, *predictor_names])
        code_columns = {}
        number_codes_note = None
        codes_reading = str(data.get("numberCodes") or "number").strip().lower()
        if codes_reading not in ("number", "blank"):
            raise ValueError("Codes for missing values must be Read as numbers or Read as blanks.")
        if codes_reading == "blank":
            # A code counts as an empty cell in every column where an empty cell has an effect on the run:
            # the columns that split, stratify or group the rows, the columns that past values are made from,
            # and all columns when a blank in any of them leaves out the row (2026-12-29).
            past_sources = []
            if past_config:
                spec = past_config["spec"]
                past_sources = [*(spec.get("columns") or []), spec.get("time_column"), spec.get("site_column")]
            model_columns = [*indicator_names, *predictor_names, *past_sources]
            read_here = [*model_columns, *_columns_of_the_rows(data, df.columns)]
            codes_found = number_codes(df, None if str(drop_missing) == "all" else read_here)
            in_past_values = {name: info for name, info in codes_found.items() if name in {*map(str, model_columns)}}
            if past_config and in_past_values:
                raise ValueError(
                    f"{describe_number_codes(in_past_values)} The past-value columns are made from these numbers, and "
                    "DiGiTerra cannot read them as blanks in this run. Replace them with blanks in the file, "
                    "then upload the file again."
                )
        if codes_found and codes_reading == "blank":
            code_columns = {name: info["codes"] for name, info in codes_found.items()}
            df, _cells = blank_number_codes(df, code_columns)
            number_codes_note = f"{describe_number_codes(codes_found)} The run read these cells as blanks."

        # Persist inference settings so /predict can apply the same preprocessing choices.
        store["inference_config"] = {
            "past_values": past_config,
            "indicator_names": list(indicator_names),
            "predictor_names": list(predictor_names),
            "drop_missing": drop_missing,
            "impute_strategy": impute_strategy,
            "drop_zero": drop_zero,
            "zero_handle": zero_handle,
            "useTransformer": useTransformer,
            # The detection-limit rule of the training file. Inference and
            # scripts/score_bundle.py apply the rule to the feature columns of new rows.
            "detection_limit_rule": (store.get("detection_limits") or {}).get("rule"),
            # The numbers that the run read as blanks, for each column. A new file gets the same reading.
            # A column that only splits or groups the rows of the training file has no effect on a prediction.
            "number_codes": {
                name: codes
                for name, codes in code_columns.items()
                if str(drop_missing) == "all" or name in {*map(str, indicator_names), *map(str, predictor_names)}
            },
            # Text columns that a person set to the type Number, with the unit that was dropped.
            "read_as_number": recorded_units(store),
            # The Inference page states the interval width in the units of the run.
            "units": str(units or ""),
        }

        tracker.update_stage("data_preprocessing", "running", 30, "Preparing features and targets...")

        transformer_names = []
        categories_left_out = []
        if useTransformer == "Yes":
            if isinstance(transformerCols, (int, np.integer)):
                transformerCols = [transformerCols]
            if refusal := refusal_of_columns("transformerCols", transformerCols, len(df.columns)):
                raise ValueError(refusal)
            try:
                transformer_names = df.columns.take(transformerCols).tolist()
            except (KeyError, IndexError):
                transformer_names = df.columns[transformerCols].tolist()
            # The features are the columns that a person selected. A category column outside them
            # stays out of the model. Before 2026-12-28 it was read with no note.
            categories_left_out = [str(c) for c in transformer_names if c not in indicator_names]
            transformer_names = [c for c in transformer_names if c in indicator_names]
            if categories_left_out:
                kept = [i for i in transformerCols if df.columns[i] in indicator_names]
                useTransformer = "Yes" if kept else "No"
                data = {**data, "useTransformer": useTransformer, "transformerCols": kept}
                store["inference_config"]["useTransformer"] = useTransformer

        stratifyColumn = ""
        stratify_name = ""
        if stratifyBool:
            if "stratifyColumn" not in data:
                raise ValueError(
                    "A stratified split needs the column to stratify by. Select it on Model Preprocessing."
                )
            stratifyColumn = data["stratifyColumn"]
            if refusal := refusal_of_columns("stratifyColumn", stratifyColumn, len(df.columns)):
                raise ValueError(refusal)
            try:
                if isinstance(stratifyColumn, (int, np.integer)):
                    stratify_name = df.columns.take([stratifyColumn]).tolist()[0]
                else:
                    stratify_name = df.columns[stratifyColumn]
                    if isinstance(stratify_name, pd.Index):
                        stratify_name = stratify_name.tolist()[0] if len(stratify_name) > 0 else stratify_name
            except (KeyError, IndexError):
                stratify_name = df.columns[stratifyColumn]
                if isinstance(stratify_name, pd.Index):
                    stratify_name = stratify_name.tolist()[0] if len(stratify_name) > 0 else stratify_name
            # Only forbid stratify-by-target for regression/classification (not clustering; clustering has no supervised
            # target)
            cluster_models = {
                "kmeans",
                "gmm",
                "agglo",
                "dbscan",
                "birch",
                "spectral",
                "affinity_propagation",
                "bisecting_kmeans",
                "hdbscan",
                "meanshift",
                "minibatch_kmeans",
                "optics",
            }
            # Classification stratifies on the class labels, which is what
            # train_test_split's own stratify argument takes, so naming the target
            # there is correct. The guard is for regression, where the target is cut
            # into bins and those bins would carry it into the split.
            #
            # The task comes from the registry entry for the chosen model. The page's
            # /process payload carries no outputType, so reading that key made this
            # exemption fire in a test that passed one and never in the application.
            registry_entry = MODEL_REGISTRY.get(modelName)
            is_classification = bool(registry_entry) and registry_entry[1] == "classification"
            if (
                modelName not in cluster_models
                and not is_classification
                and stratify_name
                and predictor_names
                and stratify_name in predictor_names
            ):
                raise ValueError(
                    "Do not stratify by your target column. That would leak target information into the train/test "
                    "split. Choose a different column to stratify by."
                )

        # Train/test split method. A time-ordered or grouped holdout keeps rows that
        # share a period or a site out of both halves; the pipeline reads the plan.
        split_method = str(data.get("splitMethod") or "random").strip().lower()
        split_column_raw = data.get("splitColumn", "")
        split_column = None
        if split_method != "random":
            if split_column_raw in ("", None):
                kind, column = (
                    ("time-ordered", "date column") if split_method == "time" else ("grouped", "group column")
                )
                raise ValueError(
                    f"The {kind} holdout needs a column. Enter the letter of the {column} in Split Column."
                )
            split_column = column_of("Split Column", split_column_raw, df.columns)
        split_plan = SplitPlan(method=split_method, column=split_column)
        if str(split_column) in code_columns:
            split_plan.blank_note = describe_number_codes({str(split_column): codes_found[str(split_column)]})
        if split_method == "time" and split_column is not None:
            # Read from every row of the table. The rows of the run can lack the cell that settles the order.
            from python_scripts.preprocessing.past_values import date_order

            split_plan.date_note, split_plan.date_order = date_order(df[split_column].dropna(), str(split_column))
        if past_config and split_method == "time" and split_column == past_config["spec"].get("time_column"):
            ahead, one_step, ahead_text = forecast_distance(past_config, past_features)
            # Also with one step ahead: a training row of another site can have the time of the first test row.
            if ahead >= 1:
                split_plan.gap = (ahead - 0.5) * one_step
                split_plan.gap_text = ahead_text

        # The column whose values get their own test scores. The column changes no
        # other part of the run.
        score_by_raw = data.get("scoreByColumn", "")
        score_by_column = None
        if score_by_raw not in ("", None):
            score_by_column = column_of("Scores by Group", score_by_raw, df.columns)

        # A learning curve is drawn when the request asks for one. The curve changes no other part of the run.
        draw_learning_curve = curve_wanted(data.get("learningCurve", False))
        # The learning curve follows the graphics in the same stage and fits the model many times.
        if draw_learning_curve and not is_cluster_run:
            tracker.graphics_end = 60.0

        if seed is not None:  # if user gives seed add to storage
            store["seed"] = seed
        else:  # no seed given
            # if 'seed' not in memStorage.keys(): #if seed not already saved then add random seed
            seed = random.randint(0, RANDOM_SEED_MAX)
            store["seed"] = seed
            # else:
            # if given seed then given no seed, want new random

        tracker.update_stage("data_preprocessing", "running", 50, "Cleaning and preprocessing data...")
        ## Preprocessing
        impute_fills = {}
        # Mean and median fills are recorded in fill_plan and fitted by the pipeline on
        # its training split, so test rows never inform a training value. Constant fills
        # and row drops still happen here.
        fill_plan = FillPlan()
        # Zeros in a target column that the zero setting will replace with another value.
        # The count is taken before the replacement, for a warning and for the log check.
        target_zeros_replaced = 0
        # The numbers of a class column and of a column that the run encodes are names, so the
        # zero setting leaves these columns alone. A prediction reads the encoded ones from the record.
        registry_task = (MODEL_REGISTRY.get(modelName) or (None, None))[1]
        class_columns = list(predictor_names) if registry_task == "classification" else []
        class_columns += transformer_names
        store["inference_config"]["encoded_columns"] = [str(c) for c in transformer_names]
        _zero_setting = str(zero_handle).strip().lower()
        if drop_zero in ("target", "indicatorAndTarget", "all") and _zero_setting not in (
            "none",
            "drop",
            "",
            "0",
            "0.0",
        ):
            for _name in predictor_names:
                if _name in df.select_dtypes(include=[np.number]).columns and _name not in class_columns:
                    target_zeros_replaced += int((df[_name] == 0).sum())
        # A row with a blank past value has no earlier reading. The row is removed before
        # the cleaning settings, so no fill replaces the reading of a missing time.
        past_rows_removed = 0
        if past_features:
            has_history = df[past_features].notna().all(axis=1)
            past_rows_removed = int((~has_history).sum())
            if past_rows_removed == len(df):
                raise ValueError(
                    "No row is left to train on because no row has a value in every past-value column. "
                    "Use fewer steps back or shorter means, or check the time column and the site column."
                )
            df = df.loc[has_history]
        rows_before_cleaning = int(len(df))
        blank_columns = {
            str(c): int(df[c].notna().sum())
            for c in [*indicator_names, *predictor_names]
            if c in df.columns and rows_before_cleaning and df[c].notna().mean() <= MOSTLY_BLANK_SHARE
        }
        # A row of units under the header can leave the run here, for example because its target is
        # blank, but its cells made the columns text.
        text_of_the_file = numbers_read_as_text(
            df, [*indicator_names, *(predictor_names if registry_task == "regression" else [])]
        )
        class_counts = (
            {c: df[c].value_counts() for c in predictor_names if c in df.columns}
            if registry_task == "classification"
            else {}
        )
        first_row = text_in_first_row(df[list(dict.fromkeys([*indicator_names, *predictor_names]))])
        df = preprocess_data(
            df=df,
            target_cols=predictor_names,
            indicator_cols=indicator_names,
            drop_missing=drop_missing,
            impute_strategy=impute_strategy,
            drop_zero=drop_zero,
            zero_handle=zero_handle,
            fill_values_out=impute_fills,
            fill_plan_out=fill_plan,
            class_cols=class_columns,
        )
        rows_after_cleaning = int(len(df))
        class_losses = {}
        for name, counts in class_counts.items():
            left = df[name].value_counts()
            class_losses.update({(name, c): 1 - int(left.get(c, 0)) / int(k) for c, k in counts.items()})
        if len(df) == 0:
            raise ValueError(
                _no_rows_message(
                    rows_before_cleaning,
                    blank_columns,
                    [str(c) for c in predictor_names],
                    str(trained_on.get("filename") or ""),
                )
            )
        note_training_rows(None)
        fill_plan_token = set_fill_plan(fill_plan)
        split_plan_token = set_split_plan(split_plan)
        # The newest past value of the target, for the score of repeating the last value.
        last_value_token = None
        if past_config and len(predictor_names) == 1:
            last_column = past_config["last_value_columns"].get(str(predictor_names[0]))
            if last_column and last_column in df.columns:
                last_value_token = set_last_value(pd.to_numeric(df[last_column], errors="coerce"))
        reset_limited_count()
        interval_shortfall = None
        run_repairs = start_repairs()
        store["impute_fill_values"] = impute_fills
        store["zero_fill_values"] = {}
        tracker.update_stage("data_preprocessing", "completed", 100, "Data preprocessing complete")

        # Update model training stage to indicate we're starting
        tracker.update_stage("model_training", "running", 0, f"Initializing {modelName} model training...")
        quantileBin_results = ""

        # Registry-based dispatch
        if modelName == "TerraFORMER" or modelName not in MODEL_REGISTRY or MODEL_REGISTRY[modelName][0] is None:
            raise ValueError(
                f"DiGiTerra cannot train the model {modelName!r}. "
                "The name is reserved or it is not in the registry. "
                "Select a model from the list, then train again."
            )
        else:
            train_fn, problem_type = MODEL_REGISTRY[modelName]
            check_target_count(problem_type, modelName, len(predictor_names))
            target_transform = parse_target_transform(data.get("targetTransform"))
            # Data checks run on the cleaned frame with the columns the model will see.
            # A blocking finding stops the run unless the request set allowUnsafe.
            guardrail_report = run_guardrails(
                df,
                indicator_names,
                predictor_names,
                problem_type,
                test_size=testSize,
                cv_folds=cross_validation_folds if cv_enabled else None,
                target_transform=target_transform,
                text_of_the_file=text_of_the_file,
                first_row=first_row,
            )
            if codes_found and not code_columns:
                guardrail_report.add(
                    "number_codes_read_as_numbers",
                    "warn",
                    f"{describe_number_codes(codes_found)} The run read these cells as measurements. "
                    "If they stand for missing values, select Read as blanks on Model Preprocessing, then train again.",
                    list(codes_found),
                )
            if problem_type != "cluster":
                dated = dated_rows_finding(df, indicator_names, split_plan.method) if not past_config else None
                if dated is not None:
                    guardrail_report.findings.append(dated)
                repeats = repeated_samples_finding(df, list(predictor_names), split_plan.method)
                if repeats is not None:
                    guardrail_report.findings.append(repeats)
            for finding in guardrail_report.findings:
                _log_finding(finding)
            allow_unsafe = _truthy(data.get("allowUnsafe"))
            override_reason = str(data.get("allowUnsafeReason") or "").strip()
            if allow_unsafe and not _constants.ALLOW_UNSAFE_OVERRIDE:
                raise ValueError("The data-check override is not available on this deployment.")
            if allow_unsafe and len(override_reason) < _constants.MIN_OVERRIDE_REASON_CHARS:
                raise ValueError("Reason for Overriding must state why the run goes on past the data warning.")
            if guardrail_report.blocking and not allow_unsafe:
                raise ValueError(guardrail_report.block_message())
            X_data = _safe_select_columns(df, indicator_names)
            y_data = _safe_select_columns(df, predictor_names)
            # The log transform applies to a regression target. Other tasks ignore the field.
            if problem_type != "regression":
                target_transform = "none"
            if target_transform == "log":
                if target_zeros_replaced:
                    raise ValueError(
                        f"The target column has {target_zeros_replaced} values of 0, and the zero setting replaces "
                        "them with another value. A log transform of a replaced value is not a measurement. "
                        "Remove the rows with a target of 0, or set Target Transform to None, then train again."
                    )
                check_positive_target(y_data, list(y_data.columns))
            scaler = scaler_for_model(modelName, scaler)
            y_scaler_kind = target_scaler_kind(scaler, target_transform)

            stratified_by = stratify_name if stratifyBool else None

            def _about_file():
                """The facts on the first sheet of a workbook of this run."""
                return table_facts(trained_on, model_label(modelName))

            def _setting_rows():
                """Rows for the Preprocessing sheet of the workbook: settings its writers do not receive."""
                rows = []
                join_note = describe_joins((trained_on or {}).get("joins"))
                if join_note:
                    rows.append(("Joined files", join_note))
                if problem_type == "regression":
                    rows.append(("Target transform", "Log (base 10)" if target_transform == "log" else "None"))
                if problem_type != "cluster":
                    rows.append(
                        (
                            "Train/test split",
                            split_plan.note or random_split_text(stratified_by),
                        )
                    )
                try:
                    cv_ran = bool(cv_file)
                except NameError:
                    cv_ran = False
                if cv_ran:
                    rows.append(
                        (
                            "Cross-validation rows",
                            "Every row of the file, the test rows included. The cross-validation scores are a "
                            "second estimate on the whole file and are not independent of the test scores.",
                        )
                    )
                limits_note = describe_detection_limits(store.get("detection_limits"))
                if limits_note:
                    rows.append(("Values below a detection limit", limits_note))
                if number_codes_note:
                    rows.append(("Codes for missing values", number_codes_note))
                if past_config:
                    rows.append(("Past values", describe_past_values(past_summary)))
                return rows

            base = dict(
                target_variables=predictor_names,
                train_data=df,
                use_stratified_split=stratifyBool,
                X=X_data,
                y=y_data,
                stratifyColumn=stratify_name,
                units=units,
                X_scaler_type=scaler,
                seed=seed,
                quantileBinDict=quantileBinDict,
                sigfig=sigfig,
                useTransformer=useTransformer,
                categorical_cols=transformer_names,
                testSize=testSize,
                feature_selection_method=feature_selection_method,
                feature_selection_k=feature_selection_k,
                outlier_method=outlier_method,
                outlier_action=outlier_action,
                hyperparameter_search=hyperparameter_search,
                search_cv_folds=search_cv_folds,
                search_n_iter=search_n_iter,
                progress_tracker=tracker,
                modeling_mode=modeling_mode,
            )
            if problem_type == "regression":
                base["y_scaler_type"] = y_scaler_kind
            begin_graphics_of_run()
            begin_run_pdf(
                model=model_label(modelName),
                about=[
                    ("Data file", (trained_on or {}).get("filename")),
                    (
                        "Joined with",
                        ", ".join(
                            str((join.get("second_file") or {}).get("filename") or "")
                            for join in (trained_on or {}).get("joins") or []
                        ),
                    ),
                    ("Target" if len(predictor_names) == 1 else "Targets", ", ".join(map(str, predictor_names))),
                ],
            )
            model_comparison = None
            if compare_models and problem_type in ("regression", "classification"):
                from python_scripts.config import VIS_DIR
                from python_scripts.preprocessing.model_comparison import compare_candidates
                from python_scripts.preprocessing.splitting import SplitProbe
                from python_scripts.preprocessing.utilities import _get_scaler

                tracker.update_stage("model_training", "running", 0, "Comparing candidate models...")
                # The candidates are compared on the training rows of the run alone. The
                # pipeline is called once with a probe plan, which returns the split the
                # run will use. The test rows have no part in the choice of the model.
                split_plan.probe = True
                try:
                    if problem_type == "regression":
                        train_fn(modelName, **base, **get_model_kwargs(modelName, {}, False, seed))
                    else:
                        train_fn(**base, **get_model_kwargs(modelName, {}, False, seed))
                    raise RuntimeError("The split of the run was not read before the model comparison.")
                except SplitProbe as probe:
                    comparison_rows = X_data.index.intersection(probe.train_index)
                    n_test_rows = len(probe.test_index)
                finally:
                    split_plan.probe = False
                compare_X, compare_y = X_data.loc[comparison_rows], y_data.loc[comparison_rows]
                time_order = None
                if split_plan.method == "time":
                    time_order = df.loc[comparison_rows, split_plan.column]
                model_comparison = compare_candidates(
                    compare_X,
                    compare_y,
                    problem_type,
                    _get_scaler(scaler),
                    seed=seed,
                    fill_plan=fill_plan,
                    out_dir=VIS_DIR,
                    progress=lambda pct, msg: tracker.update_stage("model_training", "running", pct // 4, msg),
                    # The target scaling of the run, so a candidate is ranked on the
                    # procedure that the chosen model is then fitted with.
                    target_transformer=_get_scaler(y_scaler_kind) if problem_type == "regression" else None,
                    groups=df[split_plan.column] if split_plan.method == "group" else None,
                    time_order=time_order,
                    categorical_cols=transformer_names if useTransformer == "Yes" else None,
                )
                if model_comparison.get("chosen"):
                    modelName = model_comparison["chosen"]
                    scaler = scaler_for_model(modelName, scaler)
                    train_fn, problem_type = MODEL_REGISTRY[modelName]
                    check_target_count(problem_type, modelName, len(predictor_names))
                    hyperparameters = {}
                    nonreq = False
                    estimator_params = {}
                model_comparison = {
                    k: v
                    for k, v in model_comparison.items()
                    if k in ("chosen", "chosen_label", "summary", "note", "seeds", "folds")
                }
                model_comparison["rows"] = int(len(comparison_rows))
                if problem_type == "regression" and len(predictor_names) > 1:
                    model_comparison["note"] = (
                        (model_comparison.get("note") or "")
                        + f" The comparison scored the first target, {predictor_names[0]}. "
                        "The chosen model is fitted to every target."
                    ).strip()
                model_comparison["note"] = (
                    f"{model_comparison.get('note') or ''} The comparison used the {len(comparison_rows)} training "
                    f"rows, and the {n_test_rows} test rows were not used."
                ).strip()
                if (VIS_DIR / "model_comparison.png").exists():
                    model_comparison["figure"] = "model_comparison.png"
            if hyperparameter_search != "none":
                tracker.note_a_slow_search(note_for_a_slow_search(modelName, scaler))
            kwargs = get_model_kwargs(modelName, hyperparameters, nonreq, seed)
            # Advanced-form values whose names are the estimator's own parameters reach
            # the estimator even where the trainer does not read them (LinearSVR dual,
            # MiniBatchKMeans n_init). Values the guided page typed take precedence.
            # The More options switch does not decide this. Twelve regression models read
            # no form value in their trainer, and a typed value was ignored with the switch off.
            estimator_params = form_estimator_params(modelName, hyperparameters, estimator_params)
            # The guided page sends parameters by their scikit-learn names; the
            # pipelines set them on the estimator the trainer built.
            params_token = set_estimator_params(estimator_params)
            try:
                if problem_type == "cluster":
                    base_c = dict(
                        train_data=df,
                        X=df[indicator_names],
                        units=units,
                        X_scaler_type=scaler,
                        seed=seed,
                        quantileBinDict=quantileBinDict,
                        sigfig=sigfig,
                        useTransformer=useTransformer,
                        categorical_cols=transformer_names,
                        test_size=testSize,
                        k_min=2,
                        k_max=8,
                        outlier_method=outlier_method,
                        outlier_action=outlier_action,
                        progress_tracker=tracker,
                        modeling_mode=modeling_mode,
                    )
                    result = train_fn(**base_c, **kwargs)
                elif problem_type == "regression":
                    result = train_fn(modelName, **base, **kwargs)
                else:
                    result = train_fn(**base, **kwargs)
            finally:
                reset_estimator_params(params_token)
            # Pipelines append a baseline comparison as their last element.
            baseline_info = result[11] if problem_type != "cluster" and len(result) > 11 else None
            # The scores before rounding to the decimal places of the page. The warnings
            # read these values. With 0 decimal places the rounded R² values were 1 and 0.
            exact_scores = {}
            if problem_type == "classification":
                (
                    report,
                    cm,
                    params,
                    shapes,
                    storedModel,
                    X_scaler,
                    quantileBin_results,
                    feature_order,
                    additional_metrics,
                    feature_selection_info,
                    outlier_info,
                ) = unpack_classification_result(result)
            elif problem_type == "cluster":
                # run_clustering appends outlier_info; older trainers may still return 11 items.
                (
                    train_results,
                    test_results,
                    params,
                    shapes,
                    storedModel,
                    X_scaler,
                    quantileBin_results,
                    feature_order,
                    best_k,
                    centers,
                    silhouette_grid,
                ) = result[:11]
                outlier_info = result[11] if len(result) > 11 else None
            else:
                (
                    train_results,
                    test_results,
                    params,
                    shapes,
                    storedModel,
                    y_scaler,
                    X_scaler,
                    quantileBin_results,
                    feature_order,
                    feature_selection_info,
                    outlier_info,
                ) = result[:11]

        # The pipeline fitted the plan on its training rows; inference reuses these values.
        if fill_plan.fitted:
            store["impute_fill_values"] = {**impute_fills, **fill_plan.nan_fills}
            store["zero_fill_values"] = dict(fill_plan.zero_fills)
        reset_fill_plan(fill_plan_token)
        fill_plan_token = None
        reset_split_plan(split_plan_token)
        split_plan_token = None
        if last_value_token is not None:
            reset_last_value(last_value_token)
            last_value_token = None

        fmt = f".{sigfig}f"

        # results go in result dictionary and get written to excel file

        # Initialize feature selection and outlier info only if not already set by regression pipeline
        # (Regression models set these values, classification/clustering models don't)
        if "feature_selection_info" not in locals():
            feature_selection_info = None
        if "outlier_info" not in locals():
            outlier_info = None

        cv_file = None

        def _cv_label():
            """The fold rule that cross-validation used: the split plan replaces the selected type."""
            if split_plan.method == "group":
                return f"grouped folds on '{split_plan.column}'"
            if split_plan.method == "time":
                return f"time-ordered folds on '{split_plan.column}'"
            return cross_validation_type

        # The model is trained at this point. Folds that all fail leave the run without
        # cross-validation scores, and the reason is stated with the results.
        cv_failure = []

        def _cross_validate(**settings):
            try:
                return run_cross_validation(**settings)
            except RunCancelled:
                raise
            except Exception as e:
                from core.files import error_text

                cv_failure.append(error_text(e))
                logger.warning("Cross-validation gave no scores: %s", e)
                return None

        # Use normalized check for cross validation
        cv_summary_data = None
        if cv_enabled:
            # Update cross-validation status to running
            tracker.update_stage(
                "cross_validation",
                "running",
                10,
                f"Running {cross_validation_type} with {cross_validation_folds} folds...",
            )
            if problem_type == "classification":
                cv_result = _cross_validate(
                    df=df,
                    indicator_names=indicator_names,
                    predictor_names=predictor_names,
                    model=storedModel,
                    scaler=scaler_step_for_model(modelName, scaler),
                    cv_type=cross_validation_type,
                    cv_folds=cross_validation_folds,
                    useTransformer=useTransformer,
                    transformer_cols=transformer_names,
                    seed=seed,
                    problem_type="classification",
                    fill_plan=fill_plan,
                    split_plan=split_plan,
                )
                if cv_result and isinstance(cv_result, tuple) and cv_result[0] is not None:
                    cv_file_path, cv_summary_df = cv_result
                    cv_file = cv_file_path.name
                    fit_xlsx_column_widths(cv_file_path, about=_about_file(), digits=sigfig)
                    # Convert summary to dict for JSON serialization
                    cv_summary_data = cv_summary_df.to_dict("records")
                    tracker.update_stage(
                        "cross_validation",
                        "completed",
                        100,
                        f"Cross-validation complete ({_cv_label()}, {cross_validation_folds} folds)",
                    )
                elif cv_result and not isinstance(cv_result, tuple):
                    # Backward compatibility - old return format
                    cv_file = cv_result.name
                    tracker.update_stage(
                        "cross_validation",
                        "completed",
                        100,
                        f"Cross-validation complete ({_cv_label()}, {cross_validation_folds} folds)",
                    )
            elif modelName not in CLUSTER_MODELS:
                cv_result = _cross_validate(
                    df=df,
                    indicator_names=indicator_names,
                    predictor_names=predictor_names,
                    model=storedModel,
                    scaler=scaler,
                    cv_type=cross_validation_type,
                    cv_folds=cross_validation_folds,
                    useTransformer=useTransformer,
                    transformer_cols=transformer_names,
                    seed=seed,
                    problem_type="regression",
                    y_scaler_type=y_scaler_kind,
                    fill_plan=fill_plan,
                    split_plan=split_plan,
                )
                if cv_result and isinstance(cv_result, tuple) and cv_result[0] is not None:
                    cv_file_path, cv_summary_df = cv_result
                    cv_file = cv_file_path.name
                    fit_xlsx_column_widths(cv_file_path, about=_about_file(), digits=sigfig)
                    # Convert summary to dict for JSON serialization
                    cv_summary_data = cv_summary_df.to_dict("records")
                    tracker.update_stage(
                        "cross_validation",
                        "completed",
                        100,
                        f"Cross-validation complete ({_cv_label()}, {cross_validation_folds} folds)",
                    )
                elif cv_result and not isinstance(cv_result, tuple):
                    # Backward compatibility - old return format
                    cv_file = cv_result.name
                    tracker.update_stage(
                        "cross_validation",
                        "completed",
                        100,
                        f"Cross-validation complete ({_cv_label()}, {cross_validation_folds} folds)",
                    )

            if cv_failure:
                tracker.update_stage("cross_validation", "completed", 100, "Cross-validation gave no scores")

        ## Classification results
        if problem_type == "classification":
            # Initialize additional_metrics - will be set by models that return it via unpack_classification_result
            if "additional_metrics" not in locals():
                additional_metrics = None

            # Convert to list if needed (handle both lists and numpy arrays)
            indicator_list = indicator_names.tolist() if hasattr(indicator_names, "tolist") else list(indicator_names)
            predictor_list = predictor_names.tolist() if hasattr(predictor_names, "tolist") else list(predictor_names)

            # {'Adelie Penguin (Pygoscelis adeliae)': {'precision': 1.0, 'recall': 1.0, 'f1-score': 1.0, 'support':
            # 34.0},
            # 'Chinstrap penguin (Pygoscelis antarctica)': {'precision': 1.0, 'recall': 1.0, 'f1-score': 1.0, 'support':
            # 11.0},
            #  'Gentoo penguin (Pygoscelis papua)': {'precision': 1.0, 'recall': 1.0, 'f1-score': 1.0, 'support': 22.0},
            #  'accuracy': 1.0, 'macro avg': {'precision': 1.0, 'recall': 1.0, 'f1-score': 1.0, 'support': 67.0},
            #  'weighted avg': {'precision': 1.0, 'recall': 1.0, 'f1-score': 1.0, 'support': 67.0}}

            exact_scores["test"] = report["accuracy"]
            result = {
                "accuracy": format(round(report["accuracy"], sigfig), fmt),
                "precision": format(round(report["weighted avg"]["precision"], sigfig), fmt),
                "recall": format(round(report["weighted avg"]["recall"], sigfig), fmt),
                "f1score": format(round(report["weighted avg"]["f1-score"], sigfig), fmt),
                "support": str(int(round(report["weighted avg"]["support"]))),
                "macro_precision": format(round(report["macro avg"]["precision"], sigfig), fmt),
                "macro_recall": format(round(report["macro avg"]["recall"], sigfig), fmt),
                "macro_f1score": format(round(report["macro avg"]["f1-score"], sigfig), fmt),
                "macro_support": str(int(round(report["macro avg"]["support"]))),
                "indicators": [str(i) for i in indicator_list],
                "predictors": [str(p) for p in predictor_list],
                "cross_validation_file": cv_file,
                "cross_validation_summary": cv_summary_data,
                "cross_validation_names": score_names(cv_summary_data),
                "cross_validation_digits": sigfig,
                "model_params": _json_safe_params(params),  # Sanitize: get_params() can include estimators
                "model_params_of_all": _params_of_all(params),
                "feature_selection_info": feature_selection_info,
                "outlier_info": outlier_info,
            }

            # An export failure must not lose a completed run, as it does not for the other two.
            try:
                write_to_excelClassifier(
                    data,
                    indicator_names,
                    predictor_names,
                    stratify_name,
                    scaler,
                    seed,
                    modelName,
                    params,
                    units,
                    report,
                    cm,
                    additional_metrics=additional_metrics,
                    outlier_info=outlier_info,
                    cross_validation_summary=cv_summary_data,
                    feature_selection_info=feature_selection_info,
                )
            except Exception as excel_err:
                logger.warning("Excel export failed (model results unchanged): %s", excel_err)
            else:
                fit_xlsx_column_widths(
                    _config.VIS_DIR / "model_performance.xlsx", _setting_rows(), _about_file(), sigfig
                )

        ## Cluster results
        elif modelName in CLUSTER_MODELS:
            best_k_int = int(best_k) if best_k is not None else 0
            result = {
                "train_silhouette": _cluster_score(train_results["silhouette"], sigfig),
                "train_calinski_harabasz": _cluster_score(train_results["calinski_harabasz"], sigfig),
                "train_davies_bouldin": _cluster_score(train_results["davies_bouldin"], sigfig),
                "test_silhouette": _cluster_score(test_results["silhouette"], sigfig),
                "test_calinski_harabasz": _cluster_score(test_results["calinski_harabasz"], sigfig),
                "test_davies_bouldin": _cluster_score(test_results["davies_bouldin"], sigfig),
                "best_k": best_k_int,
                "model_params": _json_safe_params(params),  # Sanitize: get_params() can include estimators
                "model_params_of_all": _params_of_all(params),
                "outlier_info": outlier_info,
                "feature_selection_info": None,
                "skipped_options": skipped_options,
            }
            # write to excel for cluster (NaN metrics can make xlsxwriter raise with nan_inf_to_errors)
            try:
                write_to_excelCluster(
                    data,
                    indicator_names,
                    stratify_name,
                    scaler,
                    seed,
                    modelName,
                    params,
                    units,
                    train_results["silhouette"],
                    train_results["calinski_harabasz"],
                    train_results["davies_bouldin"],
                    test_results["silhouette"],
                    test_results["calinski_harabasz"],
                    test_results["davies_bouldin"],
                    best_k,
                    centers,
                    silhouette_grid,
                )
            except Exception as excel_err:
                logger.warning("Excel export failed for cluster (model results unchanged): %s", excel_err)
            else:
                fit_xlsx_column_widths(
                    _config.VIS_DIR / "model_performance.xlsx", _setting_rows(), _about_file(), sigfig
                )

        ## Regression results
        else:
            trainOverall = train_results.iloc[-1]
            testOverall = test_results.iloc[-1]

            # std of RMSE = np.std(all the target rmse) and np.std(all the test rmse)
            train_rmse_values = train_results["RMSE"][:-1]
            test_rmse_values = test_results["RMSE"][:-1]
            train_mae_values = train_results["MAE"][:-1]
            test_mae_values = test_results["MAE"][:-1]

            train_rmse_std = _spread(train_rmse_values)
            train_mae_std = _spread(train_mae_values)
            test_rmse_std = _spread(test_rmse_values)
            test_mae_std = _spread(test_mae_values)

            # Extract sample counts from shapes dictionary (shapes contains tuples like (n_samples, n_features))
            train_n = shapes.get("X_train", (0,))[0] if isinstance(shapes, dict) and "X_train" in shapes else 0
            test_n = shapes.get("X_test", (0,))[0] if isinstance(shapes, dict) and "X_test" in shapes else 0

            exact_scores["train"] = getattr(train_results, "attrs", {}).get("exact_overall_r2", trainOverall["R²"])
            exact_scores["test"] = getattr(test_results, "attrs", {}).get("exact_overall_r2", testOverall["R²"])
            result = {
                "trainscore": format(round(trainOverall["R²"], sigfig), fmt),
                # R² compares the test rows with their mean, so one test row gives no number.
                "valscore": "N/A" if np.isnan(testOverall["R²"]) else format(round(testOverall["R²"], sigfig), fmt),
                "trainrmse": format(round(trainOverall["RMSE"], sigfig), fmt),
                "trainrmsestd": format(round(train_rmse_std, sigfig), fmt) if train_rmse_std is not None else "N/A",
                "trainmae": format(round(trainOverall["MAE"], sigfig), fmt),
                "trainmaestd": format(round(train_mae_std, sigfig), fmt) if train_mae_std is not None else "N/A",
                "valrmse": format(round(testOverall["RMSE"], sigfig), fmt),
                "valrmsestd": format(round(test_rmse_std, sigfig), fmt) if test_rmse_std is not None else "N/A",
                "valmae": format(round(testOverall["MAE"], sigfig), fmt),
                "valmaestd": format(round(test_mae_std, sigfig), fmt) if test_mae_std is not None else "N/A",
                "train_n": int(train_n) if train_n else 0,
                "test_n": int(test_n) if test_n else 0,
                "indicators": [
                    str(i)
                    for i in (indicator_names.tolist() if hasattr(indicator_names, "tolist") else list(indicator_names))
                ],
                "predictors": [
                    str(p)
                    for p in (predictor_names.tolist() if hasattr(predictor_names, "tolist") else list(predictor_names))
                ],
                "cross_validation_file": cv_file,
                "cross_validation_summary": cv_summary_data,
                "cross_validation_names": score_names(cv_summary_data),
                "cross_validation_digits": sigfig,
                "model_params": _json_safe_params(params),  # Sanitize: get_params() can include estimators
                "model_params_of_all": _params_of_all(params),
                # None when the pipeline ran without feature selection
                "feature_selection_info": feature_selection_info,
                "outlier_info": outlier_info,  # Outlier handling details (None if not set by regression pipeline)
            }
            regression_visuals = []

            # With feature selection or outlier handling, the run also fits a comparison model without
            # those settings and draws the same graphics of that model. The graphics of the reported
            # model then have "_advanced" in their names. The page lists the graphics of the reported
            # model alone, because a graphic of the comparison model beside the scores of the reported
            # model reads as the reported model (2026-12-28).
            vis_dir = _config.VIS_DIR
            compared = any(
                (vis_dir / name).exists()
                for name in ("target_plot_1_advanced.png", "target_plot_pred_actual_1_advanced.png")
            )
            suffix, visual_type = ("_advanced", "advanced") if compared else ("", "baseline")

            # Determine mode label
            mode_label = (
                "DiGiTerra"
                if modeling_mode == "simple"
                else ("DiGiTerra Advanced Modeling" if modeling_mode == "advanced" else "DiGiTerra AutoML")
            )

            # Predicted vs Actual and Test Residuals come first, as the defaults of the two panels.
            for label, base in (
                ("Predicted vs Actual (per target)", "target_plot_pred_actual"),
                ("Test Residuals (per target)", "target_plot_residuals"),
                ("Predicted vs Actual + Residuals (combined, per target)", "target_plot"),
            ):
                if (vis_dir / f"{base}_1{suffix}.png").exists():
                    regression_visuals.append(
                        {"label": f"{label} - {mode_label}", "file": f"{base}{suffix}", "type": visual_type}
                    )
            if not regression_visuals:
                regression_visuals.append(
                    {"label": "Predicted vs Actual + Residuals (per target)", "file": "target_plot", "type": "default"}
                )

            regression_candidates = [
                ("regression_predicted_vs_actual.png", "Predicted vs Actual (summary)"),
                ("regression_residuals_hist.png", "Residuals Histogram"),
                ("regression_residuals_vs_fitted.png", "Residuals vs Fitted"),
                ("regression_density.png", "Actual vs Predicted Density"),
                ("regression_feature_importance.png", "Feature Importance"),
                ("regression_permutation_importance.png", "Permutation Importance"),
            ]

            if (vis_dir / f"shap_summary{suffix}.png").exists():
                regression_visuals.append(
                    {"label": f"SHAP Summary - {mode_label}", "file": f"shap_summary{suffix}", "type": visual_type}
                )

            # Add other regression candidates (these have one version each)
            for filename, label in regression_candidates:
                if (vis_dir / filename).exists():
                    regression_visuals.append({"label": label, "file": filename, "type": "default"})
            if compare_models and model_comparison and model_comparison.get("figure"):
                regression_visuals.insert(
                    0, {"label": "Candidate model comparison", "file": "model_comparison.png", "type": "default"}
                )

            result["regression_visuals"] = regression_visuals
            try:
                write_to_excelRegression(
                    data,
                    indicator_names,
                    predictor_names,
                    stratify_name,
                    modelName,
                    params,
                    units,
                    trainOverall,
                    testOverall,
                    train_results,
                    test_results,
                    scaler,
                    seed,
                    shapes,
                    quantileBin_results,
                    cross_validation_summary=cv_summary_data,
                    feature_selection_info=feature_selection_info,
                    outlier_info=outlier_info,
                )
            except Exception as excel_err:
                logger.warning("Excel export failed (model results unchanged): %s", excel_err)
            else:
                fit_xlsx_column_widths(
                    _config.VIS_DIR / "model_performance.xlsx", _setting_rows(), _about_file(), sigfig
                )

            try:
                _y_train = df[predictor_names].to_numpy()
                store["y_train_mean"] = float(np.mean(_y_train))
                store["y_train_std"] = float(np.std(_y_train))
            except Exception:
                store["y_train_mean"] = None
                store["y_train_std"] = None

            store["y_scaler"] = y_scaler

        # A y_scaler left over from an earlier regression run would inverse-transform
        # the next run's cluster labels or class codes.
        if problem_type != "regression":
            store["y_scaler"] = None
        store["model"] = (
            storedModel  # 10/1 Rowan this is how the model is stored, it is returned from the train functions
        )
        store["X_scaler"] = X_scaler
        store["feature_order"] = feature_order
        # How far a new row sits from the training rows. Fitted by the pipeline while
        # the training matrix was in scope; None when it could not be measured.
        store["applicability"] = get_applicability()
        # The half-width of a 90 percent interval, for a regression run.
        store["conformal"] = get_conformal()
        interval_shortfall = get_conformal_shortfall()
        # Read once, then cleared. The pipelines clear these on entry as well; doing
        # it on both sides means no record survives the run that made it even when a
        # run raises between the two points.
        set_applicability(None)
        set_conformal(None)
        # Store predictor names for use in prediction (handles multi-target regression)
        store["predictor_names"] = predictor_names
        # Store model type and training visualization for inference results page
        if problem_type == "classification":
            store["model_type"] = "classification"
            store["training_visualization"] = "confusion_matrix.png"
            store["training_visualization_version"] = str(int(time.time() * 1000))
        elif modelName in CLUSTER_MODELS:
            store["model_type"] = "cluster"
            # A run with one feature has no map.
            _map = "cluster_pca_train.png"
            store["training_visualization"] = _map if (_config.VIS_DIR / _map).exists() else "cluster_sizes.png"
            store["training_visualization_version"] = str(int(time.time() * 1000))
        else:
            store["model_type"] = "regression"
            rv = result.get("regression_visuals") or []
            use_advanced = any(v.get("type") == "advanced" for v in rv)
            pred_actual_name = (
                "target_plot_pred_actual_1_advanced.png" if use_advanced else "target_plot_pred_actual_1.png"
            )
            if (vis_dir / pred_actual_name).exists():
                store["training_visualization"] = pred_actual_name
            else:
                inference_filename = shapes.get("training_visualization_filename") if isinstance(shapes, dict) else None
                if inference_filename:
                    store["training_visualization"] = inference_filename
                else:
                    store["training_visualization"] = (
                        "target_plot_1_advanced.png" if use_advanced else "target_plot_1.png"
                    )
            store["training_visualization_version"] = str(int(time.time() * 1000))

        # Results from the test rows themselves: a range for each score, the rows with the
        # largest errors, and a file with one line for each test row.
        holdout = get_holdout_rows()
        set_holdout_rows(None)
        if problem_type != "cluster" and holdout is not None:
            file_rows = table_file_rows(store)
            summary = summarize_holdout(
                holdout,
                seed,
                table=df,
                split_method=split_plan.method,
                split_column=split_plan.column,
                by_column=score_by_column,
                file_rows=file_rows,
            )
            # The page shows the numbers with the decimal places of the run.
            for part in summary.values():
                if isinstance(part, dict):
                    part["digits"] = sigfig
            if summary.get("score_ranges"):
                summary["score_ranges"]["text"] = score_range_text(summary["score_ranges"], sigfig)
            result.update(summary)
            try:
                write_holdout_file(
                    holdout,
                    _config.VIS_DIR / TEST_ROWS_FILE,
                    table=df,
                    columns=[split_plan.column, score_by_column],
                    file_rows=file_rows,
                )
                result["test_rows_file"] = TEST_ROWS_FILE
            except Exception as rows_err:
                logger.warning("Test row file not written (model results unchanged): %s", rows_err)
            curve = None
            if draw_learning_curve:
                try:

                    def _curve_step(done, total):
                        tracker.update_stage(
                            "visualization",
                            "running",
                            tracker.graphics_end + (100 - tracker.graphics_end) * done / max(1, total),
                            f"Learning curve: size {done + 1} of {total}",
                        )

                    curve = learning_curve_values(
                        df=df,
                        train_labels=df.index.difference(holdout.measured.index),
                        indicator_names=indicator_names,
                        predictor_names=predictor_names,
                        model=storedModel,
                        scaler=scaler_step_for_model(modelName, scaler),
                        useTransformer=useTransformer,
                        transformer_cols=transformer_names,
                        seed=seed,
                        problem_type=problem_type,
                        y_scaler_type=y_scaler_kind if problem_type == "regression" else "none",
                        fill_plan=fill_plan,
                        split_plan=split_plan,
                        on_step=_curve_step,
                    )
                    curve["digits"] = sigfig
                    curve["text"] = curve_text(curve, sigfig)
                    if curve["points"]:
                        with graphic("Learning curve", _config.VIS_DIR / CURVE_FILE):
                            plot_curve(curve, _config.VIS_DIR / CURVE_FILE, model_label(modelName))
                        curve["file"] = CURVE_FILE
                    result["learning_curve"] = curve
                except Exception as curve_err:
                    logger.warning("Learning curve not drawn (model results unchanged): %s", curve_err, exc_info=True)
                    curve = {
                        "points": [],
                        "reason": "The learning curve was not plotted, because one fit of the curve failed.",
                    }
                    curve["text"] = curve["reason"]
                    result["learning_curve"] = curve
            workbook_path = _config.VIS_DIR / "model_performance.xlsx"
            if workbook_path.is_file():
                add_sheets(workbook_path, {**holdout_sheets(summary, sigfig), **curve_sheet(curve, sigfig)})
                fit_xlsx_column_widths(workbook_path, digits=sigfig)

        result["split_note"] = split_plan.note
        # A finding that needs the fitted model: the gap between the training and test scores.
        gap = overfit_finding(exact_scores.get("train"), exact_scores.get("test"), problem_type)
        not_converged = not_converged_finding(store.get("model"), scaler)
        no_coefficients = no_coefficients_finding(store.get("model"))
        back = log_back_transform_finding(exact_scores.get("train"), exact_scores.get("test"), target_transform)
        too_good = near_perfect_finding(exact_scores.get("test"), problem_type)
        no_interval = None
        if problem_type == "regression" and store.get("conformal") is None and interval_shortfall is not None:
            no_interval = Finding(
                "interval_not_measured",
                "warn",
                f"No 90% prediction interval is reported, because the test set has "
                f"{interval_shortfall} {'row' if interval_shortfall == 1 else 'rows'} and a "
                f"90% interval needs {min_validation_rows()} rows or more. A larger test set gives an interval.",
            )
        limited = None
        if limited_count():
            limited = Finding(
                "log_back_transform_limit",
                "warn",
                f"The conversion from the logarithm limited {limited_count()} predicted values to 1e300 or 1e-300. "
                "Such a prediction is outside any measured range.",
            )
        cv_scope = None
        left_out = []
        if feature_selection_method != "none" and feature_selection_k:
            left_out.append("feature selection")
        if outlier_method != "none":
            left_out.append("outlier handling")
        if _zero_setting in ("mean", "median", "mode") and drop_zero != "none":
            left_out.append("replacement of zeros")
        if locals().get("cv_file") and left_out:
            cv_scope = Finding(
                "cross_validation_scope",
                "warn",
                f"The cross-validation folds do not repeat {', '.join(left_out)}. The cross-validation scores "
                "are for the model on every feature column and on unchanged rows. The test scores are for the "
                "complete procedure, and the two sets of scores can differ.",
            )
        cv_failed_note = None
        if cv_failure:
            result["cross_validation_error"] = cv_failure[0]
            cv_failed_note = Finding(
                "cross_validation_failed",
                "warn",
                f"Cross-validation gave no scores. {cv_failure[0].rstrip('.')}. The model is trained, and the test "
                "scores are complete.",
            )
        cv_type_note = None
        if stratified_type:
            cv_type_note = Finding(
                "cross_validation_type_changed",
                "warn",
                f"The run used plain K-Fold in place of {stratified_type}, because stratified folds need classes "
                "and the target is a number, and the records of the run state KFold.",
            )
        zeros_note = None
        if target_zeros_replaced and problem_type != "cluster":
            zeros_note = Finding(
                "target_zeros_replaced",
                "warn",
                f"The zero setting replaced {target_zeros_replaced} target values of 0 with another value, in the "
                "training rows and in the test rows. The scores are for the replaced values and not for the "
                "measured values. The scope Feature columns only leaves the target as measured.",
                columns=list(predictor_names),
            )
        fallback_note = None
        fallback_rows = getattr(store.get("model"), "_digiterra_test_fallback", 0)
        if fallback_rows:
            fallback_note = Finding(
                "radius_fallback",
                "warn",
                f"{fallback_rows} test rows had no training row inside the radius. The prediction for such a "
                "row is the value of the nearest training row, which is a different rule from the radius average. "
                "A larger radius leaves fewer such rows.",
            )
        category_note = None
        if modelName in ("CategoricalNB", "CategoricalNB_classifier"):
            feature_frame = df[[c for c in indicator_names if c in df.columns]].select_dtypes(include="number")
            fractional = [c for c in feature_frame.columns if (feature_frame[c].dropna() % 1 != 0).any()]
            if fractional:
                category_note = Finding(
                    "categorical_nb_continuous",
                    "warn",
                    "CategoricalNB reads each feature value as a category code. These feature columns contain "
                    "measurements with decimals, and scaling puts the values of a column into at most two "
                    "categories. GaussianNB is the model for measurements.",
                    columns=[str(c) for c in fractional[:20]],
                )
        scaler_note = None
        if scaler != requested_scaler:
            scaler_note = Finding(
                "scaler_changed",
                "warn",
                f"The run used the MinMax scaler in place of the {requested_scaler} scaler, because the model takes "
                "no negative feature value, and the records of the run state the MinMax scaler.",
            )
        # The rows that the cleaning settings removed, stated with the results.
        rows_removed_note = None
        removed_rows = int(rows_before_cleaning) - rows_after_cleaning
        if removed_rows > 0:
            scope = {
                "all": "in any column of the file",
                "indicator": "in a feature column",
                "target": "in a target column",
                "indicatorAndTarget": "in a feature or target column",
            }.get(str(drop_missing), "in the columns of the cleaning settings")
            blanks = f"a blank {scope}" if drop_missing != "none" and str(impute_strategy) == "none" else ""
            zeros = "a zero" if str(zero_handle) == "drop" else ""
            because = f" because of {' or '.join(filter(None, (blanks, zeros)))}" if blanks or zeros else ""
            rows_removed_note = Finding(
                "rows_removed",
                rows_removed_severity(int(rows_before_cleaning), rows_after_cleaning, class_losses),
                f"The cleaning settings removed {removed_rows} of {int(rows_before_cleaning)} rows{because}, "
                f"and the run used {rows_after_cleaning} rows.",
            )
        # Checks of a run with past-value columns: the split, and features of the same time as the target.
        past_split_note = None
        past_same_time_note = None
        past_rows_note = None
        if past_config:
            spec_p = past_config["spec"]
            if past_rows_removed:
                past_rows_note = Finding(
                    "past_values_rows_removed",
                    "warn",
                    f"{past_rows_removed:,} rows were removed before the run, because a past-value column of the "
                    "model has a blank there, which happens at the start of a record or after a gap.",
                )
            if problem_type != "cluster" and not (
                split_plan.method == "time" and split_plan.column == spec_p["time_column"]
            ):
                past_split_note = Finding(
                    "past_values_split_not_by_time",
                    "warn",
                    "The model uses past-value columns, and the test rows are not the latest rows in time, "
                    "and the test score can be too high because consecutive readings are similar. "
                    "Select the time-ordered split with "
                    f"column '{spec_p['time_column']}', then train again.",
                )
            known = set(past_config["new_columns"]) | {spec_p["time_column"], spec_p.get("site_column")}
            same_time = [str(c) for c in indicator_names if c not in known]
            if problem_type != "cluster" and same_time:
                past_same_time_note = Finding(
                    "past_values_same_time_features",
                    "warn",
                    "These feature columns have values from the same time as the target. A forecast can use such "
                    "a column only when the value is known ahead of time, such as a date or a planned setting. "
                    "For a measured column, use the past-value columns.",
                    columns=same_time[:20],
                )
        unselected_category_note = None
        if categories_left_out:
            unselected_category_note = Finding(
                "category_not_a_feature",
                "warn",
                "The model does not read these category columns because they are not among the selected features. "
                "Add a column to the features to use it.",
                columns=categories_left_out[:20],
            )
        left_out_note = None
        if problem_type != "cluster":
            encoded = set(transformer_names or []) if useTransformer == "Yes" else set()
            # The pipelines read number columns, and True/False is not a number type.
            text_features = [
                str(c)
                for c in indicator_names
                if c in df.columns
                and c not in encoded
                and (pd.api.types.is_bool_dtype(df[c]) or not pd.api.types.is_numeric_dtype(df[c]))
            ]
            if text_features:
                left_out_note = Finding(
                    "text_feature_left_out",
                    "warn",
                    "These selected feature columns contain text or the values True and False, and the model does not "
                    "read them. A cell such as a detection limit in a spelling that DiGiTerra does not recognize "
                    "makes a column text. "
                    "Correct the cells, or encode the column as categories.",
                    columns=text_features[:20],
                )
        graphics_note = None
        if graphics_not_drawn():
            graphics_note = Finding(
                "graphics_not_drawn",
                "warn",
                "These graphics could not be plotted from the values of this run: "
                + "; ".join(graphics_not_drawn())
                + ". The model and its scores are not affected. Predictions that are far too large, from a "
                "model that did not converge, are a common cause.",
            )
        network_note = None
        _network_rows = shapes.get("X_train", (0,))[0] if isinstance(shapes, dict) and "X_train" in shapes else None
        _network_text = small_table_message(modelName, _network_rows)
        if _network_text:
            network_note = Finding("network_small_table", "warn", _network_text)
        _tabicl_text = tabicl_message(modelName, _network_rows)
        if _tabicl_text:
            network_note = Finding("tabicl_training_rows", "warn", _tabicl_text)
        search_note = None
        if search_left_out():
            search_note = Finding("search_settings_left_out", "warn", search_left_out())
        _test_rows = shapes.get("X_test", (0,))[0] if isinstance(shapes, dict) and "X_test" in shapes else 0
        few_test_rows = small_test_set_finding(int(_test_rows or 0), problem_type)
        if _test_rows:
            # The check before the run counted from the test size, and this is the count of the split.
            guardrail_report.findings = [f for f in guardrail_report.findings if f.code != "small_test_set"]
        for finding in (
            few_test_rows,
            class_not_in_test_set_finding(baseline_info),
            search_note,
            network_note,
            not_converged,
            no_coefficients,
            gap,
            back,
            too_good,
            no_interval,
            limited,
            cv_scope,
            cv_failed_note,
            cv_type_note,
            zeros_note,
            fallback_note,
            category_note,
            scaler_note,
            left_out_note,
            unselected_category_note,
            graphics_note,
            rows_removed_note,
            past_rows_note,
            past_split_note,
            past_same_time_note,
            _strata_note(split_without_strata()),
        ):
            if finding is not None:
                guardrail_report.findings.append(finding)
                _log_finding(finding)
        result["data_checks"] = guardrail_report.to_dict()
        # Every value the pipeline changed without a request, in the order the changes were made.
        result["data_checks"]["repairs"] = list(run_repairs)
        forced = bool(allow_unsafe and guardrail_report.blocking)
        result["data_checks"]["allow_unsafe"] = bool(allow_unsafe)
        result["data_checks"]["forced"] = forced
        result["data_checks"]["override_reason"] = override_reason if allow_unsafe else None
        # A run trained past a blocking finding is labeled here and in the model card.
        result["data_checks"]["status"] = "less valid for conclusion making" if forced else "no blocking findings"
        result["target_transform"] = "log10" if locals().get("target_transform") == "log" else "none"
        result["detection_limits_note"] = describe_detection_limits(store.get("detection_limits"))
        result["number_codes_note"] = number_codes_note
        result["join_note"] = describe_joins((trained_on or {}).get("joins"))
        result["baseline"] = baseline_info
        # The score of repeating the last value, when the target has a past-value column.
        result["last_value"] = baseline_info.get("last_value") if isinstance(baseline_info, dict) else None
        result["past_values_note"] = describe_past_values(past_summary) if past_config else None
        result["model_comparison"] = model_comparison if compare_models else None
        result["model_name"] = modelName
        # The pictures that the run has, by name. The page offers these alone.
        result["graphics"] = sorted(path.stem for path in _config.VIS_DIR.current().glob("*.png"))
        result["session_id"] = session_id  # Include session ID in response

        # The list of the runs of the session, for a comparison of the models that were tried.
        try:
            _shapes = shapes if isinstance(shapes, dict) else {}
            earlier_runs = store.get(HISTORY_KEY)
            history = add_entry(
                earlier_runs,
                build_entry(
                    number=next_number(earlier_runs),
                    model_name=modelName,
                    problem_type=problem_type,
                    request=data,
                    result=result,
                    filename=trained_on.get("filename"),
                    joins=trained_on.get("joins"),
                    stratify=stratified_by,
                    features=list(indicator_names),
                    targets=[] if problem_type == "cluster" else list(predictor_names),
                    seed=seed,
                    scaler=scaler,
                    test_size=testSize,
                    train_rows=(_shapes.get("X_train") or (None,))[0],
                    test_rows=(_shapes.get("X_test") or (None,))[0],
                    digits=sigfig,
                ),
            )
            write_history_file(history, _config.VIS_DIR / HISTORY_FILE)
            store[HISTORY_KEY] = history
            result["run_history"] = page_entries(history)
            result["run_history_file"] = HISTORY_FILE
        except Exception as history_err:
            logger.warning("Run history not written (model results unchanged): %s", history_err)

        # From here the run writes its results. A stop that arrived earlier ends the run
        # now with nothing written into the session. A stop that arrives later is refused.
        tracker.begin_commit()
        import uuid as _uuid

        run_id = _uuid.uuid4().hex
        end_run_pdf()
        _config.commit_output_staging(run_id)
        store = store.commit()
        # The session, the folder and the run record name one run. A record that is not
        # written, or a session that is not saved, leaves names that differ, and the
        # export refuses that set.
        store["run_id"] = run_id
        result["run_id"] = run_id
        # The table that this run read, for the code of the run (Code for this run).
        try:
            from python_scripts.reporting.run_code import table_marker

            store["run_table"] = table_marker(store)
        except Exception as marker_err:
            store["run_table"] = None
            logger.warning("Table of the run not recorded (no code is shown): %s", marker_err)

        # What the report of this run shows. The report of an earlier run ends here.
        try:
            from python_scripts.reporting.report import keep_run

            keep_run(store, data, result, trained_on, scaler)
        except Exception as report_err:
            store["report_run"] = store["report_prediction"] = None
            logger.warning("Settings and scores not kept for the report: %s", report_err)

        # The run record: what ran, on which bytes, with which versions, and what came out.
        try:
            store["seed"] = seed
            store["model_name"] = modelName
            # The model of this run replaces a model that was loaded from a file.
            for key in ("imported_manifest", "input_kinds", "received"):
                store[key] = None
            # The record keeps the request as sent and states the scaler that the run used. A run of
            # a model that takes no negative value uses MinMax in place of a standard or robust scaler.
            store["last_training_request"] = dict(data)
            store["feature_scaler"] = scaler
            manifest = build_manifest(store, data, result, store["model_type"], modelName, data=trained_on)
            manifest["run_id"] = run_id
            write_run_record(_config.VIS_DIR.current(), manifest)
            result["model_card_url"] = "/user-visualizations/model_card.html"
            # A PDF of an earlier run that could not be deleted is on the list of files that
            # the routes do not serve, so the page shows no button for it.
            result["graphics_pdf"] = (
                _config.VIS_DIR.current() / "visualizations.pdf"
            ).is_file() and "visualizations.pdf" not in _config.stale_outputs(_config.VIS_DIR.session_dir())
            result["bundle_url"] = "/export-bundle"
        except Exception as record_err:
            logger.warning("Run record not written (model results unchanged): %s", record_err)
            # With manifest.json open in another program the run ended with no word on the
            # page, and the model file and the report of the run were missing (2026-12-24).
            result["run_record_note"] = (
                "This run has no model file or report because the run record was not written. "
                "The scores are from the completed run. A file of the session can be open in "
                "another program. Close the file, then run again."
            )

        # The fitted objects are charged against the process budget beside the frame.
        # The scores are already computed and stay valid, so a model that does not fit
        # is dropped and the result says inference is unavailable rather than the run
        # being thrown away. This runs after the fit because a model cannot be measured
        # before it exists; a worker with a memory limit is the stronger control and is
        # not done.
        try:
            admit_model(storage_session_id, serialized_size(store))
            result["model_retained"] = True
        except Exception as budget_err:
            # A model whose size cannot be measured cannot be charged either, so
            # it is treated as a refusal rather than kept uncharged.
            discard_model(storage_session_id)
            result["model_retained"] = False
            reason = (
                str(budget_err)
                if isinstance(budget_err, MemoryBudgetExceeded)
                else "The fitted model could not be measured against the memory budget."
            )
            result["capacity_note"] = (
                f"{reason} The scores below are from the completed run, but the fitted model was not kept, "
                "and inference on new data is not available for it."
            )
            logger.warning("Fitted model discarded: %s", budget_err)

        # The run wrote the fitted objects into the session; another process can
        # read them once they are written.
        try:
            from core.state import flush as _flush_session

            _flush_session(storage_session_id)
        except Exception as flush_err:
            logger.warning("Session not written after the run: %s", flush_err)

        # Mark all stages complete only now, after the record, the memory check and
        # the session file, so the progress does not read 100 while they run.
        tracker.complete()
        # Store result for SSE endpoint
        set_result(session_id, result)

    except RunCancelled:
        if locals().get("last_value_token") is not None:
            reset_last_value(locals()["last_value_token"])
        if locals().get("split_plan_token") is not None:
            reset_split_plan(locals()["split_plan_token"])
        if locals().get("fill_plan_token") is not None:
            reset_fill_plan(locals()["fill_plan_token"])
        set_result(session_id, {"error": STOPPED_MESSAGE, "cancelled": True, "session_id": session_id})
        _log_without_raising(logging.INFO, f"Run {session_id} was stopped. Nothing of the run was kept.")
    except Exception as e:
        if locals().get("last_value_token") is not None:
            reset_last_value(locals()["last_value_token"])
        if locals().get("split_plan_token") is not None:
            reset_split_plan(locals()["split_plan_token"])
        if locals().get("fill_plan_token") is not None:
            reset_fill_plan(locals()["fill_plan_token"])
        if tracker.cancelled:
            # Stop ended the worker processes of a search, and the search then raises an error of joblib.
            set_result(session_id, {"error": STOPPED_MESSAGE, "cancelled": True, "session_id": session_id})
            _log_without_raising(logging.INFO, f"Run {session_id} was stopped. Nothing of the run was kept.")
            return
        # The result and the terminal progress value are set before the log line, so
        # that a failure of the log line cannot leave the page waiting for the run.
        from core.files import error_text

        text = with_training_rows(e, error_text(e))
        error_result = {"error": text, "session_id": session_id}
        set_result(session_id, error_result)
        # fail() drives progress to the terminal value so the stream delivers this
        # result. Removing the tracker here would delete the result with it.
        tracker.fail(text)
        _log_without_raising(logging.ERROR, f"Error in model training: {e}", exc_info=True)
    finally:
        search_workers.run_ends(session_id)
        end_run_pdf()
        # A run that did not commit leaves the files of the earlier run as they were.
        _config.discard_output_staging()

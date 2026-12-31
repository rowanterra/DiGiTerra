"""
Shared helpers for preprocessing, prediction, and Excel export. VIS_DIR (from config)
is the directory for predictions.csv and similar output. Paths are set in python_scripts/config.py.
"""

import logging
import re
from contextvars import ContextVar
from pathlib import Path

import numpy as np
import pandas as pd
import xlsxwriter
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import (
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    ShuffleSplit,
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_validate,
)
from sklearn.pipeline import Pipeline

from python_scripts.config import VIS_DIR
from python_scripts.preprocessing.split_fill import fold_fill_steps, unfilled_columns, with_target_zeros_replaced
from python_scripts.preprocessing.uncertainty import interval_bounds
from python_scripts.preprocessing.utilities import (
    _get_scaler,
    class_target,
    make_preprocessor,
    number_column_that_takes,
)
from python_scripts.reporting.page_text import CROSS_VALIDATION, OUTLIERS, SCALERS, SELECTION
from python_scripts.reporting.workbook_style import (
    MAX_WIDTH,
    MIN_WIDTH,
    SETTINGS_SHEETS,
    add_about_sheet,
    score_formats,
    style_workbook,
)

logger = logging.getLogger(__name__)

# The file that the last prediction of this thread wrote, such as predictions_<16 hex>.csv.
_LAST_PREDICTIONS_FILE: ContextVar = ContextVar("last_predictions_file", default=None)


def last_predictions_file() -> str | None:
    return _LAST_PREDICTIONS_FILE.get()


def _update_shared_predictions(own, shared) -> None:
    """Copy the predictions of one request over predictions.csv."""
    import shutil

    shutil.copyfile(own, shared)


def unpack_classification_result(result_tuple):
    """
    Split a classification result tuple into named parts, accepting the older shorter tuple.
    Handles old format (8 or 9 values) and new format (11 values with additional_metrics, feature_selection_info,
    outlier_info).

    Returns:
        tuple: (report, cm, params, shapes, storedModel, X_scaler, quantileBin_results, feature_order,
                additional_metrics, feature_selection_info, outlier_info)
    """
    n = len(result_tuple)
    if n >= 11:
        return tuple(result_tuple[:11])
    if n >= 9:
        return result_tuple[:9] + (None,) * (11 - 9)
    # Old format - pad with None
    return result_tuple + (None,) * (11 - n)


def _constant_as_number(setting):
    """The number of a constant setting such as the text "0" or "0.01". Other settings stay as they are."""
    if isinstance(setting, str):
        try:
            number = float(setting)
        except ValueError:
            return setting
        return number if np.isfinite(number) else setting
    return setting


def preprocess_data(
    df,
    target_cols=None,
    indicator_cols=None,
    drop_missing="all",  # 'all', 'indicator', 'target' should be a check box or something maybe?
    impute_strategy=None,  # None, 'mean', 'median', 'knn', or 0 or 0.01
    drop_zero="all",
    zero_handle="drop",  # 'none', 'drop', 'mean', 'median', or numeric constant for replacement
    zero_replace_values=None,  # list of exact values to convert to 0
    zero_replace_patterns=None,  # list of lambda or callable to match patterns (e.g., lambda x: str(x).startswith('<'))
    fill_values=None,  # {column: value} to reuse instead of recomputing (inference reuses training fills)
    fill_values_out=None,  # mutable dict the function writes the fills it used into
    zero_fill_values=None,  # {column: value} replacing zeros, reused at inference
    fill_plan_out=None,  # a FillPlan; when given, mean/median fills are recorded here and deferred to the split
    class_cols=None,  # columns of class or category numbers. Such a 0 is a name, so the zero setting leaves it alone
):
    df_clean = df.copy()
    indicator_cols = list(indicator_cols or [])
    target_cols = list(target_cols or [])
    class_cols = set(class_cols or [])
    # The page sends a constant fill as the text "0" or "0.01".
    impute_strategy = _constant_as_number(impute_strategy)
    zero_handle = _constant_as_number(zero_handle)

    # No supervised targets (e.g. clustering): target-only scopes are invalid; downgrade safely.
    if not target_cols:
        if drop_missing == "target":
            drop_missing = "none"
        elif drop_missing == "indicatorAndTarget":
            drop_missing = "indicator"
        if drop_zero == "target":
            drop_zero = "none"
        elif drop_zero == "indicatorAndTarget":
            drop_zero = "indicator"

    if drop_zero == "none" or (isinstance(zero_handle, str) and str(zero_handle).lower() == "none"):
        zero_handle_norm = "none"
    else:
        zero_handle_norm = zero_handle if zero_handle is not None else "drop"

    # no impute strategy: drop the rows the user selected
    if impute_strategy == "none":
        if drop_missing == "all":
            df_clean.dropna(inplace=True)
        elif drop_missing == "indicator":
            # one missing indicator drops the row
            df_clean.dropna(subset=indicator_cols, how="any", inplace=True)
        elif drop_missing == "target" and target_cols:
            # one missing target drops the row
            df_clean.dropna(subset=target_cols, inplace=True, how="any")
        elif drop_missing == "indicatorAndTarget":
            subset = indicator_cols + target_cols
            df_clean.dropna(subset=subset, inplace=True, how="any")

    # impute strategy: replace missing values. A constant is filled in here. A statistic is
    # filled in after the zero setting, the order of FillPlan.transform, so a blank that was
    # filled with a median of 0 is not a zero of the file, in training and in prediction.
    statistic_fills = {}
    impute_scope = []
    if impute_strategy != "none":
        if drop_missing == "all":
            impute_scope = list(df_clean.select_dtypes(include=[np.number]).columns)
        elif drop_missing == "indicator":
            impute_scope = list(df_clean[indicator_cols].select_dtypes(include=[np.number]).columns)
        elif drop_missing == "target" and target_cols:
            impute_scope = list(df_clean[target_cols].select_dtypes(include=[np.number]).columns)
        elif drop_missing == "indicatorAndTarget":
            subset_cols = indicator_cols + target_cols
            impute_scope = list(df_clean[subset_cols].select_dtypes(include=[np.number]).columns)
        else:
            impute_scope = []

        # The target is never filled: a made-up target would be trained on and then
        # scored as truth in the test split (pipeline review of 2026-09-24). Rows
        # with a blank target are dropped by the pipeline instead.
        impute_scope = [c for c in impute_scope if c not in (target_cols or [])]
        supplied = dict(fill_values or {})
        deferred = fill_plan_out is not None and impute_strategy in ("mean", "median", "mode")
        if deferred:
            # The pipeline fits these on its training split; see preprocessing/split_fill.py.
            fill_plan_out.nan_strategy = impute_strategy
            fill_plan_out.nan_columns = [c for c in impute_scope if c not in supplied]
        if isinstance(impute_strategy, (int, float)):
            for col in impute_scope:
                fill = supplied.get(col, impute_strategy)
                # Direct assignment, not fillna(inplace=True) on a column selection:
                # the latter is chained assignment and becomes a no-op under copy-on-write.
                df_clean[col] = df_clean[col].fillna(fill)
                if fill_values_out is not None:
                    fill_values_out[col] = float(fill)

    def _numeric_columns_for_zero_scope(frame):
        return [c for c in _numeric_columns_of_the_scope(frame) if c not in class_cols]

    def _numeric_columns_of_the_scope(frame):
        if drop_zero == "all":
            return list(frame.select_dtypes(include=[np.number]).columns)
        if drop_zero == "indicator":
            cols = [c for c in indicator_cols if c in frame.columns]
            return list(frame[cols].select_dtypes(include=[np.number]).columns) if cols else []
        if drop_zero == "target":
            if not target_cols:
                return []
            cols = [c for c in target_cols if c in frame.columns]
            return list(frame[cols].select_dtypes(include=[np.number]).columns) if cols else []
        if drop_zero == "indicatorAndTarget":
            cols = list(
                dict.fromkeys(
                    [c for c in indicator_cols if c in frame.columns] + [c for c in target_cols if c in frame.columns]
                )
            )
            return list(frame[cols].select_dtypes(include=[np.number]).columns) if cols else []
        return []

    # Zeros: either drop rows (legacy) or replace zeros in scoped numeric columns
    if zero_handle_norm == "none":
        pass
    elif zero_handle_norm == "drop":
        # A row goes when any scoped column is zero, which is what the option says ("Remove
        # rows with zeros in selected columns"). Only measured numbers count: False and the
        # category 0 of an encoded feature equal 0 in pandas and are not zeros of the data.
        zcols = _numeric_columns_for_zero_scope(df_clean)
        df_clean = df_clean[~df_clean[zcols].eq(0).any(axis=1)]

    # The statistic of each column, from the rows that are left and before zeros are replaced,
    # as FillPlan.fit computes it.
    if impute_strategy in ("mean", "median", "mode"):
        for col in impute_scope:
            if col in supplied:
                fill = supplied[col]
            elif deferred:
                continue
            elif impute_strategy == "mean":
                fill = df_clean[col].mean()
            elif impute_strategy == "median":
                fill = df_clean[col].median()
            else:
                modes = df_clean[col].dropna().mode()
                fill = modes.iloc[0] if len(modes) else float("nan")
            if pd.notna(fill):
                statistic_fills[col] = fill

    if zero_handle_norm not in ("none", "drop"):
        zcols = _numeric_columns_for_zero_scope(df_clean)
        zsupplied = dict(zero_fill_values or {})
        zdeferred = fill_plan_out is not None and zero_handle_norm in ("mean", "median")
        if zdeferred:
            fill_plan_out.zero_strategy = zero_handle_norm
            fill_plan_out.zero_columns = [
                c for c in zcols if c not in zsupplied and pd.api.types.is_numeric_dtype(df_clean[c])
            ]
        for col in zcols:
            if col not in df_clean.columns or not pd.api.types.is_numeric_dtype(df_clean[col]):
                continue
            mask = df_clean[col] == 0
            if not mask.any():
                continue
            non_zero = df_clean.loc[~mask, col]
            if col in zsupplied:
                repl = zsupplied[col]
            elif zdeferred:
                continue
            elif zero_handle_norm == "mean":
                repl = non_zero.mean()
            elif zero_handle_norm == "median":
                repl = non_zero.median()
            elif isinstance(zero_handle_norm, (int, float, np.floating, np.integer)):
                repl = float(zero_handle_norm)
            else:
                continue
            if pd.isna(repl):
                repl = 0.0
            df_clean[col] = number_column_that_takes(df_clean[col], repl)
            df_clean.loc[mask, col] = repl

    for col, fill in statistic_fills.items():
        df_clean[col] = df_clean[col].fillna(fill)
        if fill_values_out is not None:
            fill_values_out[col] = float(fill)

    # ---- Step 2: Replace values with 0 ----
    if zero_replace_values:
        df_clean.replace(zero_replace_values, 0, inplace=True)

    if zero_replace_patterns:
        for col in df_clean.columns:
            df_clean[col] = df_clean[col].apply(
                lambda x: 0 if any([pattern(x) for pattern in zero_replace_patterns]) else x
            )

    return df_clean


# A text value such as units "=1+1" is written as text, not as a formula.
_WORKBOOK_OPTIONS = {"nan_inf_to_errors": True, "strings_to_formulas": False}
XLSX_ERROR_LITERALS = {"#NUM!", "=#NUM!", "#DIV/0!", "=#DIV/0!"}

# The names that a workbook shows for the keys of the scores.
_SCORE_NAMES = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "F1",
    "f1-score": "F1",
    "support": "Support (rows)",
    "roc_auc": "ROC AUC",
    "average_precision": "Average precision",
    "ap": "Average precision",
    "r2": "R²",
    "rmse": "RMSE",
    "mae": "MAE",
}
_AVERAGES = ("macro", "micro", "weighted")


def _page_name(name) -> str:
    from python_scripts.model_registry import page_name

    return page_name(str(name))


def _score_name(key: str) -> str:
    """The name of a score key: "roc_auc_macro" is "ROC AUC (macro)". Another text stays as it is."""
    base, _, average = key.rpartition("_")
    if average in _AVERAGES and base in _SCORE_NAMES:
        return f"{_SCORE_NAMES[base]} ({average})"
    return _SCORE_NAMES.get(key, key)


def _class_score_name(key: str) -> str:
    """The name of a score of one class: "roc_auc_class_wet-2a" is "ROC AUC, wet-2a", with the class as written."""
    score, found, name = key.partition("_class_")
    return f"{_SCORE_NAMES.get(score, score)}, {name}" if found else _score_name(key)


def _report_row_name(key: str) -> str:
    """The name of an entry of the classification report: a class as written, or an average."""
    base, _, last = key.rpartition(" ")
    return f"{base} average" if last == "avg" and key in _REPORT_SUMMARY_KEYS else key


def _report_block_name(key: str) -> str:
    """The same name at the start of a block of the report, where an average has a capital letter."""
    name = _report_row_name(key)
    return name if name == key else name.capitalize()


def score_names(summary) -> dict[str, str]:
    """The name of each score of the cross-validation summary, for the page and the report."""
    return {str(row["Metric"]): _score_name(str(row["Metric"])) for row in summary or []}


def _score_table(summary) -> pd.DataFrame:
    """The cross-validation summary with the names of its scores."""
    table = pd.DataFrame(summary).copy()
    if "Metric" in table.columns:
        table["Metric"] = [_score_name(str(metric)) for metric in table["Metric"]]
    return table


def _fold_table(fold_df: pd.DataFrame) -> pd.DataFrame:
    """The scores of each fold with names for the columns."""
    names = {"fit_time": "Fit time (s)", "score_time": "Score time (s)"}
    for column in fold_df.columns:
        if str(column).startswith("test_"):
            key = str(column)[len("test_") :]
            names[column] = _score_name(key)
    return fold_df.rename(columns=names)


def _write_cv_and_selection(writer, cross_validation_summary, feature_selection_info) -> None:
    """The sheets for cross-validation and feature selection, for the workbook of either task."""
    # Add Cross Validation sheet if available
    if cross_validation_summary and len(cross_validation_summary) > 0:
        # The fold statistics get 6 decimal places, as the full float has no use in a table.
        cv_df = _score_table(cross_validation_summary).round(6)
        excel_table(cv_df).to_excel(writer, sheet_name="Cross Validation", index=False)

    # Add Feature Selection sheet if available
    if feature_selection_info:
        fs_data = {
            "Property": [
                "Method",
                "K requested",
                "Original features",
                "Selected features",
                "Selected feature names",
            ],
            "Value": [
                SELECTION.get(
                    str(feature_selection_info.get("method")), feature_selection_info.get("method", "not available")
                ),
                feature_selection_info.get("k_requested", "not available"),
                feature_selection_info.get("original_count", "not available"),
                feature_selection_info.get("selected_count", "not available"),
                ", ".join(feature_selection_info.get("selected_features", []))
                if feature_selection_info.get("selected_features")
                else "not available",
            ],
        }
        if feature_selection_info.get("k_requested") is None:  # Select From Model
            del fs_data["Property"][1], fs_data["Value"][1]
        if feature_selection_info.get("targets"):
            fs_data["Property"].insert(1, "Targets")
            fs_data["Value"].insert(1, feature_selection_info["targets"])
        fs_df = pd.DataFrame(fs_data)
        excel_table(fs_df).to_excel(writer, sheet_name="Feature Selection", index=False)


def write_to_excelRegression(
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
    cross_validation_summary=None,
    feature_selection_info=None,
    outlier_info=None,
):
    workbook = xlsxwriter.Workbook(str(VIS_DIR / "model_performance.xlsx"), _WORKBOOK_OPTIONS)
    worksheet = workbook.add_worksheet("Preprocessing")
    worksheet.write("A1", "Filename")
    worksheet.write("B1", data["filename"])
    worksheet.write("A2", "Features")
    indicator_list = indicator_names.tolist() if hasattr(indicator_names, "tolist") else list(indicator_names)
    worksheet.write("B2", ", ".join(str(i) for i in indicator_list))
    worksheet.write("A3", "Targets")
    predictor_list = predictor_names.tolist() if hasattr(predictor_names, "tolist") else list(predictor_names)
    worksheet.write("B3", ", ".join(str(p) for p in predictor_list))
    worksheet.write("A4", "Stratify Variable")
    worksheet.write("B4", stratify_name)
    worksheet.write("A5", "Scaling")
    worksheet.write("B5", SCALERS.get(str(scaler), scaler))
    worksheet.write("A6", "Seed")
    worksheet.write("B6", seed)

    worksheet.write("A7", "Training features (rows, columns)")
    worksheet.write("B7", str(shapes["X_train"]))
    worksheet.write("A8", "Test features (rows, columns)")
    worksheet.write("B8", str(shapes["X_test"]))
    worksheet.write("A9", "Training targets (rows, columns)")
    worksheet.write("B9", str(shapes["y_train"]))
    worksheet.write("A10", "Test targets (rows, columns)")
    worksheet.write("B10", str(shapes["y_test"]))
    worksheet.write("A11", "train_groups")
    # train_groups.to_frame()
    # with pd.ExcelWriter('static/performance.xlsx', engine='xlsxwriter') as writer:
    #     train_groups.to_excel(writer, sheet_name='quantileBins', startrow=11, index=True, header=True)

    worksheet2 = workbook.add_worksheet("Model Selection")
    worksheet2.write("A1", "Model")
    worksheet2.write("B1", _page_name(modelName))
    worksheet2.write("A2", "Hyperparameters")

    row = 3  # B2 means row 1 (0-indexed) and column 1 (also 0-indexed)
    col = 1  # Column B

    worksheet2.write(row - 1, col, "Parameter")  # Header
    worksheet2.write(row - 1, col + 1, "Value")  # Header

    for key, value in params.items():
        worksheet2.write(row, col, key)
        worksheet2.write(row, col + 1, str(value))  # Convert to string just in case
        row += 1

    worksheet3 = workbook.add_worksheet("Overall Performance")

    worksheet3.write(0, 0, "Units")
    worksheet3.write(0, 1, units)

    worksheet3.write("A2", "Training R²")
    worksheet3.write("B2", trainOverall["R²"])
    worksheet3.write("A3", "Test R²")
    worksheet3.write("B3", testOverall["R²"])

    worksheet3.write("A4", "Training RMSE")
    worksheet3.write("B4", trainOverall["RMSE"])
    worksheet3.write("A5", "Test RMSE")
    worksheet3.write("B5", testOverall["RMSE"])

    worksheet3.write("A6", "Training MAE")
    worksheet3.write("B6", trainOverall["MAE"])
    worksheet3.write("A7", "Test MAE")
    worksheet3.write("B7", testOverall["MAE"])

    # Add additional regression metrics if available
    row = 8
    if "Explained Variance" in trainOverall.index:
        worksheet3.write(f"A{row}", "Training Explained Variance")
        worksheet3.write(f"B{row}", trainOverall["Explained Variance"])
        row += 1
        worksheet3.write(f"A{row}", "Test Explained Variance")
        worksheet3.write(f"B{row}", testOverall["Explained Variance"])
        row += 1

    if "Median AE" in trainOverall.index:
        worksheet3.write(f"A{row}", "Training Median AE")
        worksheet3.write(f"B{row}", trainOverall["Median AE"])
        row += 1
        worksheet3.write(f"A{row}", "Test Median AE")
        worksheet3.write(f"B{row}", testOverall["Median AE"])
        row += 1

    if "Max Error" in trainOverall.index:
        worksheet3.write(f"A{row}", "Training Max Error")
        worksheet3.write(f"B{row}", trainOverall["Max Error"])
        row += 1
        worksheet3.write(f"A{row}", "Test Max Error")
        worksheet3.write(f"B{row}", testOverall["Max Error"])
        row += 1

    if "MAPE" in trainOverall.index:
        worksheet3.write(f"A{row}", "Training MAPE")
        worksheet3.write(f"B{row}", trainOverall["MAPE"])
        row += 1
        worksheet3.write(f"A{row}", "Test MAPE")
        worksheet3.write(f"B{row}", testOverall["MAPE"])

    workbook.close()
    file_path = VIS_DIR / "model_performance.xlsx"

    with pd.ExcelWriter(file_path, mode="a", engine="openpyxl", if_sheet_exists="replace") as writer:
        excel_table(train_results).to_excel(writer, sheet_name="Train Results", index=False)
        excel_table(test_results).to_excel(writer, sheet_name="Test Results", index=False)

        if isinstance(quantileBin_results, pd.DataFrame):
            logger.debug(f"Quantile bin results:\n{quantileBin_results}")
            quantileBin_results = quantileBin_results.rename(columns={"quantile": "Quantile bin", "n": "Rows"})
            excel_table(quantileBin_results).to_excel(writer, sheet_name="Quantile Bin Results", index=False)

        _write_cv_and_selection(writer, cross_validation_summary, feature_selection_info)

        # Add Outlier Handling sheet if available
        if outlier_info:
            oi_data = {
                "Property": ["Method", "Action", "Outliers detected", "Original samples", "Remaining samples"],
                "Value": [
                    OUTLIERS.get(str(outlier_info.get("method")), outlier_info.get("method", "not available")),
                    outlier_info.get("action", "not available"),
                    outlier_info.get("n_outliers", 0),
                    outlier_info.get("original_samples", "not available"),
                    outlier_info.get("remaining_samples", "not available"),
                ],
            }
            oi_df = pd.DataFrame(oi_data)
            excel_table(oi_df).to_excel(writer, sheet_name="Outlier Handling", index=False)
            # If any training rows were removed as outliers, list their indices on a separate sheet
            removed = outlier_info.get("removed_row_indices")
            if removed and isinstance(removed, list) and len(removed) > 0:
                removed_df = pd.DataFrame({"Removed row (first row is 0)": removed})
                excel_table(removed_df).to_excel(writer, sheet_name="Outlier Samples Removed", index=False)


# Backward compatibility: base name no longer assumed to mean regression
write_to_excel = write_to_excelRegression


_REPORT_SUMMARY_KEYS = {"accuracy", "macro avg", "weighted avg", "micro avg", "samples avg"}


def _class_labels(report, cm):
    """Class names for the rows and columns of the confusion matrix, read from the
    classification report; numbers when the report does not name every class."""
    n = cm.shape[0]
    if isinstance(report, dict):
        labels = [str(k) for k in report if k not in _REPORT_SUMMARY_KEYS]
        if len(labels) == n:
            return labels
    return [str(i) for i in range(n)]


def write_to_excelClassifier(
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
    additional_metrics=None,
    outlier_info=None,
    cross_validation_summary=None,
    feature_selection_info=None,
):
    """
    Write classification results and metrics to Excel.

    Args:
        additional_metrics: Dictionary with additional metrics like ROC AUC, Average Precision, etc.
                          from calculate_classification_metrics()
        outlier_info: Optional dict with method, action, n_outliers, original_samples, remaining_samples,
                      and optionally removed_row_indices (list of training row indices removed as outliers).
        cross_validation_summary: Optional list of rows with Metric, Mean and Std.
        feature_selection_info: Optional dict with the method and the selected features.
    """
    workbook = xlsxwriter.Workbook(str(VIS_DIR / "model_performance.xlsx"), _WORKBOOK_OPTIONS)
    worksheet = workbook.add_worksheet("Preprocessing")
    worksheet.write("A1", "Filename")
    worksheet.write("B1", data["filename"])
    worksheet.write("A2", "Features")
    indicator_list = indicator_names.tolist() if hasattr(indicator_names, "tolist") else list(indicator_names)
    worksheet.write("B2", ", ".join(str(i) for i in indicator_list))
    worksheet.write("A3", "Targets")
    predictor_list = predictor_names.tolist() if hasattr(predictor_names, "tolist") else list(predictor_names)
    worksheet.write("B3", ", ".join(str(p) for p in predictor_list))
    worksheet.write("A4", "Stratify Variable")
    worksheet.write("B4", stratify_name)
    worksheet.write("A5", "Scaling")
    worksheet.write("B5", SCALERS.get(str(scaler), scaler))
    worksheet.write("A6", "Seed")
    worksheet.write("B6", seed)

    worksheet2 = workbook.add_worksheet("Model Selection")
    worksheet2.write("A1", "Model")
    worksheet2.write("B1", _page_name(modelName))
    worksheet2.write("A2", "Hyperparameters")

    row = 3
    col = 1

    worksheet2.write(row - 1, col, "Parameter")
    worksheet2.write(row - 1, col + 1, "Value")

    for key, value in params.items():
        worksheet2.write(row, col, key)
        worksheet2.write(row, col + 1, str(value))
        row += 1

    worksheet3 = workbook.add_worksheet("Overall Performance")
    worksheet3.write(0, 0, "Units")
    worksheet3.write(0, 1, units)

    row = 1
    col = 0
    logger.debug("Writing classification results to Excel")
    for key, value in report.items():
        worksheet3.write(row, col, _score_name(key) if key == "accuracy" else _report_block_name(key))
        if key == "accuracy":
            worksheet3.write(row, col + 1, value)
        else:
            for key2, value2 in value.items():
                worksheet3.write(row, col + 1, _score_name(key2))
                worksheet3.write(row, col + 2, value2)
                row += 1
        row += 1

    # Add confusion matrix, labeled by class. The classification report lists the
    # classes in the order confusion_matrix uses (sorted labels), so its keys name
    # the rows and columns. Rows are true classes, columns are predicted classes.
    class_labels = _class_labels(report, cm)
    col = 1
    worksheet3.write(row, 0, "Confusion matrix (rows true, columns predicted)")
    for j, label in enumerate(class_labels):
        worksheet3.write(row, col + j + 1, label)
    for i in range(cm.shape[0]):
        worksheet3.write(row + i + 1, col, class_labels[i])
        for j in range(cm.shape[1]):
            worksheet3.write(row + i + 1, col + j + 1, cm[i, j])

    row += cm.shape[0] + 2

    # Add additional metrics if provided
    if additional_metrics:
        worksheet3.write(row, 0, "Additional metrics")
        row += 1

        # Basic metrics
        if "accuracy" in additional_metrics:
            worksheet3.write(row, 0, "Accuracy")
            worksheet3.write(row, 1, additional_metrics["accuracy"])
            row += 1

        # Precision, Recall, F1 (macro, micro, weighted)
        for metric_type in ["precision", "recall", "f1"]:
            for avg_type in ["macro", "micro", "weighted"]:
                key = f"{metric_type}_{avg_type}"
                if key in additional_metrics:
                    worksheet3.write(row, 0, f"{metric_type.capitalize()} ({avg_type})")
                    worksheet3.write(row, 1, additional_metrics[key])
                    row += 1

        # ROC AUC
        if "roc_auc" in additional_metrics:
            worksheet3.write(row, 0, "ROC AUC")
            worksheet3.write(row, 1, additional_metrics["roc_auc"])
            row += 1
        for avg_type in ["macro", "micro", "weighted"]:
            key = f"roc_auc_{avg_type}"
            if key in additional_metrics:
                worksheet3.write(row, 0, f"ROC AUC ({avg_type})")
                worksheet3.write(row, 1, additional_metrics[key])
                row += 1

        # Average Precision
        if "average_precision" in additional_metrics:
            worksheet3.write(row, 0, "Average precision")
            worksheet3.write(row, 1, additional_metrics["average_precision"])
            row += 1
        for avg_type in ["macro", "micro", "weighted"]:
            key = f"average_precision_{avg_type}"
            if key in additional_metrics:
                worksheet3.write(row, 0, f"Average precision ({avg_type})")
                worksheet3.write(row, 1, additional_metrics[key])
                row += 1

    workbook.close()
    file_path = VIS_DIR / "model_performance.xlsx"

    # Use openpyxl to add additional sheets with detailed metrics
    with pd.ExcelWriter(file_path, mode="a", engine="openpyxl", if_sheet_exists="replace") as writer:
        # Classification Report as DataFrame
        if isinstance(report, dict):
            report_data = []
            for key, value in report.items():
                if key == "accuracy":
                    report_data.append({"Metric": "Accuracy", "Value": value})
                else:
                    for key2, value2 in value.items():
                        report_data.append({"Metric": f"{_score_name(key2)}, {_report_row_name(key)}", "Value": value2})
            if report_data:
                report_df = pd.DataFrame(report_data)
                excel_table(report_df).to_excel(writer, sheet_name="Classification Report", index=False)

        # Confusion Matrix as DataFrame
        cm_df = pd.DataFrame(
            cm,
            index=pd.Index(class_labels, name="True class"),
            columns=[f"Predicted {label}" for label in class_labels],
        )
        excel_table(cm_df).to_excel(writer, sheet_name="Confusion Matrix", index=True)

        # Additional Metrics as DataFrame
        if additional_metrics:
            metrics_data = []
            # Basic metrics
            for key in [
                "accuracy",
                "precision_macro",
                "precision_micro",
                "precision_weighted",
                "recall_macro",
                "recall_micro",
                "recall_weighted",
                "f1_macro",
                "f1_micro",
                "f1_weighted",
            ]:
                if key in additional_metrics:
                    metrics_data.append({"Metric": _score_name(key), "Value": additional_metrics[key]})

            # ROC AUC metrics
            for key in ["roc_auc", "roc_auc_macro", "roc_auc_micro", "roc_auc_weighted"]:
                if key in additional_metrics:
                    metrics_data.append({"Metric": _score_name(key), "Value": additional_metrics[key]})

            # Average Precision metrics
            for key in [
                "average_precision",
                "average_precision_macro",
                "average_precision_micro",
                "average_precision_weighted",
            ]:
                if key in additional_metrics:
                    metrics_data.append({"Metric": _score_name(key), "Value": additional_metrics[key]})

            if metrics_data:
                metrics_df = pd.DataFrame(metrics_data)
                excel_table(metrics_df).to_excel(writer, sheet_name="Additional Metrics", index=False)

            # Per-class metrics
            if "per_class" in additional_metrics:
                per_class_data = []
                for key, value in additional_metrics["per_class"].items():
                    per_class_data.append({"Metric": _class_score_name(key), "Value": value})
                if per_class_data:
                    per_class_df = pd.DataFrame(per_class_data)
                    excel_table(per_class_df).to_excel(writer, sheet_name="Per-Class Metrics", index=False)

            if "per_class_roc_auc" in additional_metrics:
                roc_auc_data = []
                for key, value in additional_metrics["per_class_roc_auc"].items():
                    roc_auc_data.append({"Metric": _class_score_name(key), "Value": value})
                if roc_auc_data:
                    roc_auc_df = pd.DataFrame(roc_auc_data)
                    excel_table(roc_auc_df).to_excel(writer, sheet_name="Per-Class ROC AUC", index=False)

            if "per_class_ap" in additional_metrics:
                ap_data = []
                for key, value in additional_metrics["per_class_ap"].items():
                    ap_data.append({"Metric": _class_score_name(key), "Value": value})
                if ap_data:
                    ap_df = pd.DataFrame(ap_data)
                    excel_table(ap_df).to_excel(writer, sheet_name="Per-Class Average Precision", index=False)

        _write_cv_and_selection(writer, cross_validation_summary, feature_selection_info)

        # Outlier Handling sheet (same as regression)
        if outlier_info:
            oi_data = {
                "Property": ["Method", "Action", "Outliers detected", "Original samples", "Remaining samples"],
                "Value": [
                    OUTLIERS.get(str(outlier_info.get("method")), outlier_info.get("method", "not available")),
                    outlier_info.get("action", "not available"),
                    outlier_info.get("n_outliers", 0),
                    outlier_info.get("original_samples", "not available"),
                    outlier_info.get("remaining_samples", "not available"),
                ],
            }
            oi_df = pd.DataFrame(oi_data)
            excel_table(oi_df).to_excel(writer, sheet_name="Outlier Handling", index=False)
            removed = outlier_info.get("removed_row_indices")
            if removed and isinstance(removed, list) and len(removed) > 0:
                removed_df = pd.DataFrame({"Removed row (first row is 0)": removed})
                excel_table(removed_df).to_excel(writer, sheet_name="Outlier Samples Removed", index=False)


XLSX_MIN_WIDTH = MIN_WIDTH
XLSX_MAX_WIDTH = MAX_WIDTH


def fit_xlsx_column_widths(file_path, preprocessing_rows=None, about=None, digits=None) -> None:
    """Give a workbook of a run the look of all workbooks, with columns as wide as their longest cell.

    preprocessing_rows is a list of (label, value) pairs added below the last row
    of the Preprocessing sheet, for settings the sheet writers do not know. about is the list of facts for the
    first sheet, About This File (table_facts in reporting/workbook_style.py). digits is the number of decimal places
    of the scores on the page, and without it the scores keep the General format.

    A workbook opens with the default width of about 8 characters, which cuts a
    label such as "Precision (macro)". The width is the longest text in the
    column plus 2, between XLSX_MIN_WIDTH and XLSX_MAX_WIDTH characters. A failure
    is logged and the workbook is left as written.
    """
    try:
        from openpyxl import load_workbook

        workbook = load_workbook(file_path)
        if "Preprocessing" in workbook.sheetnames:
            sheet = workbook["Preprocessing"]
            # The writers leave two labels with no value. The sheet states "None" for
            # the stratify column and has no train_groups row.
            for row in range(sheet.max_row, 0, -1):
                label, value = sheet.cell(row, 1).value, sheet.cell(row, 2).value
                if label == "train_groups" and value is None:
                    sheet.delete_rows(row)
                elif label == "Stratify Variable" and value is None:
                    sheet.cell(row, 2).value = "None"
            for label, value in preprocessing_rows or []:
                sheet.append([label, _NOT_IN_EXCEL.sub("\ufffd", value) if isinstance(value, str) else value])
        for sheet in workbook.worksheets:
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.value is None:
                        continue
                    if cell.data_type == "e" or cell.value in XLSX_ERROR_LITERALS:
                        # A metric with no value, such as R² on one test row, is written by
                        # xlsxwriter as an Excel error. The cell states the reason in words.
                        cell.value = "not available"
                        cell.data_type = "s"
                    if cell.column == 1 and isinstance(cell.value, str) and cell.value.endswith(":"):
                        # A label is a name, not the start of a sentence.
                        cell.value = cell.value.rstrip(": ")
        if digits is not None:
            score_formats(workbook, digits)
        add_about_sheet(workbook, about)
        style_workbook(workbook, SETTINGS_SHEETS)
        workbook.save(file_path)
    except Exception as e:
        logger.warning("Workbook format not set in %s: %s", file_path, e)


def _xlsx_safe_metric(value):
    """xlsxwriter with nan_inf_to_errors can raise on NaN/Inf; use a safe cell value."""
    try:
        if value is None:
            return "not available"
        fv = float(value)
        if fv != fv or fv in (float("inf"), float("-inf")):  # NaN or inf
            return "not available"
        return fv
    except (TypeError, ValueError):
        return value


def write_to_excelCluster(
    data,
    indicator_names,
    stratify_name,
    scaler,
    seed,
    modelName,
    params,
    units,
    train_silhouette,
    train_calinski_harabasz,
    train_davies_bouldin,
    test_silhouette,
    test_calinski_harabasz,
    test_davies_bouldin,
    best_k,
    centers,
    silhouette_grid,
):

    logger.debug(f"Cluster centers:\n{centers}")
    logger.debug(f"Silhouette grid:\n{silhouette_grid}")
    workbook = xlsxwriter.Workbook(str(VIS_DIR / "model_performance.xlsx"), _WORKBOOK_OPTIONS)
    worksheet = workbook.add_worksheet("Preprocessing")
    worksheet.write("A1", "Filename")
    worksheet.write("B1", data["filename"])
    worksheet.write("A2", "Features")
    indicator_list = indicator_names.tolist() if hasattr(indicator_names, "tolist") else list(indicator_names)
    worksheet.write("B2", ", ".join(str(i) for i in indicator_list))
    worksheet.write("A3", "Stratify Variable")
    worksheet.write("B3", stratify_name)
    worksheet.write("A4", "Scaling")
    worksheet.write("B4", SCALERS.get(str(scaler), scaler))
    worksheet.write("A5", "Seed")
    worksheet.write("B5", seed)

    worksheet2 = workbook.add_worksheet("Model Selection")
    worksheet2.write("A1", "Model")
    worksheet2.write("B1", _page_name(modelName))
    worksheet2.write("A2", "Hyperparameters")

    row = 3  # B2 means row 1 (0-indexed) and column 1 (also 0-indexed)
    col = 1  # Column B

    worksheet2.write(row - 1, col, "Parameter")  # Header
    worksheet2.write(row - 1, col + 1, "Value")  # Header

    for key, value in params.items():
        worksheet2.write(row, col, key)
        worksheet2.write(row, col + 1, str(value))  # Convert to string just in case
        row += 1

    worksheet3 = workbook.add_worksheet("Overall Performance")
    worksheet3.write(0, 0, "Units")
    worksheet3.write(0, 1, units)

    worksheet3.write("A2", "Training silhouette")
    worksheet3.write("B2", _xlsx_safe_metric(train_silhouette))
    worksheet3.write("A3", "Training Calinski-Harabasz")
    worksheet3.write("B3", _xlsx_safe_metric(train_calinski_harabasz))
    worksheet3.write("A4", "Training Davies-Bouldin")
    worksheet3.write("B4", _xlsx_safe_metric(train_davies_bouldin))

    worksheet3.write("A5", "Test silhouette")
    worksheet3.write("B5", _xlsx_safe_metric(test_silhouette))
    worksheet3.write("A6", "Test Calinski-Harabasz")
    worksheet3.write("B6", _xlsx_safe_metric(test_calinski_harabasz))
    worksheet3.write("A7", "Test Davies-Bouldin")
    worksheet3.write("B7", _xlsx_safe_metric(test_davies_bouldin))

    worksheet3.write("A8", "Best K")
    worksheet3.write("B8", int(best_k) if best_k is not None else "not available")

    centersrow = 8
    centerscol = 1
    worksheet3.write("A9", "Cluster centers")
    if centers is not None and hasattr(centers, "shape"):
        for i in range(centers.shape[0]):
            for j in range(centers.shape[1]):
                worksheet3.write(centersrow + i, centerscol + j, _xlsx_safe_metric(centers[i, j]))
        gridrow = centersrow + i + 1
    else:
        worksheet3.write(centersrow, centerscol, "not available")
        gridrow = centersrow + 1

    gridcol = 1
    worksheet3.write(gridrow, 0, "Silhouette for each K")
    gridrow += 1
    for key, value in silhouette_grid.items():
        worksheet3.write(gridrow, gridcol, key)
        worksheet3.write(gridrow, gridcol + 1, _xlsx_safe_metric(value))
        gridrow += 1

    workbook.close()
    VIS_DIR / "model_performance.xlsx"


def _build_cv_summary(results: dict, scoring: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize cross_validate output.

    scoring maps the display name used as the cross_validate key to the sklearn
    scorer string. sklearn returns error metrics negated under a neg_ scorer, and
    the display name hides that prefix, so the scorer string decides the sign.
    """
    fold_df = pd.DataFrame(results)
    summary_rows = []
    scoring = scoring or {}
    # A fold whose fit failed has no score at all. A fold that did fit can still lack one score.
    # The usual case is R², which needs two test rows.
    missing = {key: np.isnan(np.array(v, dtype=float)) for key, v in results.items() if key.startswith("test_")}
    no_fit = np.logical_and.reduce(list(missing.values())) if missing else np.zeros(0, dtype=bool)
    failed_folds = int(no_fit.sum())
    for key, values in results.items():
        if not key.startswith("test_"):
            continue
        metric_name = key.replace("test_", "")
        metric_values = np.array(values, dtype=float)
        scorer = scoring.get(metric_name, metric_name)
        # A neg_ scorer returns negated error; flip it back for display, in both tables.
        if isinstance(scorer, str) and scorer.startswith("neg_"):
            metric_values = -metric_values
            fold_df[key] = metric_values
        if metric_name.startswith("neg_"):
            metric_name = metric_name.replace("neg_", "")
            metric_values = -metric_values
        summary_rows.append(
            {
                "Metric": metric_name,
                # A fold whose fit failed has no score (scikit-learn records NaN). The mean and
                # Std are of the folds that fit, and a row of the summary states the count.
                "Mean": float(np.nanmean(metric_values)),
                "Std": float(np.nanstd(metric_values)),
            }
        )
    if failed_folds:
        logger.warning("Cross-validation: %d of %d folds did not fit.", failed_folds, len(fold_df))
        summary_rows.append(
            {
                "Metric": f"Folds without a fit, left out of Mean and Std (of {len(fold_df)} folds)",
                "Mean": failed_folds,
                "Std": "",
            }
        )
    for key, blank in missing.items():
        without = int((blank & ~no_fit).sum())
        if without:
            name = _score_name(key.removeprefix("test_").removeprefix("neg_"))
            reason = ", which needs two or more test rows" if name == "R²" else ""
            summary_rows.append(
                {
                    "Metric": f"Folds without {name}{reason}, left out of its Mean and Std (of {len(fold_df)} folds)",
                    "Mean": without,
                    "Std": "",
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    return summary_df, fold_df


def write_cross_validation_results(
    summary_df: pd.DataFrame, fold_df: pd.DataFrame, cv_type: str, cv_folds: int
) -> Path:
    file_path = VIS_DIR / "cross_validation.xlsx"
    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        excel_table(_score_table(summary_df)).to_excel(writer, sheet_name="Summary", index=False)
        excel_table(_fold_table(fold_df)).to_excel(writer, sheet_name="Fold Scores", index=False)
        meta_df = pd.DataFrame([{"Cross-validation type": CROSS_VALIDATION.get(cv_type, cv_type), "Folds": cv_folds}])
        excel_table(meta_df).to_excel(writer, sheet_name="Settings", index=False)
    fit_xlsx_column_widths(file_path)
    return file_path


def columns_of_the_model(features: pd.DataFrame, useTransformer: str, transformer_cols) -> tuple[list, list]:
    """The numeric and the encoded feature columns, which are the ones that a run reads.

    A text column that is not encoded is in neither list, so its blanks remove no row.
    """
    encoded = []
    if useTransformer == "Yes" and transformer_cols is not None:
        encoded = [c for c in transformer_cols if c in features.columns]
    return [c for c in features.select_dtypes(include=np.number).columns if c not in encoded], encoded


def cross_validation_pipeline(
    X_raw: pd.DataFrame,
    model,
    scaler: str,
    useTransformer: str,
    transformer_cols,
    problem_type: str,
    y_scaler_type: str = "none",
    fill_plan=None,
) -> Pipeline:
    """An unfitted pipeline with the choices of the run: text columns, fill, scaler, model, target transform.

    Cross-validation and the learning curve fit this pipeline inside each fold, so
    the fill and the scaler are fitted on the training part of the fold alone.
    """
    numeric_cols, categorical_cols = columns_of_the_model(X_raw, useTransformer, transformer_cols)

    preprocessor = make_preprocessor(numeric_cols=numeric_cols, categorical_cols=categorical_cols, cat_mode="onehot")
    steps = [*fold_fill_steps(fill_plan, X_raw.columns), ("preprocess", preprocessor)]
    scaler_obj = _get_scaler(scaler)
    if scaler_obj is not None:
        steps.append(("scaler", scaler_obj))

    estimator = clone(model)
    # Every regression run gets the target transform of the run, with one target or several.
    if problem_type == "regression" and y_scaler_type and y_scaler_type.lower() != "none":
        y_scaler = _get_scaler(y_scaler_type)
        if y_scaler is not None:
            estimator = TransformedTargetRegressor(regressor=estimator, transformer=y_scaler)

    steps.append(("model", estimator))
    return Pipeline(steps)


def run_cross_validation(
    df: pd.DataFrame,
    indicator_names,
    predictor_names,
    model,
    scaler: str,
    cv_type: str,
    cv_folds: int,
    useTransformer: str,
    transformer_cols,
    seed: int,
    problem_type: str,
    y_scaler_type: str = "none",
    fill_plan=None,
    split_plan=None,
):
    """Cross-validate the model on the frame the run used, with the run's own choices.

    fill_plan: the run's FillPlan; the fills of blanks and the values that replace
    zeros are fitted inside each fold, so the folds see the same treatment the holdout
    did and an estimator that refuses NaN does not fail after the model trained.
    Rows with a blank target are dropped, as the pipeline drops them.
    split_plan: the run's SplitPlan; a grouped run uses GroupKFold on its column
    and a time-ordered run uses TimeSeriesSplit in that column's order, so the
    folds answer the same question the holdout did (review of 2026-09-24: a
    grouped holdout of R2 -2.2 came with a shuffled-KFold CV of 0.95).
    """
    if cv_type == "None" or cv_folds is None:
        return None, None

    if problem_type not in {"regression", "classification"}:
        return None, None

    frame = df
    plan_column = getattr(split_plan, "column", None) if split_plan is not None and not split_plan.is_random() else None
    keep = list(dict.fromkeys(list(indicator_names) + list(predictor_names) + ([plan_column] if plan_column else [])))
    frame = frame[keep].copy()
    frame = frame.dropna(subset=list(predictor_names))
    numeric, encoded = columns_of_the_model(frame[list(indicator_names)], useTransformer, transformer_cols)
    frame = frame.dropna(subset=unfilled_columns(fill_plan, numeric + encoded))
    frame = with_target_zeros_replaced(fill_plan, frame, predictor_names)
    if plan_column and getattr(split_plan, "method", "") == "time":
        # The same keys as the holdout: dates as dates and numbers as numbers, so
        # the text "10" follows "2" and the folds match the chronology of the split.
        from python_scripts.preprocessing.splitting import _order_keys

        frame = frame.dropna(subset=[plan_column])
        frame = frame.iloc[np.argsort(_order_keys(frame[plan_column], plan_column), kind="stable")]
    X_raw = frame[indicator_names].copy()
    y_raw = frame[predictor_names].copy()

    if problem_type == "classification" and y_raw.shape[1] != 1:
        return None, None

    pipeline = cross_validation_pipeline(
        X_raw, model, scaler, useTransformer, transformer_cols, problem_type, y_scaler_type, fill_plan
    )

    folds = cv_folds if cv_folds and cv_folds >= 2 else 5
    groups = None
    if plan_column and getattr(split_plan, "method", "") == "group":
        from sklearn.model_selection import GroupKFold

        groups = frame[plan_column].astype(str).to_numpy()
        folds = min(folds, len(pd.unique(groups)))
        cv = GroupKFold(n_splits=max(folds, 2))
    elif plan_column and getattr(split_plan, "method", "") == "time":
        from sklearn.model_selection import TimeSeriesSplit

        cv = TimeSeriesSplit(n_splits=folds)
    elif cv_type == "StratifiedKFold" and problem_type == "classification":
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    elif cv_type == "RepeatedKFold":
        cv = RepeatedKFold(n_splits=folds, n_repeats=2, random_state=seed)
    elif cv_type == "RepeatedStratifiedKFold" and problem_type == "classification":
        cv = RepeatedStratifiedKFold(n_splits=folds, n_repeats=2, random_state=seed)
    elif cv_type == "ShuffleSplit":
        cv = ShuffleSplit(n_splits=folds, test_size=0.2, random_state=seed)
    elif cv_type == "StratifiedShuffleSplit" and problem_type == "classification":
        cv = StratifiedShuffleSplit(n_splits=folds, test_size=0.2, random_state=seed)
    else:
        cv = KFold(n_splits=folds, shuffle=True, random_state=seed)

    if problem_type == "classification":
        scoring = {
            "accuracy": "accuracy",
            "precision_weighted": "precision_weighted",
            "recall_weighted": "recall_weighted",
            "f1_weighted": "f1_weighted",
        }
    else:
        scoring = {
            "r2": "r2",
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
        }

    # Every target is scored: a multi-target run is averaged over its targets
    # (sklearn's uniform average), not read from the first one alone.
    y_values = y_raw.iloc[:, 0] if isinstance(y_raw, pd.DataFrame) and y_raw.shape[1] == 1 else y_raw
    if problem_type == "classification":
        y_values = class_target(y_values)
    from python_scripts.preprocessing.hyperparameter_search import (
        chooses_settings_on_folds,
        cross_validate_groups,
        with_enough_rows_in_each_search,
        with_time_ordered_penalty_search,
    )

    if groups is None:
        pipeline = with_enough_rows_in_each_search(pipeline, min(len(train) for train, _ in cv.split(X_raw, y_values)))
    if plan_column and getattr(split_plan, "method", "") == "time":
        smallest = min(len(train) for train, _ in cv.split(X_raw))
        pipeline = with_time_ordered_penalty_search(pipeline, smallest)
    if groups is not None and chooses_settings_on_folds(pipeline):
        outer_folds = list(cv.split(X_raw, y_values, groups))
        results = cross_validate_groups(pipeline, X_raw, y_values, groups, outer_folds, scoring, seed=seed)
    else:
        results = cross_validate(pipeline, X_raw, y_values, scoring=scoring, cv=cv, groups=groups)
    summary_df, fold_df = _build_cv_summary(results, scoring)
    file_path = write_cross_validation_results(summary_df, fold_df, cv_type, folds)
    # Return both file path and summary data for frontend display
    return file_path, summary_df


# A tab or a carriage return before the sign is skipped by some spreadsheet programs.
_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")


def _as_text_cell(value):
    """A leading apostrophe for a text cell that a spreadsheet program reads as a formula."""
    if not isinstance(value, str) or value[:1] not in _FORMULA_START:
        return value
    try:
        float(value)
    except ValueError:
        return "'" + value
    return value  # A signed number such as "-5" stays a number.


def text_cells_as_text(frame: pd.DataFrame) -> pd.DataFrame:
    """A copy of frame for export, in which no text cell or column name starts a formula.

    A spreadsheet program reads a cell that starts with = + - or @ as a formula. A
    file of new rows can contain such text, and the prediction export repeats the
    cells of that file. The apostrophe keeps the cell as text.
    """
    out = frame.copy()
    for name in out.columns:
        if out[name].dtype == object or pd.api.types.is_string_dtype(out[name]):
            out[name] = out[name].map(_as_text_cell)
    out.columns = [_as_text_cell(c) for c in out.columns]
    # A table of statistics has column names as its row labels, so those are checked too.
    if out.index.dtype == object or pd.api.types.is_string_dtype(out.index):
        out.index = [_as_text_cell(label) for label in out.index]
    return out


# Control characters that an Excel file cannot hold. openpyxl refuses a cell with one of them.
_NOT_IN_EXCEL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def excel_table(frame: pd.DataFrame) -> pd.DataFrame:
    """text_cells_as_text for an Excel file. The mark \ufffd stands for each control character."""

    def shown(value):
        return _NOT_IN_EXCEL.sub("\ufffd", value) if isinstance(value, str) else value

    out = text_cells_as_text(frame)
    for position, kind in enumerate(out.dtypes):
        if pd.api.types.is_object_dtype(kind) or pd.api.types.is_string_dtype(kind):
            out.isetitem(position, out.iloc[:, position].map(shown))
    out.columns = [shown(c) for c in out.columns]
    if out.index.dtype == object or pd.api.types.is_string_dtype(out.index):
        out.index = [shown(label) for label in out.index]
    return out


# Count of feature values that outlier capping changed in the last prediction call.
_LAST_CAPPED_CELLS: ContextVar = ContextVar("digiterra_last_capped_cells", default=0)


def set_last_capped_cells(count: int) -> None:
    _LAST_CAPPED_CELLS.set(int(count))


def get_last_capped_cells() -> int:
    return _LAST_CAPPED_CELLS.get()


def _model_for_inference_attrs(model):
    """Return the model that has _digiterra_* attributes (wrapper or best_estimator_)."""
    if hasattr(model, "best_estimator_"):
        inner = model.best_estimator_
        if (
            getattr(inner, "_digiterra_raw_features", None) is not None
            or getattr(inner, "_digiterra_preprocessor", None) is not None
        ):
            return inner
    return model


def _category_encoder(model_for_attrs):
    """(encoder, columns, group step) of the one-hot step of the run, or None."""
    preprocessor = getattr(model_for_attrs, "_digiterra_preprocessor", None)
    steps = getattr(preprocessor, "named_steps", None) or {}
    columns_step = steps.get("columns")
    for name, encoder, columns in getattr(columns_step, "transformers_", None) or []:
        if name == "cat" and hasattr(encoder, "categories_"):
            return encoder, [str(c) for c in columns], steps.get("group_map")
    return None


def encoded_categories(model) -> dict:
    """{feature column: categories of the training rows} for the columns the run encoded as categories."""
    found = _category_encoder(_model_for_inference_attrs(model))
    if found is None:
        return {}
    encoder, columns, _group = found
    return {column: list(levels) for column, levels in zip(columns, encoder.categories_, strict=False)}


def text_category_columns(model) -> set:
    """The feature columns that the run encoded as categories and whose categories are text.

    The encoder of such a column compares text, so a new row needs text in the column.
    A record of the column kinds can name the column a number column, because IDs such
    as 007 and 123 are read as numbers there. The encoder of the run has the last word.
    """
    try:
        encoded = encoded_categories(model)
    except Exception as e:
        logger.debug("Encoder of the run not read: %s", e)
        return set()
    return {
        str(column)
        for column, levels in encoded.items()
        if len(levels) and all(isinstance(level, str) for level in levels)
    }


def true_false_category_columns(model) -> set:
    """The encoded feature columns of True, False and blanks.

    The encoder keeps the values of such a column as objects, and scikit-learn cannot compare
    them with a column of numbers. A column without a blank has the type bool and needs no care.
    """
    try:
        encoder_and_columns = _category_encoder(_model_for_inference_attrs(model))
    except Exception as e:
        logger.debug("Encoder of the run not read: %s", e)
        return set()
    if encoder_and_columns is None:
        return set()
    encoder, columns, _group = encoder_and_columns
    found = set()
    for column, levels in zip(columns, encoder.categories_, strict=False):
        known = [level for level in levels if not pd.isna(level)]
        if levels.dtype == object and known and all(isinstance(level, (bool, np.bool_)) for level in known):
            found.add(str(column))
    return found


def unseen_category_columns(model, X_new_raw) -> list[str] | None:
    """Per row, the encoded columns whose value is a category that the training rows do not have.

    The encoder writes 0 in every indicator column of such a value, so the model reads
    the row as a row with none of the categories. The encoder of the run decides what
    is a known category. Returns None when the run encoded no column.
    """
    found = _category_encoder(_model_for_inference_attrs(model))
    if found is None or not len(X_new_raw):
        return None
    encoder, columns, group = found
    if any(c not in X_new_raw.columns for c in columns):
        return None
    frame = group.transform(X_new_raw) if group is not None else X_new_raw
    indicators = np.asarray(encoder.transform(frame[columns]))
    names = [[] for _ in range(len(frame))]
    start = 0
    for column, levels in zip(columns, encoder.categories_, strict=False):
        block = indicators[:, start : start + len(levels)]
        start += len(levels)
        for row in np.flatnonzero(block.sum(axis=1) == 0):
            names[row].append(column)
    return [", ".join(n) for n in names]


def no_predict_step_message(model) -> str | None:
    """The refusal for a cluster model that cannot assign new rows, or None."""
    if hasattr(model, "predict") and callable(getattr(model, "predict", None)):
        return None
    inner = _model_for_inference_attrs(model)
    if hasattr(inner, "predict") and callable(getattr(inner, "predict", None)):
        return None
    return (
        f"The {type(inner).__name__} cluster model has no prediction step, and new rows cannot be assigned "
        "to its clusters. Cluster models with a prediction step, such as KMeans and Gaussian Mixture, "
        "assign new rows."
    )


def prediction(
    df_clean,
    best_model,
    training_features,
    X_scaler,
    y_scaler,
    feature_order,
    target_names=None,
    applicability=None,
    conformal=None,
    model_type=None,
    save=True,
):
    """Predict the rows of df_clean and add the prediction columns to the frame.

    With save set to False no file is written and the frame is returned. The typed
    row of the Inference page is predicted this way.
    """
    logger.info("Starting prediction function")

    # Use the object that actually has inference attributes (e.g. best_estimator_ when model is GridSearchCV)
    model_for_attrs = _model_for_inference_attrs(best_model)

    # --- 1. Align raw features and replay train-time transformations ---
    raw_features = getattr(model_for_attrs, "_digiterra_raw_features", None) or feature_order
    missing_raw = sorted(set(raw_features) - set(df_clean.columns))
    if missing_raw:
        raise ValueError(f"Missing features in prediction file: {missing_raw}")

    X_new_raw = df_clean[raw_features].copy()

    preprocessor = getattr(model_for_attrs, "_digiterra_preprocessor", None)
    transformed_feature_names = getattr(model_for_attrs, "_digiterra_feature_names", None)
    model_feature_order = getattr(model_for_attrs, "_digiterra_model_features", None)

    unseen_names = None
    if preprocessor is not None:
        try:
            unseen_names = unseen_category_columns(best_model, X_new_raw)
        except Exception as e:
            logger.warning("Categories of the new rows not compared with the training rows: %s", e)
        X_transformed = preprocessor.transform(X_new_raw)
        X_new = pd.DataFrame(X_transformed, index=X_new_raw.index)
        if transformed_feature_names and len(transformed_feature_names) == X_new.shape[1]:
            X_new.columns = transformed_feature_names
    else:
        X_new = X_new_raw.copy()

    # --- 2. Scale, then subset ------------------------------------------------
    # Training order is scale -> feature selection, so the scaler was fit on the
    # full transformed frame. Subsetting to the selected columns first would hand
    # the scaler fewer columns than it was fit with.
    # feature_names_in_ is an ndarray; `arr or []` raises for more than one column.
    _names = getattr(X_scaler, "feature_names_in_", None)
    scaler_features = [str(n) for n in _names] if _names is not None and len(_names) > 0 else []
    if X_scaler is not None:
        if scaler_features:
            missing_for_scaler = sorted(set(scaler_features) - set(X_new.columns))
            if missing_for_scaler:
                raise ValueError(
                    f"Prediction preprocessing mismatch. Missing transformed features: {missing_for_scaler}"
                )
            X_scaled_full = pd.DataFrame(
                X_scaler.transform(X_new[scaler_features]),
                index=X_new.index,
                columns=scaler_features,
            )
        else:
            X_scaled_full = pd.DataFrame(X_scaler.transform(X_new), index=X_new.index, columns=X_new.columns)
    else:
        X_scaled_full = X_new

    # Outlier capping of the training run: the new rows are clipped to the same bounds,
    # so the model reads values in the range the test scores describe.
    # The novelty record was fitted before capping, so the applicability columns
    # are scored on the frame as uploaded, not on the capped frame.
    X_scaled_uncapped = X_scaled_full
    cap_bounds = getattr(model_for_attrs, "_digiterra_cap_bounds", None)
    capped_cells = 0
    capped_names = None
    if cap_bounds and isinstance(X_scaled_full, pd.DataFrame):
        from python_scripts.preprocessing.outlier_handling import apply_cap_bounds

        X_scaled_full, capped_cells = apply_cap_bounds(X_scaled_full, cap_bounds)
        if capped_cells:
            logger.info("Outlier capping changed %d feature values in the new rows.", capped_cells)
        # The names of the feature columns whose value the capping limited, per row.
        before, after = X_scaled_uncapped, X_scaled_full
        differs = (after != before) & before.notna()
        capped_names = [", ".join(str(c) for c in differs.columns[row]) for row in differs.to_numpy()]
    set_last_capped_cells(capped_cells)

    if model_feature_order:
        missing_model_features = sorted(set(model_feature_order) - set(X_scaled_full.columns))
        if missing_model_features:
            raise ValueError(
                f"Prediction preprocessing mismatch. Missing transformed features: {missing_model_features}"
            )
        X_new_frame = X_scaled_full[model_feature_order]
    elif feature_order and set(feature_order).issubset(set(X_scaled_full.columns)):
        X_new_frame = X_scaled_full[feature_order]
    else:
        X_new_frame = X_scaled_full
    # A model fitted on a frame keeps feature_names_in_; handing it the frame with
    # those names avoids the "X does not have valid feature names" warning and lets
    # scikit-learn check the order. A model fitted on an array gets an array.
    _fitted_names = getattr(getattr(best_model, "best_estimator_", best_model), "feature_names_in_", None)
    if _fitted_names is not None and list(map(str, _fitted_names)) == [str(c) for c in X_new_frame.columns]:
        X_new_scaled = X_new_frame
    else:
        X_new_scaled = X_new_frame.values

    # --- 3. Predict ---
    y_pred = best_model.predict(X_new_scaled)

    # --- 4. Map ordinal class indices back to labels (classification with pre-made bins) ---
    int_to_label = getattr(model_for_attrs, "_digiterra_int_to_label", None)
    if int_to_label is not None:
        y_pred = np.asarray(y_pred)
        flat = y_pred.ravel()
        try:
            mapped = np.array([int_to_label[int(i)] for i in flat])
        except (KeyError, TypeError, ValueError):
            mapped = flat
        y_pred = mapped.reshape(y_pred.shape)

    # --- 5. Ensure 2D shape for inverse_transform ---
    y_pred = np.asarray(y_pred)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    # --- 6. Inverse-transform only for regression targets ---
    # Cluster labels and encoded class indices are integers too, so a numeric dtype
    # is not enough to identify a scaled regression target. The training run records
    # its problem type on the model; anything else leaves the prediction alone.
    problem_type = getattr(model_for_attrs, "_digiterra_problem_type", None)
    # A model read from a bundle can lack the mark of the training run. A Birch model is
    # stored as its prediction state, and its column was named Predicted_Target.
    if problem_type is None and model_type in ("regression", "classification", "cluster"):
        problem_type = model_type
    if y_scaler is not None and problem_type in (None, "regression") and int_to_label is None:
        if np.issubdtype(y_pred.dtype, np.floating) or np.issubdtype(y_pred.dtype, np.integer):
            y_pred = y_scaler.inverse_transform(y_pred)

    # --- 7. Handle single vs multiple targets ---
    num_targets = y_pred.shape[1] if y_pred.ndim > 1 else 1

    if num_targets > 1:
        # Multiple targets: create a column for each target
        if target_names is None:
            target_names = [f"Target_{i + 1}" for i in range(num_targets)]
        elif len(target_names) != num_targets:
            # Fallback if target_names count doesn't match
            target_names = [f"Target_{i + 1}" for i in range(num_targets)]

        for i, target_name in enumerate(target_names):
            pred_col = f"Predicted_{target_name}"
            df_clean[pred_col] = y_pred[:, i]
    else:
        # One target: the column has the name of the target, as the columns of a
        # run with several targets do. A cluster model has no target, so its column
        # is Predicted_Cluster. Predicted_Target is the name when no name is known.
        y_pred_flat = y_pred.ravel()
        if problem_type == "cluster":
            pred_col = "Predicted_Cluster"
        elif target_names is not None and len(target_names) == 1 and str(target_names[0]).strip():
            pred_col = f"Predicted_{target_names[0]}"
        else:
            pred_col = "Predicted_Target"
        df_clean[pred_col] = y_pred_flat

    # --- 8. How much to trust each prediction ---
    #
    # Regression carries a 90 percent interval from the residuals on the validation
    # rows, in target units. Classification carries the probability of each class,
    # which is the per-row statement a classifier already makes. A classifier without
    # predict_proba carries neither, and the model card says why.
    #
    # The branch is the task, not whichever record happens to be present. A conformal
    # record on a classification run is a leak from an earlier run, and taking it
    # would write NaN intervals over a string class and suppress the probabilities.
    task = str(model_type or "").strip().lower()
    if task == "classification" and conformal is not None:
        logger.warning("Ignoring a conformal record on a classification run; an interval is for a numeric target.")
        conformal = None
    try:
        if task != "classification" and conformal is not None and conformal.half_width:
            pred_columns = [c for c in df_clean.columns if c.startswith("Predicted_")]
            for column in pred_columns:
                name = column[len("Predicted_") :]
                width = conformal.half_width.get(name)
                if width is None and len(conformal.half_width) == 1:
                    width = next(iter(conformal.half_width.values()))
                if width is None:
                    continue
                values = pd.to_numeric(df_clean[column], errors="coerce")
                suffix = "" if len(pred_columns) == 1 else f"_{name}"
                df_clean[f"lower_90{suffix}"], df_clean[f"upper_90{suffix}"] = interval_bounds(conformal, values, width)
        elif task != "regression" and hasattr(model_for_attrs, "predict_proba"):
            probabilities = model_for_attrs.predict_proba(X_new_scaled)
            classes = list(getattr(model_for_attrs, "classes_", []))
            if int_to_label is not None:
                classes = [int_to_label.get(int(c), c) for c in classes]
            for index, label in enumerate(classes):
                df_clean[f"probability_{label}"] = probabilities[:, index]
            df_clean["max_probability"] = probabilities.max(axis=1)
    except Exception as e:
        logger.warning("Uncertainty not written: %s", e)

    # --- 9. How far each row sits from the rows the model was trained on ---
    #
    # A model returns a prediction for any row whose columns parse. These three
    # columns say which of those predictions rest on data the model has seen.
    # novelty_score is higher for a row more like the training rows; novel_row is
    # true below the threshold recorded at training time, which is not recomputed
    # from the new file because a file of unusual rows would then look ordinary.
    if applicability is not None:
        try:
            from python_scripts.preprocessing.applicability import score_rows

            # The novelty record was fitted on the scaled frame before feature
            # selection, so it is scored on that frame, by column name, not on the
            # narrower matrix the model reads (review of 2026-09-24: with feature
            # selection on, the shapes disagreed and novelty was never written).
            app_frame = (
                X_scaled_uncapped.reindex(columns=applicability.feature_order)
                if isinstance(X_scaled_uncapped, pd.DataFrame)
                and set(applicability.feature_order).issubset(X_scaled_uncapped.columns)
                else pd.DataFrame(np.asarray(X_new_scaled), columns=applicability.feature_order)
            )
            scored = score_rows(applicability, app_frame)
            df_clean["novelty_score"] = scored["novelty_score"]
            df_clean["novel_row"] = scored["novel_row"]
            df_clean["out_of_range_columns"] = scored["out_of_range_columns"]
        except Exception as e:
            logger.warning("Novelty not scored: %s", e)

    # A run with outlier capping names the limited feature columns of each row.
    if capped_names is not None and len(capped_names) == len(df_clean):
        df_clean["capped_columns"] = capped_names

    # A run that encoded a column as categories names, per row, the columns whose
    # value the training rows do not have. The column is written when one row has one.
    if unseen_names is not None and any(unseen_names) and len(unseen_names) == len(df_clean):
        df_clean["unseen_category_columns"] = unseen_names

    if not save:
        return df_clean

    # --- 10. Save ---
    # The rows go into a file of this request first. predictions.csv is the shared copy
    # of the newest prediction. Another program can have the shared copy open, and the
    # prediction then still succeeds and the routes stop serving the older shared copy.
    import secrets

    from python_scripts import config as _config

    own = VIS_DIR / f"predictions_{secrets.token_hex(8)}.csv"
    text_cells_as_text(df_clean).to_csv(own, index=False)
    _LAST_PREDICTIONS_FILE.set(own.name)
    session_dir = VIS_DIR.session_dir()
    try:
        _update_shared_predictions(own, VIS_DIR / "predictions.csv")
        _config.set_stale(session_dir, "predictions.csv", False)
    except OSError as e:
        logger.warning("predictions.csv was not updated (%s). The prediction has its own file.", e)
        _config.set_stale(session_dir, "predictions.csv", True)

    logger.info("Predictions complete. Saved to predictions.csv")

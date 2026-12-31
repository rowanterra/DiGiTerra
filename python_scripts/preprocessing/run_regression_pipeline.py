from __future__ import annotations

import copy
import json
import logging
import shutil
import time
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from python_scripts.config import VIS_DIR
from python_scripts.estimator_params import apply_estimator_params
from python_scripts.plotting.bundles import REGRESSION_PARTS, SHAP_PART, export_plots
from python_scripts.plotting.graphics_pdf import open_run_pdf, title_model
from python_scripts.plotting.plot_feature_map import write_training_map
from python_scripts.plotting.plot_predictor_spread import write_training_spread
from python_scripts.plotting.plot_shap_summary_graphic import plot_shap_summary
from python_scripts.plotting.plot_style import leave_graphic_out
from python_scripts.plotting.visualize_predictions import visualize_predictions
from python_scripts.preprocessing.applicability import record_applicability, set_applicability
from python_scripts.preprocessing.baseline import regression_baseline
from python_scripts.preprocessing.evaluate_by_quantile import evaluate_by_quantile
from python_scripts.preprocessing.feature_selection import (
    apply_feature_selection,
    describe_selection_targets,
    get_selection_targets,
    number_of_features,
)
from python_scripts.preprocessing.few_rows import note_training_rows
from python_scripts.preprocessing.holdout_rows import record_holdout_rows, set_holdout_rows
from python_scripts.preprocessing.hyperparameter_search import (
    _estimate_param_combinations,
    apply_hyperparameter_search,
    fit_with_plan_folds,
)
from python_scripts.preprocessing.outlier_handling import apply_outlier_handling, binary_columns, get_cap_bounds
from python_scripts.preprocessing.progress_tracker import GraphicsProgress
from python_scripts.preprocessing.repairs import note_repair, note_split_without_strata
from python_scripts.preprocessing.split_fill import apply_fill_plan_to_split, get_fill_plan
from python_scripts.preprocessing.splitting import can_stratify, get_split_plan, keep_train_groups, split_indices
from python_scripts.preprocessing.target_transform import LogTarget, shap_output_scale
from python_scripts.preprocessing.uncertainty import record_conformal, set_conformal
from python_scripts.preprocessing.utilities import (
    _scale_pairs,
    get_feature_names,
    make_preprocessor,
    make_strat_labels_robust,
    read_bin_thresholds,
    regression_report,
)

logger = logging.getLogger(__name__)

# A run with feature selection or outlier handling also draws the target plots and the SHAP
# summary of the model without them. This is their share of the visualization stage.
BASELINE_GRAPHICS_SHARE = 0.4
# Added to the name of a graphic of the comparison model in the list of graphics that were not drawn.
COMPARISON_NAME = " (model without feature selection and outlier removal)"


def refuse_one_feature_for_pursuit(model, n_features: int, n_targets: int) -> None:
    """Stop with a clear message where scikit-learn's Orthogonal Matching Pursuit cannot predict.

    With one feature and several targets it stores the coefficients as one row, and its
    predict step then fails on the shape of the arrays.
    """
    from sklearn.linear_model import OrthogonalMatchingPursuit

    if isinstance(model, OrthogonalMatchingPursuit) and n_features == 1 and n_targets > 1:
        raise ValueError(
            "Orthogonal Matching Pursuit needs two or more features for a run with several targets, and this run "
            "has one feature. Select more features, raise the number of features to keep in feature selection, "
            "or train one target at a time."
        )


def run_regression(
    model,
    model_name,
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
    transformer_cols,
    testSize,
    feature_selection_method="none",
    feature_selection_k=None,
    outlier_method="none",
    outlier_action="remove",
    hyperparameter_search="none",
    search_cv_folds=5,
    search_n_iter=50,
    progress_tracker=None,
    modeling_mode="simple",
    **kwargs,
) -> dict[str, Any]:
    # Parameters typed on the guided page, by their scikit-learn names.
    model = apply_estimator_params(model)
    # A record must never outlive the run that made it. Both are cleared at the top of
    # the run, so a task that writes neither leaves nothing behind for the caller to
    # read: a classification run following a regression one in the same thread used
    # to inherit its interval.
    set_applicability(None)
    set_conformal(None)
    set_holdout_rows(None)
    # Extract modeling_mode from kwargs if provided there (for backward compatibility with train functions)
    if "modeling_mode" in kwargs:
        modeling_mode = kwargs["modeling_mode"]

    # assert cfg.problem_type.lower() == "regression", "Config.problem_type must be 'regression'."
    if target_variables is None:
        raise ValueError("Regression requires an explicit target_col.")

    # Build modeling frame

    if progress_tracker:
        progress_tracker.update_stage("model_training", "running", 5, f"Preparing data for {model_name}...")

    nump = X.select_dtypes(include=np.number).columns.tolist()
    catp = []
    if useTransformer == "Yes":
        catp = list(transformer_cols)
        # A numeric column chosen for encoding is a category, not a number, so it
        # leaves the numeric list; listing it twice raised a duplicate-column error.
        nump = [c for c in nump if c not in catp]
    textp = []

    _split_source = train_data  # frame with every column, for a split column that is not a feature
    use_cols = nump + catp + textp + list(target_variables)
    # A column the fill plan will impute keeps its NaN rows; every other NaN drops the row.
    fill_plan = get_fill_plan()
    ddf = train_data[use_cols].dropna(subset=fill_plan.dropna_subset(use_cols) if fill_plan else None).copy()

    if progress_tracker:
        progress_tracker.update_stage("model_training", "running", 10, "Splitting data into train/test sets...")

    target_variable = target_variables[0]
    # Ensure numeric target; if target contains labels like ">500" or "<50", use Classification with Bins instead
    y_numeric = y.apply(pd.to_numeric, errors="coerce")
    # A value that was present and did not parse is non-numeric; an original NaN is missing, not bad.
    _bad = y_numeric.isna() & y.notna()
    has_bad = _bad.any().any() if isinstance(y_numeric, pd.DataFrame) else _bad.any()
    if has_bad:
        if isinstance(y_numeric, pd.Series):
            sample_bad = y.loc[_bad].iloc[0]
        else:
            bad_mask = _bad.any(axis=1)
            sample_bad = y.loc[bad_mask].iloc[0].loc[y_numeric.loc[bad_mask].iloc[0].isna()].iloc[0]
        raise ValueError(
            f"Target column contains non-numeric values such as '{sample_bad}'. "
            "Regression requires a numeric target. Binned categories such as '<50' and '>500' require Modeling Task "
            "Type Classification with Stratify set to Bins."
        )
    y = y_numeric
    # ddf dropped rows with missing values in the modeling columns; y still holds
    # every original row, and train_test_split rejects the length mismatch.
    y = y.loc[y.index.intersection(ddf.index)]
    ddf = ddf.loc[y.index]

    # Rowan 10/13
    # Strat labels
    if not quantileBinDict["quantile"] == 0:
        logger.debug("Using quantiles for stratification")
        quantiles = quantileBinDict["quantile"]
        train_data, use_strat, counts = make_strat_labels_robust(ddf, stratifyColumn, "regression", testSize, quantiles)

    elif not quantileBinDict["bin"] == 0:
        logger.debug("Using bins for stratification")

        bins = read_bin_thresholds(quantileBinDict["bin"])
        bin_labels = [b.strip() for b in str(quantileBinDict.get("binsLabel", "")).split(",") if b.strip()]
        train_data, use_strat, counts = make_strat_labels_robust(ddf, stratifyColumn, "regression", testSize, bins)
        # The bin labels the user typed name the rows of the per-bin evaluation table.
        # pd.cut produced integer codes 0..n-1; one label per interval replaces them.
        if use_strat and "BIN_LABEL" in train_data.columns and len(bin_labels) == len(bins) - 1:
            train_data["BIN_LABEL"] = train_data["BIN_LABEL"].map(lambda c: bin_labels[int(c)] if pd.notna(c) else c)

    else:
        train_data, use_strat, _counts = ddf.copy(), False, {}

    # Split
    strat = None
    strat_col_used = None
    if use_strat:
        # Prefer a generic label created by make_strat_labels_robust (commonly "STRAT_LABEL"),
        candidate_cols = []
        for c in ["STRAT_LABEL", "STRAT", "BIN_LABEL", "QUANTILE_STRATIFY"]:
            if c in train_data.columns:
                candidate_cols.append(c)
        if stratifyColumn and stratifyColumn in train_data.columns:
            candidate_cols.append(stratifyColumn)

        for cand in candidate_cols:
            s = train_data[cand]
            if can_stratify(s, testSize):
                strat = s
                strat_col_used = cand
                break
    if stratifyColumn and strat is None:
        note_split_without_strata(stratifyColumn)

    X = ddf[nump + catp + textp].copy()
    # Rowan 10/13
    # The active split plan selects random, time-ordered, or grouped rows. The
    # split column is read from the frame the pipeline received when the column
    # is not a feature. The default plan is the former train_test_split call.
    split_plan = get_split_plan()
    train_idx, test_idx = split_indices(
        X, testSize, seed, strat=strat, plan=split_plan, source=_split_source, feature_columns=X.columns
    )
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]
    # Statistical fills are fitted on the training rows only and applied to both halves.
    ddf, _plan = apply_fill_plan_to_split(ddf, X_train.index)
    if _plan is not None:
        feat_cols = nump + catp + textp
        X_train = ddf.loc[X_train.index, feat_cols]
        X_test = ddf.loc[X_test.index, feat_cols]
        y = ddf.loc[y.index, list(y.columns)].apply(pd.to_numeric, errors="coerce")
        y_train = y.loc[y_train.index]
        y_test = y.loc[y_test.index]
    # RAW splits for transformer
    X_train_raw = ddf.loc[X_train.index, nump + catp + textp].copy()
    # The spread of each raw predictor in the training rows, for the inference page.
    write_training_spread(X_train_raw[nump], VIS_DIR)
    write_training_map(X_train_raw[nump], y_train, VIS_DIR)
    y_train_for_map = y_train
    X_test_raw = ddf.loc[X_test.index, nump + catp + textp].copy()

    if progress_tracker:
        progress_tracker.update_stage("model_training", "running", 15, "Transforming features...")

    # Transform
    preproc = make_preprocessor(
        numeric_cols=nump, categorical_cols=catp, cat_mode="onehot"
    )  # categorical_cols are from transformer user input?
    X_train_t = pd.DataFrame(preproc.fit_transform(X_train_raw), index=X_train_raw.index)
    X_test_t = pd.DataFrame(preproc.transform(X_test_raw), index=X_test_raw.index)
    feat_names = get_feature_names(preproc, X_train_raw)
    if len(feat_names) == X_train_t.shape[1]:
        X_train_t.columns = feat_names
        X_test_t.columns = feat_names

    if progress_tracker:
        progress_tracker.update_stage("model_training", "running", 20, f"Scaling data ({X_scaler_type})...")

    # Scale
    X_train_s, X_test_s, y_train_s, y_test_s, X_scaler, y_scaler = _scale_pairs(
        X_train_t, X_test_t, y_train, y_test, X_scaler_type, y_scaler_type
    )
    # What the training rows looked like, for measuring a new row against them later.
    record_applicability(X_train_s, seed)
    note_training_rows(len(X_train_s))

    refuse_one_feature_for_pursuit(model, X_train_s.shape[1], len(target_variables))

    # Save baseline state (before advanced options) for baseline graphics
    graphics_end = progress_tracker.graphics_end if progress_tracker else 100.0
    has_advanced_options = (feature_selection_method != "none" and feature_selection_k) or outlier_method != "none"

    # Generate baseline graphics if advanced options will be applied
    if has_advanced_options:
        # Train baseline model (no advanced options)
        baseline_y_train_fit = y_train_s.values.ravel() if y_train_s.shape[1] == 1 else y_train_s.values

        # Prepare baseline data for training
        if isinstance(X_train_s, pd.DataFrame):
            baseline_X_train_array = X_train_s.values
        else:
            baseline_X_train_array = X_train_s

        # Create a copy of the model for baseline training
        baseline_model = copy.deepcopy(model)

        # Validate baseline X and y shapes match before training
        baseline_y_samples = (
            len(baseline_y_train_fit) if baseline_y_train_fit.ndim == 1 else baseline_y_train_fit.shape[0]
        )
        if baseline_X_train_array.shape[0] != baseline_y_samples:
            raise ValueError(
                f"Size mismatch in baseline model training: baseline_X_train_array has "
                f"{baseline_X_train_array.shape[0]} samples, "
                f"but baseline_y_train_fit has {baseline_y_samples} samples (shape: {baseline_y_train_fit.shape}). "
                f"X_train_s shape: {X_train_s.shape}, y_train_s shape: {y_train_s.shape}"
            )

        # Apply hyperparameter search to baseline if enabled (but no feature selection/outlier handling)
        if hyperparameter_search != "none":
            if progress_tracker:
                progress_tracker.update_stage(
                    "model_training", "running", 20, "Searching the settings of the comparison model..."
                )
            baseline_model = apply_hyperparameter_search(
                baseline_model,
                baseline_X_train_array,
                baseline_y_train_fit,
                hyperparameter_search,
                param_grid=None,
                cv_folds=search_cv_folds,
                n_iter=search_n_iter,
                problem_type="regression",
                model_name=model_name,
                progress_tracker=None,  # Don't track baseline training
                seed=seed,
                x_scaler=X_scaler_type,
                y_scaler=y_scaler_type,
            )
        else:
            baseline_model.fit(baseline_X_train_array, baseline_y_train_fit)

        # Generate baseline predictions
        if isinstance(X_test_s, pd.DataFrame):
            baseline_X_test_array = X_test_s.values
        else:
            baseline_X_test_array = X_test_s

        baseline_y_tr_pred_s = baseline_model.predict(baseline_X_train_array)
        baseline_y_te_pred_s = baseline_model.predict(baseline_X_test_array)

        # Inverse transform predictions
        if y_scaler is not None:
            baseline_y_tr_pred = pd.DataFrame(
                y_scaler.inverse_transform(
                    baseline_y_tr_pred_s.reshape(-1, 1) if baseline_y_tr_pred_s.ndim == 1 else baseline_y_tr_pred_s
                ),
                columns=y.columns,
                index=X_train_s.index,
            )
            baseline_y_te_pred = pd.DataFrame(
                y_scaler.inverse_transform(
                    baseline_y_te_pred_s.reshape(-1, 1) if baseline_y_te_pred_s.ndim == 1 else baseline_y_te_pred_s
                ),
                columns=y.columns,
                index=y_test.index,
            )
        else:
            baseline_y_tr_pred = pd.DataFrame(baseline_y_tr_pred_s, columns=y.columns, index=X_train_s.index)
            baseline_y_te_pred = pd.DataFrame(baseline_y_te_pred_s, columns=y.columns, index=y_test.index)

        # Generate baseline graphics
        baseline_pdf_pages = PdfPages(VIS_DIR / "visualizations_baseline.pdf")
        one_target = np.asarray(target_variables).size == 1
        baseline_progress = GraphicsProgress(
            progress_tracker,
            [("Target plots without feature selection and outlier removal", 12)]
            + ([("SHAP summary without feature selection and outlier removal", SHAP_PART[1])] if one_target else []),
            baseline_pdf_pages,
            end=BASELINE_GRAPHICS_SHARE * graphics_end,
        )
        baseline_progress.begin("Target plots without feature selection and outlier removal")

        # Determine mode label for baseline graphics
        mode_label = (
            "DiGiTerra"
            if modeling_mode == "simple"
            else ("DiGiTerra Advanced Modeling" if modeling_mode == "advanced" else "DiGiTerra AutoML")
        )
        # The files of these graphics stay in the session folder, so each title names the difference.
        comparison_label = f"({mode_label})\nwithout feature selection and outlier removal"
        visualize_predictions(
            model_name,
            y_train,
            baseline_y_tr_pred,
            y_test,
            baseline_y_te_pred,
            target_variables,
            units,
            sigfig,
            baseline_pdf_pages,
            file_suffix="",
            label_suffix=comparison_label,
            on_target=baseline_progress.within,
            name_suffix=COMPARISON_NAME,
        )

        # Generate baseline SHAP if single target
        if np.asarray(target_variables).size == 1:
            try:
                if isinstance(X_train_s, pd.DataFrame):
                    baseline_shap_features = X_train_s.copy()
                else:
                    baseline_shap_features = pd.DataFrame(
                        baseline_X_train_array, columns=X_train_t.columns[: baseline_X_train_array.shape[1]]
                    )

                # Handle NaN values
                if baseline_shap_features.isna().any().any():
                    numeric_cols = baseline_shap_features.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) > 0:
                        baseline_shap_features[numeric_cols] = baseline_shap_features[numeric_cols].fillna(
                            baseline_shap_features[numeric_cols].mean()
                        )
                    if baseline_shap_features.isna().any().any():
                        baseline_shap_features = baseline_shap_features.dropna(axis=1)

                baseline_shap_array = baseline_shap_features.values
                baseline_feature_names = baseline_shap_features.columns.tolist()

                if np.isinf(baseline_shap_array).any():
                    baseline_shap_array = np.nan_to_num(baseline_shap_array, nan=0.0, posinf=0.0, neginf=0.0)

                baseline_progress.begin("SHAP summary without feature selection and outlier removal")
                plot_shap_summary(
                    baseline_model,
                    baseline_shap_array,
                    baseline_feature_names,
                    model_name,
                    baseline_pdf_pages,
                    file_suffix="",
                    label_suffix=comparison_label,
                    seed=seed,
                    output_scale=shap_output_scale(y_scaler_type),
                    on_row=lambda done, rows: baseline_progress.within(done, rows, "row"),
                )
            except Exception as error:
                leave_graphic_out(f"SHAP summary{COMPARISON_NAME}", error, VIS_DIR / "shap_summary.png")

        baseline_pdf_pages.close()

    # Apply outlier handling (before feature selection)
    # Convert y_train_s to numpy array, handling both single and multi-target cases
    if y_train_s.shape[1] == 1:
        y_train_fit = y_train_s.values.ravel()  # 1D array for single target
    else:
        y_train_fit = y_train_s.values  # 2D array for multi-target
    train_indices_kept = X_train_s.index  # Track which training samples are kept

    # Validate X and y have matching sample counts before outlier handling
    if X_train_s.shape[0] != y_train_s.shape[0]:
        raise ValueError(
            f"Size mismatch before outlier handling: X_train_s has {X_train_s.shape[0]} samples, "
            f"but y_train_s has {y_train_s.shape[0]} samples. "
            f"X_train_s shape: {X_train_s.shape}, y_train_s shape: {y_train_s.shape}"
        )

    outlier_info = None
    if outlier_method != "none":
        if progress_tracker:
            progress_tracker.update_stage(
                "outlier_handling", "running", 0, f"Detecting outliers using {outlier_method}..."
            )
        train_index_before = X_train_s.index  # kept to report which rows were removed
        # outlier detection does not use y_train; None is passed
        # (y_train is not used in apply_outlier_handling for detection)
        X_train_s, X_test_s, outlier_mask = apply_outlier_handling(
            X_train_s, X_test_s, None, outlier_method, outlier_action, seed=seed, binary=binary_columns(X_train_t)
        )
        note_training_rows(len(X_train_s))
        # Update y_train if outliers were removed
        if outlier_action == "remove":
            # Ensure outlier_mask length matches original y_train_fit length
            original_y_length = len(y_train_fit) if y_train_fit.ndim == 1 else y_train_fit.shape[0]
            if len(outlier_mask) != original_y_length:
                raise ValueError(
                    f"Size mismatch after outlier removal: outlier_mask length ({len(outlier_mask)}) != y_train_fit "
                    f"length ({original_y_length}). "
                    f"X_train_s shape before: {X_train_s.shape if hasattr(X_train_s, 'shape') else 'N/A'}, "
                    f"X_train_s shape after: {X_train_s.shape}, y_train_s shape: {y_train_s.shape}"
                )
            # Filter y_train_fit using outlier_mask (works for both 1D and 2D arrays)
            y_train_fit = y_train_fit[outlier_mask]
            keep_train_groups(outlier_mask)
            train_indices_kept = X_train_s.index  # Update indices to match remaining samples
        n_outliers = (~outlier_mask).sum() if hasattr(outlier_mask, "sum") else len(outlier_mask) - outlier_mask.sum()
        original_sample_count = len(outlier_mask)
        remaining_sample_count = outlier_mask.sum() if hasattr(outlier_mask, "sum") else sum(outlier_mask)
        outlier_info = {
            "method": outlier_method,
            "action": outlier_action,
            "n_outliers": int(n_outliers),
            "original_samples": int(original_sample_count),
            "remaining_samples": int(remaining_sample_count),
        }

        # The inference page draws the rows the model was fit on, so the spread
        # and feature map are written again without the removed rows.
        if outlier_action == "remove" and int((~np.asarray(outlier_mask)).sum()) > 0:
            try:
                keep = np.asarray(outlier_mask, dtype=bool)
                kept_raw = X_train_raw[nump].iloc[keep]
                if hasattr(y_train_for_map, "iloc"):
                    kept_y = y_train_for_map.iloc[keep]
                else:
                    kept_y = np.asarray(y_train_for_map)[keep]
                write_training_spread(kept_raw, VIS_DIR)
                write_training_map(kept_raw, kept_y, VIS_DIR)
            except Exception as e:
                logger.debug("Could not rewrite the training map after outlier removal: %s", e)
        if outlier_action == "remove" and n_outliers > 0:
            outlier_info["removed_row_indices"] = train_index_before[~outlier_mask].tolist()
        if progress_tracker:
            progress_tracker.update_stage(
                "outlier_handling",
                "completed",
                100,
                f"Outlier handling complete ({n_outliers} outliers "
                f"{'removed' if outlier_action == 'remove' else 'capped'})",
            )

    # Apply feature selection
    feature_selector = None
    original_feature_count = X_train_s.shape[1]
    original_feature_names = (
        X_train_s.columns.tolist()
        if isinstance(X_train_s, pd.DataFrame)
        else [f"Feature_{i}" for i in range(original_feature_count)]
    )
    selected_features = None
    if feature_selection_method != "none" and feature_selection_k:
        if progress_tracker:
            progress_tracker.update_stage(
                "feature_selection",
                "running",
                0,
                f"Selecting features using {feature_selection_method}...",
            )
        # One target gives a Series. Several targets give a table, and each one counts equally,
        # unless the run selects on the first target only.
        y_for_selection = y_train_fit
        if y_for_selection.ndim > 1 and get_selection_targets() == "first":
            y_for_selection = y_for_selection[:, 0]
        make = pd.Series if y_for_selection.ndim == 1 else pd.DataFrame
        y_train_for_selection = make(y_for_selection, index=X_train_s.index)

        X_train_s, X_test_s, feature_selector = apply_feature_selection(
            X_train_s,
            X_test_s,
            y_train_for_selection,
            feature_selection_method,
            feature_selection_k,
            "regression",
            seed=seed,
        )

        # Validate shapes after feature selection
        y_train_fit_samples_after_fs = len(y_train_fit) if y_train_fit.ndim == 1 else y_train_fit.shape[0]
        if X_train_s.shape[0] != y_train_fit_samples_after_fs:
            raise ValueError(
                f"Size mismatch after feature selection: X_train_s has {X_train_s.shape[0]} samples, "
                f"but y_train_fit has {y_train_fit_samples_after_fs} samples."
            )
        if feature_selector is not None:
            # Get selected feature names from the selector
            if hasattr(feature_selector, "get_support"):
                selected_indices = feature_selector.get_support()
                if isinstance(X_train_s, pd.DataFrame):
                    # After selection, X_train_s.columns contains the selected features
                    selected_features = X_train_s.columns.tolist()
                else:
                    # rebuild lost column names from the original names
                    selected_features = [
                        original_feature_names[i] for i, selected in enumerate(selected_indices) if selected
                    ]
        if progress_tracker:
            progress_tracker.update_stage(
                "feature_selection",
                "completed",
                100,
                f"Feature selection complete ({X_train_s.shape[1]} features selected)",
            )
        refuse_one_feature_for_pursuit(model, X_train_s.shape[1], len(target_variables))

    # Validate data before training - check for NaN values
    # First, try to handle NaN values gracefully before raising an error
    if isinstance(X_train_s, pd.DataFrame):
        if X_train_s.isna().any().any():
            nan_cols = X_train_s.columns[X_train_s.isna().any()].tolist()
            nan_count = X_train_s.isna().sum().sum()

            # Try to fill NaN values in numeric columns with column means
            numeric_cols = X_train_s.select_dtypes(include=[np.number]).columns
            nan_numeric_cols = [col for col in nan_cols if col in numeric_cols]

            if nan_numeric_cols:
                logger.warning(
                    f"NaN values detected in numeric columns {nan_numeric_cols}. Attempting to fill with column "
                    f"means..."
                )
                for col in nan_numeric_cols:
                    col_mean = X_train_s[col].mean()
                    n_missing = int(X_train_s[col].isna().sum())
                    if pd.isna(col_mean):
                        # If column mean is also NaN (all values are NaN), fill with 0
                        X_train_s[col] = X_train_s[col].fillna(0.0)
                        logger.warning(f"Column {col} had all NaN values, filled with 0.0")
                        note_repair(
                            f"The training column '{col}' had no values after preprocessing. "
                            "DiGiTerra filled the column with 0."
                        )
                    else:
                        X_train_s[col] = X_train_s[col].fillna(col_mean)
                        note_repair(
                            f"The training column '{col}' had {n_missing} missing values after preprocessing. "
                            "DiGiTerra filled them with the column mean."
                        )

            # Drop any remaining columns with NaN (non-numeric columns)
            remaining_nan_cols = X_train_s.columns[X_train_s.isna().any()].tolist()
            if remaining_nan_cols:
                logger.warning(f"Dropping columns with remaining NaN values: {remaining_nan_cols}")
                X_train_s = X_train_s.drop(columns=remaining_nan_cols)
                note_repair(
                    "DiGiTerra removed these columns from the model because they had missing values that "
                    f"could not be filled. {', '.join(str(c) for c in remaining_nan_cols)}."
                )

            # Final check - if NaN still exists, raise error with detailed info
            if X_train_s.isna().any().any():
                nan_cols_final = X_train_s.columns[X_train_s.isna().any()].tolist()
                nan_count_final = X_train_s.isna().sum().sum()
                raise ValueError(
                    f"NaN values could not be removed from X_train_s. {nan_count_final} NaN values remain in columns: "
                    f"{nan_cols_final}. "
                    f"Data shape: {X_train_s.shape}, Columns: {list(X_train_s.columns)}. "
                    f"This may be caused by column name mismatches after feature selection or scaling."
                )

        # Convert to numpy array for model training (scikit-learn expects arrays)
        X_train_array = X_train_s.values
        # Double-check the array doesn't have NaN
        if np.isnan(X_train_array).any():
            # Try to replace NaN with 0 as last resort
            nan_positions = np.isnan(X_train_array)
            nan_count = nan_positions.sum()
            logger.warning(
                f"NaN values detected in X_train_array after conversion. Replacing {nan_count} NaN values with 0.0"
            )
            X_train_array = np.nan_to_num(X_train_array, nan=0.0, posinf=0.0, neginf=0.0)
            note_repair(f"DiGiTerra replaced {int(nan_count)} missing values in the training features with 0.")
    else:
        X_train_array = X_train_s
        if np.isnan(X_train_array).any():
            # Try to replace NaN with 0 as last resort
            nan_positions = np.isnan(X_train_array)
            nan_count = nan_positions.sum()
            logger.warning(f"NaN values detected in X_train_s (numpy array). Replacing {nan_count} NaN values with 0.0")
            X_train_array = np.nan_to_num(X_train_array, nan=0.0, posinf=0.0, neginf=0.0)
            note_repair(f"DiGiTerra replaced {int(nan_count)} missing values in the training features with 0.")

    # A target value is never invented. A model fitted to a filled target reports a
    # score for values that are not in the file, so the run stops instead.
    bad_target = ~np.isfinite(np.asarray(y_train_fit, dtype=float))
    if bad_target.any():
        raise ValueError(
            f"The target has {int(bad_target.sum())} training values that are missing or not finite "
            "after preprocessing and scaling. DiGiTerra does not fill a target value. "
            "Remove these rows or change the target scaling, then train again."
        )

    # Validate X and y have matching sample counts before training
    y_train_fit_samples = len(y_train_fit) if y_train_fit.ndim == 1 else y_train_fit.shape[0]
    if X_train_array.shape[0] != y_train_fit_samples:
        raise ValueError(
            f"Size mismatch before model training: X_train_array has {X_train_array.shape[0]} samples, "
            f"but y_train_fit has {y_train_fit_samples} samples. "
            f"X_train_s shape: {X_train_s.shape if isinstance(X_train_s, pd.DataFrame) else 'N/A'}, "
            f"y_train_s shape: {y_train_s.shape}, "
            f"y_train_fit shape: {y_train_fit.shape}, "
            f"train_indices_kept length: {len(train_indices_kept)}, "
            f"outlier_method: {outlier_method}, outlier_action: {outlier_action}"
        )

    # Ensure X_train_s remains a DataFrame for SHAP (with correct columns)
    # This is important because SHAP needs column names for feature names
    if not isinstance(X_train_s, pd.DataFrame):
        # rebuild the DataFrame from the array with the expected column names
        # This shouldn't happen if the pipeline is correct, but handle it gracefully
        if hasattr(X_train_t, "columns") and X_train_array.shape[1] <= len(X_train_t.columns):
            X_train_s = pd.DataFrame(
                X_train_array,
                index=range(len(X_train_array)) if not hasattr(X_train_s, "index") else X_train_s.index,
                columns=X_train_t.columns[: X_train_array.shape[1]],
            )
        else:
            X_train_s = pd.DataFrame(X_train_array, columns=[f"feature_{i}" for i in range(X_train_array.shape[1])])

    # Apply hyperparameter search
    if hyperparameter_search != "none":
        if progress_tracker:
            total_combinations = _estimate_param_combinations(model_name, search_n_iter, hyperparameter_search)
            progress_tracker.update_stage(
                "hyperparameter_search",
                "running",
                0,
                f"Starting {hyperparameter_search} search ({total_combinations} combinations, {search_cv_folds} CV "
                f"folds)...",
            )
        model = apply_hyperparameter_search(
            model,
            X_train_array,
            y_train_fit,
            hyperparameter_search,
            param_grid=None,
            cv_folds=search_cv_folds,
            n_iter=search_n_iter,
            problem_type="regression",
            model_name=model_name,
            progress_tracker=progress_tracker,
            seed=seed,
            x_scaler=X_scaler_type,
            y_scaler=y_scaler_type,
        )
        if progress_tracker:
            progress_tracker.update_stage("hyperparameter_search", "completed", 100, "Hyperparameter search complete")
            progress_tracker.update_stage(
                "model_training", "running", 80, f"Training {model_name} with best parameters..."
            )
        # GridSearchCV and RandomizedSearchCV refit the best estimator on the full
        # training set already. Calling fit again would re-run the entire search.
        if not hasattr(model, "best_estimator_"):
            model.fit(X_train_array, y_train_fit)
        if progress_tracker:
            progress_tracker.update_stage("model_training", "running", 90, "Generating predictions...")
    else:
        # Fit
        if progress_tracker:
            progress_tracker.update_stage("model_training", "running", 30, f"Training {model_name} model...")
        fit_with_plan_folds(model, X_train_array, y_train_fit, seed=seed)
        if progress_tracker:
            progress_tracker.update_stage("model_training", "running", 70, "Generating predictions...")

    # Predict (+ inverse)
    # Convert test data to array if needed
    if isinstance(X_test_s, pd.DataFrame):
        X_test_array = X_test_s.values
    else:
        X_test_array = X_test_s

    y_tr_pred_s = model.predict(X_train_array)
    y_te_pred_s = model.predict(X_test_array)
    # Radius neighbors: the count of test rows predicted by the nearest-row rule.
    from python_scripts.models.regression_models.train_radius_neighbors_regressor import fallback_count

    _test_fallback = fallback_count(model)

    # Get the actual y_train and y_test values that match the predictions
    # (accounting for outlier removal)
    y_train_actual = y_train.loc[train_indices_kept] if len(train_indices_kept) < len(y_train) else y_train

    if y_scaler is not None:
        y_tr_pred = pd.DataFrame(
            y_scaler.inverse_transform(y_tr_pred_s.reshape(-1, 1) if y_tr_pred_s.ndim == 1 else y_tr_pred_s),
            columns=y.columns,
            index=train_indices_kept,
        )
        y_te_pred = pd.DataFrame(
            y_scaler.inverse_transform(y_te_pred_s.reshape(-1, 1) if y_te_pred_s.ndim == 1 else y_te_pred_s),
            columns=y.columns,
            index=y_test.index,
        )
    else:
        y_tr_pred = pd.DataFrame(y_tr_pred_s, columns=y.columns, index=train_indices_kept)
        y_te_pred = pd.DataFrame(y_te_pred_s, columns=y.columns, index=y_test.index)

    if progress_tracker:
        progress_tracker.update_stage("model_training", "running", 85, "Calculating performance metrics...")

    # The interval a later prediction carries, from the residuals on these same
    # validation rows and in the same units a reader sees.
    # A model fitted to the logarithm of the target gets its interval on the log scale.
    record_conformal(y_test, y_te_pred, scale="log10" if isinstance(y_scaler, LogTarget) else "linear")
    # The test rows themselves, for the score ranges, the largest errors and the scores by group.
    record_holdout_rows("regression", y_test, y_te_pred)

    # Metrics
    # The request's decimal setting reaches the metric table here. Without it the
    # report's own default of three decimals applied, and the page then printed
    # that rounded value padded to the requested width (E1, 2026-09-24).
    metrics_train = regression_report(y_train_actual, y_tr_pred, target_names=list(y.columns), sigfig=sigfig)
    metrics_test = regression_report(y_test, y_te_pred, target_names=list(y.columns), sigfig=sigfig)
    # The mean of the training rows the model saw, scored on the same validation rows.
    try:
        from sklearn.metrics import r2_score as _r2

        _model_r2 = float(_r2(np.asarray(y_test, dtype=float), np.asarray(y_te_pred, dtype=float)))
        baseline_info = regression_baseline(y_train_actual, y_test, _model_r2, y_pred=y_te_pred)
    except Exception as e:  # a baseline failure must not stop a run
        logger.debug("Could not score the mean baseline: %s", e)
        baseline_info = None
    # With past-value columns, the forecast that repeats the newest past value of the
    # target is scored on the same test rows.
    try:
        from python_scripts.preprocessing.past_values import get_last_value, last_value_score

        _last = get_last_value()
        if _last is not None and baseline_info is not None and y_test.shape[1] == 1:
            baseline_info["last_value"] = last_value_score(y_test.iloc[:, 0], y_te_pred.iloc[:, 0], _last)
    except Exception as e:  # this score must not stop a run
        logger.debug("Could not score the last-value forecast: %s", e)

    if progress_tracker:
        progress_tracker.update_stage("model_training", "completed", 100, "Model training complete")
    pdf_pages = open_run_pdf()
    quantileBin_results = ""
    scores_by_group = bool(use_strat and strat_col_used and strat_col_used in train_data.columns)
    progress = GraphicsProgress(
        progress_tracker,
        ([("Scores by group", 4)] if scores_by_group else [])
        + [("Target plots", 12), *REGRESSION_PARTS]
        + ([SHAP_PART] if np.asarray(target_variables).size == 1 else []),
        pdf_pages,
        # With advanced settings the graphics of the model without them came first.
        start=BASELINE_GRAPHICS_SHARE * graphics_end if has_advanced_options else 0,
        end=graphics_end,
    )
    if scores_by_group:
        progress.begin("Scores by group")
        # Bin stratification writes BIN_LABEL, quantile stratification writes
        # QUANTILE_STRATIFY, and a user column keeps its own name.
        test_metadata = train_data.loc[X_test.index][[strat_col_used]]
        logger.debug("Evaluating by stratification column %s", strat_col_used)
        quantileBin_results = evaluate_by_quantile(
            model_name,
            y_test[target_variable],
            y_te_pred[target_variable],
            test_metadata,
            target_variables,
            sigfig,
            pdf_pages,
            strat_col_used,
        )

    logger.debug(f"Training metrics:\n{metrics_train}")
    logger.debug(f"Test metrics:\n{metrics_test}")

    # Determine mode label for graphics
    if modeling_mode == "automl":
        mode_label = "DiGiTerra AutoML"
    elif modeling_mode == "advanced":
        mode_label = "DiGiTerra Advanced Modeling"
    else:
        mode_label = "DiGiTerra"

    art = {
        "type": "regression",
        "seed": seed,
        "preprocessor": preproc,
        "X_scaler": X_scaler,
        "y_scaler": y_scaler,
        "model": model,
        "model_name": f"{model_name} ({mode_label})",
        # The model was fit on X_train_s, which is what survives feature selection.
        # Using the pre-selection names here mislabels every importance bar.
        "feature_names": list(X_train_s.columns) if isinstance(X_train_s, pd.DataFrame) else list(X_train_t.columns),
        "splits": {"X_train": X_train_s, "X_test": X_test_s, "y_train": y_train, "y_test": y_test},
        "predictions": {"y_train_pred": y_tr_pred, "y_test_pred": y_te_pred},
        "metrics": {"train": metrics_train, "test": metrics_test},
    }

    graphics_suffix = "_advanced" if has_advanced_options else ""
    plot_run_id = int(time.time() * 1000)
    progress.begin("Target plots")
    # Use y_train_actual instead of y_train to match the filtered predictions after outlier removal
    visualize_predictions(
        model_name,
        y_train_actual,
        y_tr_pred,
        y_test,
        y_te_pred,
        target_variables,
        units,
        sigfig,
        pdf_pages,
        file_suffix=graphics_suffix,
        label_suffix=f"({mode_label})",
        plot_run_id=plot_run_id,
        on_target=progress.within,
    )
    inference_plot_filename = f"target_plot_1{graphics_suffix}_{plot_run_id}.png"
    # The list of graphics on the Modeling page reads each target by its name without the run number.
    for number in range(1, len(target_variables) + 1):
        drawn = VIS_DIR / f"target_plot_{number}{graphics_suffix}_{plot_run_id}.png"
        try:
            shutil.copy(drawn, VIS_DIR / f"target_plot_{number}{graphics_suffix}.png")
        except Exception as e:
            logger.debug("Could not copy the graphic of target %s to its standard name: %s", number, e)

    # Save first-target train/test actual+pred for inference page regeneration (downsample if large)
    try:
        tname = target_variables[0] if isinstance(target_variables, (list, tuple)) else target_variables
        if isinstance(y_train_actual, pd.DataFrame):
            y_ta = y_train_actual[tname].values.ravel()
            y_tp = y_tr_pred[tname].values.ravel()
        else:
            y_ta = np.asarray(y_train_actual).ravel()
            y_tp = np.asarray(y_tr_pred).ravel()
        if isinstance(y_test, pd.DataFrame):
            y_va = y_test[tname].values.ravel()
            y_vp = y_te_pred[tname].values.ravel()
        else:
            y_va = np.asarray(y_test).ravel()
            y_vp = np.asarray(y_te_pred).ravel()
        max_pts = 500

        def _downsample(a, n):
            if len(a) <= n:
                return a.tolist()
            idx = np.linspace(0, len(a) - 1, n, dtype=int)
            return np.asarray(a)[idx].tolist()

        plot_data = {
            "model_name": title_model(f"{model_name} ({mode_label})"),
            "target_name": str(tname),
            "units": units or "",
            "y_train_actual": _downsample(y_ta, max_pts),
            "y_train_pred": _downsample(y_tp, max_pts),
            "y_test_actual": _downsample(y_va, max_pts),
            "y_test_pred": _downsample(y_vp, max_pts),
        }
        with open(VIS_DIR / "training_plot_data.json", "w") as f:
            json.dump(plot_data, f, indent=0)
    except Exception as e:
        logger.debug("Could not write training_plot_data.json for inference: %s", e)

    export_plots(art, pdf_pages, units=units, progress=progress)

    # Construct shap_path using graphics_suffix to match what plot_shap_summary actually creates
    shap_filename = f"shap_summary{graphics_suffix}.png"
    shap_path = VIS_DIR / shap_filename
    if np.asarray(target_variables).size == 1:
        try:
            # X_train_s should be a DataFrame with correct column names
            # After scaling, it has columns from X_train_t
            # After feature selection, it has only the selected columns
            if isinstance(X_train_s, pd.DataFrame):
                # Use X_train_s directly - it should already have the correct columns
                shap_features = X_train_s.copy()
            else:
                # X_train_s is a numpy array - convert to DataFrame
                # This shouldn't happen, but handle it gracefully
                num_cols = (
                    X_train_s.shape[1]
                    if hasattr(X_train_s, "shape")
                    else len(X_train_s[0])
                    if hasattr(X_train_s, "__len__") and len(X_train_s) > 0
                    else 0
                )
                if num_cols > 0:
                    # Try to get column names from X_train_t if available
                    if num_cols <= len(X_train_t.columns):
                        shap_features = pd.DataFrame(
                            X_train_s,
                            index=range(len(X_train_s)) if not hasattr(X_train_s, "index") else X_train_s.index,
                            columns=X_train_t.columns[:num_cols],
                        )
                    else:
                        # Fallback: use integer column names
                        shap_features = pd.DataFrame(X_train_s, columns=[f"feature_{i}" for i in range(num_cols)])
                else:
                    raise ValueError("X_train_s has no columns for SHAP")

            # Validate: ensure no NaN values in the data itself (not from column mismatch)
            if shap_features.isna().any().any():
                nan_cols = shap_features.columns[shap_features.isna().any()].tolist()
                nan_count = shap_features.isna().sum().sum()
                logger.warning(f"{nan_count} NaN values detected in data columns {nan_cols} before SHAP.")
                logger.debug(f"Data shape: {shap_features.shape}, Column names: {list(shap_features.columns)}")

                # Try to fill NaN with column means (for numeric columns only)
                numeric_cols = shap_features.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    shap_features[numeric_cols] = shap_features[numeric_cols].fillna(shap_features[numeric_cols].mean())

                # If still NaN, drop those columns
                if shap_features.isna().any().any():
                    remaining_nan_cols = shap_features.columns[shap_features.isna().any()].tolist()
                    shap_features = shap_features.dropna(axis=1)
                    logger.warning(f"Removed columns with NaN: {remaining_nan_cols}")

            # Final check - ensure no NaN values remain
            if shap_features.isna().any().any():
                remaining_nan_cols = shap_features.columns[shap_features.isna().any()].tolist()
                raise ValueError(
                    f"Input X contains NaN values that could not be removed. NaN columns: {remaining_nan_cols}"
                )

            # check the data is non-empty
            if shap_features.empty or shap_features.shape[1] == 0:
                raise ValueError("SHAP input is empty after processing")

            # Convert to numpy array for SHAP
            shap_array = shap_features.values
            feature_names = shap_features.columns.tolist()

            # Additional validation: check for inf values
            if np.isinf(shap_array).any():
                logger.warning("Infinite values detected in SHAP input. Replacing with finite values...")
                shap_array = np.nan_to_num(shap_array, nan=0.0, posinf=0.0, neginf=0.0)

            # Final validation: ensure no NaN in the array
            if np.isnan(shap_array).any():
                raise ValueError("NaN values still present in SHAP input array after all processing")

            progress.begin(SHAP_PART[0])
            plot_shap_summary(
                model,
                shap_array,
                feature_names,
                model_name,
                pdf_pages,
                file_suffix=graphics_suffix,
                label_suffix=f"({mode_label})",
                seed=seed,
                output_scale=shap_output_scale(y_scaler_type),
                on_row=lambda done, rows: progress.within(done, rows, "row"),
            )
        except Exception as error:
            leave_graphic_out("SHAP summary", error, shap_path)
    else:
        if shap_path.exists():
            shap_path.unlink()

    pdf_pages.close()
    if progress_tracker:
        progress_tracker.finish_graphics()
    # evaluate_by_quantile above filled this in when the split was stratified;
    # returning it is what puts the "Quantile Bin Results" sheet in the workbook.
    quantileBinResults = quantileBin_results

    # Extract parameters - use best_estimator params from search if available
    if hasattr(model, "best_estimator_"):
        # Use best_estimator's params which includes all parameters with best values from search
        params_to_return = model.best_estimator_.get_params()
        logger.info(f"Using best parameters from hyperparameter search: {model.best_params_}")
    else:
        params_to_return = model.get_params()

    # Prepare feature selection info
    feature_selection_info = None
    if feature_selector is not None and selected_features is not None:
        feature_selection_info = {
            "method": feature_selection_method,
            "k_requested": number_of_features(feature_selection_method, feature_selection_k),
            "original_count": int(original_feature_count),
            "selected_count": len(selected_features),
            "selected_features": selected_features,
        }
        read_targets = describe_selection_targets(get_selection_targets(), target_variables)
        if read_targets:
            feature_selection_info["targets"] = read_targets

    # Use processed data shapes (after outlier removal and feature selection) for accurate sample counts
    # X_train_s and X_test_s are the final processed data used for training
    processed_X_train_shape = X_train_s.shape if hasattr(X_train_s, "shape") else (len(X_train_s), 0)
    processed_X_test_shape = X_test_s.shape if hasattr(X_test_s, "shape") else (len(X_test_s), 0)
    processed_y_train_shape = y_train_actual.shape if hasattr(y_train_actual, "shape") else (len(y_train_actual),)
    processed_y_test_shape = y_test.shape if hasattr(y_test, "shape") else (len(y_test),)

    # Store fitted inference artifacts on the model so prediction can replay train-time transforms.
    try:
        model._digiterra_problem_type = "regression"
        model._digiterra_preprocessor = preproc
        model._digiterra_raw_features = X_train.columns.tolist()
        model._digiterra_feature_names = X_train_t.columns.tolist()
        model._digiterra_model_features = X_train_s.columns.tolist()
        # Capping bounds of the run. Inference clips new rows to the same bounds.
        model._digiterra_test_fallback = _test_fallback
        model._digiterra_cap_bounds = get_cap_bounds() if outlier_method != "none" and outlier_action == "cap" else None
    except Exception:
        logger.debug("Could not attach inference artifacts to regression model", exc_info=True)

    # Write training target summary for inference page comparison (target distribution the model was built on)
    try:
        training_summary = []
        if isinstance(y_train_actual, pd.DataFrame):
            for col in y_train_actual.columns:
                s = y_train_actual[col].dropna()
                q = s.quantile([0.25, 0.5, 0.75])
                training_summary.append(
                    {
                        "column": col,
                        "n": int(s.count()),
                        "min": float(s.min()) if s.count() else None,
                        "max": float(s.max()) if s.count() else None,
                        "mean": float(s.mean()) if s.count() else None,
                        "std": float(s.std()) if s.count() and len(s) > 1 else None,
                        "25": float(q.iloc[0]) if len(q) else None,
                        "50": float(q.iloc[1]) if len(q) > 1 else None,
                        "75": float(q.iloc[2]) if len(q) > 2 else None,
                        "100": float(s.max()) if s.count() else None,
                    }
                )
        else:
            s = pd.Series(y_train_actual).dropna()
            q = s.quantile([0.25, 0.5, 0.75])
            training_summary.append(
                {
                    "column": y.columns[0] if hasattr(y, "columns") and len(y.columns) else "Target",
                    "n": int(s.count()),
                    "min": float(s.min()) if s.count() else None,
                    "max": float(s.max()) if s.count() else None,
                    "mean": float(s.mean()) if s.count() else None,
                    "std": float(s.std()) if s.count() and len(s) > 1 else None,
                    "25": float(q.iloc[0]) if len(q) else None,
                    "50": float(q.iloc[1]) if len(q) > 1 else None,
                    "75": float(q.iloc[2]) if len(q) > 2 else None,
                    "100": float(s.max()) if s.count() else None,
                }
            )
        with open(VIS_DIR / "training_target_summary.json", "w") as f:
            json.dump({"model_type": "regression", "summary": training_summary}, f, indent=2)
    except Exception as e:
        logger.debug("Could not write training target summary: %s", e)

    shapes_dict = {
        "X_train": processed_X_train_shape,
        "X_test": processed_X_test_shape,
        "y_train": processed_y_train_shape,
        "y_test": processed_y_test_shape,
        "training_visualization_filename": inference_plot_filename,
    }
    return (
        metrics_train,
        metrics_test,
        params_to_return,
        shapes_dict,
        model,
        y_scaler,
        X_scaler,
        quantileBinResults,
        X_train.columns.tolist(),
        feature_selection_info,
        outlier_info,
        baseline_info,
    )

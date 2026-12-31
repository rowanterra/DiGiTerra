"""Data exploration handlers for DiGiTerra.

Auto-detect transformers, auto-detect NaN/zeros, correlation matrices, pairplot, and sample map.
Invoked by app.py route handlers. Receives store and request data to avoid circular imports.
"""

import hashlib
import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
from werkzeug.utils import secure_filename

from core.table_change import refusal_of_columns
from python_scripts.config import file_is_held
from python_scripts.helpers import excel_table, preprocess_data, text_cells_as_text
from python_scripts.plotting.plot_style import drawing, graphic
from python_scripts.reporting.bundle import data_record
from python_scripts.reporting.workbook_style import add_about_sheet, style_workbook, table_facts

DESCRIPTIVE_DECIMALS = 6

logger = logging.getLogger(__name__)

IMAGE_DPI = 150
CORRELATION_HEATMAP_LINEWIDTH = 0.5
# The most columns for which the correlation matrix of the PDF states the numbers in its cells.
MAX_ANNOTATED_COLUMNS = 30
CORRELATION_CBAR_SHRINK = 0.8


FILE_NAME_PART = 60


def _pairplot_file(x_col, y_col) -> str:
    """The file name of a pair plot. A long column name is cut, and the name ends with a mark of both columns.

    Without the mark, columns such as "pH (1)" and "pH 1", "Fe" and "FE" on Windows, or two
    names in another alphabet had one file, and the plot of one pair replaced the other.
    """
    parts = []
    for name in (str(x_col), str(y_col)):
        part = secure_filename(name)
        if len(part) > FILE_NAME_PART:
            part = part[:FILE_NAME_PART]
        parts.append(part)
    pair = json.dumps([str(x_col), str(y_col)]).encode()
    return f"pairplot_{parts[0]}_{parts[1]}-{hashlib.sha256(pair).hexdigest()[:8]}.png"


def _selected_columns(df, positions):
    """The names of the columns at these positions, each one once. TypeError or IndexError for other input."""
    if not isinstance(positions, list) or not all(type(position) is int for position in positions):
        raise TypeError("The columns must be a list of column positions.")
    return df.columns[list(dict.fromkeys(positions))]


def handle_auto_detect_transformers(store: dict, data: dict):
    """Return (response_dict, status_code). On error, response_dict has 'error' key."""
    if "data" not in store:
        return ({"error": "No data uploaded. Upload a file first."}, 400)
    if not data or "indicators" not in data:
        return ({"error": "No feature columns provided"}, 400)
    try:
        df = store["data"]
        selected_indicators = data["indicators"]
        refusal = refusal_of_columns("indicators", selected_indicators, len(df.columns))
        if refusal:
            return ({"error": refusal}, 400)
        if isinstance(selected_indicators, (int, np.integer)):
            selected_indicators = [selected_indicators]
        try:
            indicator_names = df.columns.take(selected_indicators).tolist()
        except (KeyError, IndexError, TypeError):
            indicator_names = df.columns[selected_indicators].tolist()
        categorical_indices = []
        number_code_indices = []
        max_cardinality = 50
        # A column with values such as "<0.5" is text until the rule is chosen on Model
        # Preprocessing. The rule makes the column numeric, so the column is not categorical.
        pending_columns = set((store.get("detection_limits_pending") or {}).get("columns") or {})
        if (store.get("detection_limits") or {}).get("rule") == "text":
            pending_columns = set()
        for idx, col_name in enumerate(indicator_names):
            col_idx = selected_indicators[idx]
            if str(col_name) in pending_columns:
                continue
            col_data = df[col_name]
            is_object_type = not pd.api.types.is_numeric_dtype(col_data)
            unique_count = col_data.nunique(dropna=True)
            is_low_cardinality = unique_count <= max_cardinality
            is_integer_like = False
            if pd.api.types.is_numeric_dtype(col_data):
                if col_data.dropna().dtype in [np.int64, np.int32, np.int16, np.int8]:
                    if unique_count <= max_cardinality and col_data.min() >= 0:
                        is_integer_like = True
            if is_object_type:
                categorical_indices.append(col_idx)
            elif is_low_cardinality and is_integer_like:
                number_code_indices.append(col_idx)
        return (
            {
                "transformer_indices": categorical_indices,
                # Whole numbers with few different values. They stay numbers unless a person names
                # the column as a category column, such as the number of a site.
                "number_code_indices": number_code_indices,
                "message": f"Found {len(categorical_indices)} categorical column(s) to transform.",
            },
            200,
        )
    except Exception as e:
        logger.error("Error auto-detecting transformers: %s", e, exc_info=True)
        return ({"error": f"Error detecting categorical columns: {str(e)}"}, 500)


def handle_auto_detect_nan_zeros(store: dict, data: dict):
    """Return (response_dict, status_code). On error, response_dict has 'error' key."""
    if "data" not in store:
        return ({"error": "No data uploaded. Upload a file first."}, 400)
    if not data or "indicators" not in data:
        return ({"error": "Feature columns are required"}, 400)
    try:
        df = store["data"]
        inds = data["indicators"]
        preds = data.get("predictors", [])
        if isinstance(inds, (int, np.integer)):
            inds = [inds]
        if preds is None:
            preds = []
        for field, selection in (("indicators", inds), ("predictors", preds)):
            refusal = refusal_of_columns(field, selection, len(df.columns))
            if refusal:
                return ({"error": refusal}, 400)
        if isinstance(preds, (int, np.integer)):
            preds = [preds]
        indices = list(dict.fromkeys(list(inds) + list(preds)))
        try:
            col_names = df.columns.take(indices).tolist()
        except (KeyError, IndexError, TypeError):
            col_names = [df.columns[i] for i in indices]
        cols_df = df[col_names]
        # Numbers such as -999 count as blanks here when the page has that choice.
        from python_scripts.preprocessing.missing_codes import blank_number_codes, describe_number_codes, number_codes

        codes = number_codes(cols_df)
        if data.get("numberCodes") == "blank":
            cols_df, _cells = blank_number_codes(cols_df, {c: info["codes"] for c, info in codes.items()})
        needs_missing_handling = cols_df.isna().any().any()
        numeric_cols = cols_df.select_dtypes(include=[np.number])
        needs_zero_handling = (numeric_cols == 0).any().any() if not numeric_cols.empty else False
        if not needs_missing_handling and not needs_zero_handling:
            message = 'No blanks or zeros in the selected columns. Both options can stay at "Don\'t apply".'
        else:
            parts = []
            if needs_missing_handling:
                parts.append("blanks (missing values)")
            if needs_zero_handling:
                parts.append("zeros")
            message = (
                f"Found {' and '.join(parts)} in the selected columns. Select the columns to clean and the action."
            )
        # The page states what was found as a sentence, so it needs the numbers as
        # well as the flags: how many rows carry a blank, and which columns hold a zero.
        blank_rows = int(cols_df.isna().any(axis=1).sum())
        # Which columns of the whole file hold numbers. The stratify column can sit
        # outside the selection, and only a numeric column can be cut into bins.
        numeric_indices = [i for i, c in enumerate(df.columns) if pd.api.types.is_numeric_dtype(df[c])]
        zero_columns = (
            [str(c) for c in numeric_cols.columns[(numeric_cols == 0).any()]] if not numeric_cols.empty else []
        )
        return (
            {
                "needs_missing_handling": bool(needs_missing_handling),
                "needs_zero_handling": bool(needs_zero_handling),
                "blank_rows": blank_rows,
                "zero_columns": zero_columns,
                "number_codes": codes,
                "number_codes_note": describe_number_codes(codes),
                "numeric_columns": numeric_indices,
                "message": message,
                "ok": not (needs_missing_handling or needs_zero_handling),
            },
            200,
        )
    except Exception as e:
        logger.error("Error auto-detecting NaN/zeros: %s", e, exc_info=True)
        return ({"error": str(e)}, 500)


def handle_corr(
    store: dict,
    data: dict,
    user_vis_dir: Path,
    with_prefix_fn,
):
    """Return (response_dict, status_code). On error, response_dict has 'error' key."""
    if not data:
        return ({"error": "No data provided"}, 400)
    if "data" not in store:
        return ({"error": "No data uploaded. Upload a file first."}, 400)
    df = store["data"]
    drop_missing = data.get("dropMissing", "none")
    impute_strategy = data.get("imputeStrategy", "none")
    drop_zero = data.get("dropZero", "none")
    zero_handle = data.get("zeroHandle", "drop")
    if "colsIgnore" not in data:
        return ({"error": "Missing required field: colsIgnore"}, 400)
    if data["colsIgnore"] == "all":
        cols_names = df.columns
    else:
        try:
            cols_names = _selected_columns(df, data["colsIgnore"])
        except (KeyError, IndexError, TypeError) as e:
            logger.error("Error accessing column indices: %s", e, exc_info=True)
            return ({"error": "Invalid column indices provided."}, 400)
    df_corr = df[cols_names].select_dtypes(include="number")
    if df_corr.empty:
        return ({"error": "No numeric columns available for correlation matrices."}, 400)
    if impute_strategy in {"0", "0.01"}:
        impute_strategy = float(impute_strategy)
    if isinstance(zero_handle, str) and zero_handle in {"0", "0.01"}:
        zero_handle = float(zero_handle)
    # No target columns: preprocess_data does not fill a blank in a target column,
    # so a list of targets here left each blank in place for every fill setting.
    df_corr = preprocess_data(
        df=df_corr,
        target_cols=[],
        indicator_cols=df_corr.columns.tolist(),
        drop_missing=drop_missing,
        impute_strategy=impute_strategy,
        drop_zero=drop_zero,
        zero_handle=zero_handle,
    )
    if df_corr.empty:
        return ({"error": "No rows available after preprocessing for correlation matrices."}, 400)
    user_vis_dir.mkdir(parents=True, exist_ok=True)
    corr_methods = [
        ("Pearson Correlation", "pearson"),
        ("Spearman Correlation", "spearman"),
        ("Kendall Correlation", "kendall"),
    ]
    correlation_images = {}
    for title, method in corr_methods:
        correlation_image_path = user_vis_dir / f"correlation_{method}.png"
        corr_matrix = df_corr.corr(method=method)
        # The page shows this figure about 4 inches wide, so the figure is drawn at
        # that size and the text stays near 9 to 11 pt on screen. Values are printed
        # in the cells when the matrix is small enough to read them.
        n_cols = len(corr_matrix.columns)
        side = min(4.2 + 0.25 * max(n_cols - 6, 0), 7.0)
        with drawing():
            fig, ax = plt.subplots(figsize=(side, side))
            sns.heatmap(
                corr_matrix,
                ax=ax,
                cmap="vlag",
                center=0,
                vmin=-1,
                vmax=1,
                annot=n_cols <= 8,
                fmt=".2f",
                annot_kws={"fontsize": 9},
                linewidths=CORRELATION_HEATMAP_LINEWIDTH,
                linecolor="white",
                cbar_kws={"shrink": CORRELATION_CBAR_SHRINK},
            )
            ax.tick_params(labelsize=9 if n_cols <= 12 else 7)
            ax.set_title(title, fontsize=11)
            plt.tight_layout()
            fig.savefig(correlation_image_path, dpi=IMAGE_DPI)
            plt.close(fig)
        correlation_images[method] = with_prefix_fn(f"/user-visualizations/correlation_{method}.png")
    pdf_path = user_vis_dir / "correlation_matrices.pdf"
    pairplot_image = None
    with PdfPages(pdf_path) as pdf_pages:
        for title, method in corr_methods:
            corr_matrix = df_corr.corr(method=method)
            with drawing():
                fig, ax = plt.subplots(figsize=(7, 7))
                sns.heatmap(
                    corr_matrix,
                    ax=ax,
                    cmap="vlag",
                    center=0,
                    # More numbers than this cover each other, and drawing thousands of
                    # numbers held the graphics of other people for 11 s with 90 columns.
                    annot=len(corr_matrix.columns) <= MAX_ANNOTATED_COLUMNS,
                    fmt=".2f",
                    linewidths=CORRELATION_HEATMAP_LINEWIDTH,
                    linecolor="white",
                    cbar_kws={"shrink": 0.8},
                )
                ax.set_title(title)
                plt.tight_layout()
                pdf_pages.savefig(fig)
                plt.close(fig)
        numeric_columns = df_corr.columns.tolist()
        if len(numeric_columns) >= 2:
            x_col, y_col = numeric_columns[0], numeric_columns[1]
            pairplot_name = _pairplot_file(x_col, y_col)
            pairplot_path = user_vis_dir / pairplot_name
            with graphic("Pairplot", pairplot_path), drawing():
                grid = sns.pairplot(df_corr[[x_col, y_col]], diag_kind="hist", height=2.0)
                grid.savefig(pairplot_path, dpi=IMAGE_DPI)
                pdf_pages.savefig(grid.figure)
                plt.close(grid.figure)
            pairplot_image = with_prefix_fn(f"/user-visualizations/{pairplot_name}")
    xlsx_path = user_vis_dir / "correlation_matrices.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        # A column name such as "=1+1" is written as text, not as a formula.
        excel_table(df_corr.describe().T).to_excel(writer, sheet_name="Descriptive Statistics")
        for title, method in corr_methods:
            excel_table(df_corr.corr(method=method)).to_excel(writer, sheet_name=title)
        add_about_sheet(writer.book, table_facts(data_record(store)))
        style_workbook(writer.book)
    selected_columns = list(df_corr.columns)
    descriptive_stats = []
    if selected_columns:
        stats_df = df_corr[selected_columns].describe(percentiles=[0.25, 0.5, 0.75, 1.0]).T
        stats_df = (
            stats_df.rename(
                columns={
                    "count": "n",
                    "min": "min",
                    "max": "max",
                    "mean": "mean",
                    "std": "std",
                    "25%": "25",
                    "50%": "50",
                    "75%": "75",
                    "100%": "100",
                }
            )
            .reset_index()
            .rename(columns={"index": "column"})
        )
        stats_df["column"] = stats_df["column"].astype(str)
        stats_df = stats_df[["column", "n", "min", "max", "mean", "std", "25", "50", "75", "100"]]
        # Six decimals rather than four: four hid every centered column of the
        # diabetes example (means printed as -0.0). Adding 0.0 turns a rounded
        # negative zero into 0.0.
        value_cols = [c for c in stats_df.columns if c != "column"]
        stats_df[value_cols] = stats_df[value_cols].astype(float).round(DESCRIPTIVE_DECIMALS) + 0.0
        descriptive_stats = stats_df.to_dict(orient="records")
    numeric_columns = df_corr.columns.tolist()
    return (
        {
            "correlation_image": correlation_images.get("pearson"),
            "correlation_images": correlation_images,
            "descriptive_stats": descriptive_stats,
            "numeric_columns": numeric_columns,
            "pairplot_image": pairplot_image,
        },
        200,
    )


def handle_pairplot(
    store: dict,
    data: dict,
    user_vis_dir: Path,
    with_prefix_fn,
):
    """Return (response_dict, status_code). On error, response_dict has 'error' key."""
    if not data:
        return ({"error": "No data provided"}, 400)
    if "data" not in store:
        return ({"error": "No data uploaded. Upload a file first."}, 400)
    if "colsIgnore" not in data:
        return ({"error": "Missing required field: colsIgnore"}, 400)
    df = store["data"]
    x_col = data.get("x")
    y_col = data.get("y")
    drop_missing = data.get("dropMissing", "none")
    impute_strategy = data.get("imputeStrategy", "none")
    drop_zero = data.get("dropZero", "none")
    zero_handle = data.get("zeroHandle", "drop")
    if not x_col or not y_col:
        return ({"error": "Missing required fields: x, y"}, 400)
    df_numeric = df.select_dtypes(include="number")
    if df_numeric.empty:
        return ({"error": "No numeric columns available for pairplot."}, 400)
    if impute_strategy in {"0", "0.01"}:
        impute_strategy = float(impute_strategy)
    if isinstance(zero_handle, str) and zero_handle in {"0", "0.01"}:
        zero_handle = float(zero_handle)
    df_numeric = preprocess_data(
        df=df_numeric,
        target_cols=[],
        indicator_cols=df_numeric.columns.tolist(),
        drop_missing=drop_missing,
        impute_strategy=impute_strategy,
        drop_zero=drop_zero,
        zero_handle=zero_handle,
    )
    if df_numeric.empty:
        return ({"error": "No rows available after preprocessing for pairplot."}, 400)
    if x_col not in df_numeric.columns or y_col not in df_numeric.columns:
        return ({"error": "Selected columns are not available for pairplot."}, 400)
    pairplot_name = _pairplot_file(x_col, y_col)
    pairplot_path = user_vis_dir / pairplot_name
    # The same column in X and Y is one variable: a histogram. Selecting it twice
    # built a frame with a duplicated column name, which seaborn rejects.
    columns = [x_col] if x_col == y_col else [x_col, y_col]
    with graphic("Pairplot", pairplot_path), drawing():
        grid = sns.pairplot(df_numeric[columns], diag_kind="hist", height=2.0)
        grid.savefig(pairplot_path, dpi=150)
        plt.close(grid.figure)
    return (
        {"pairplot_image": with_prefix_fn(f"/user-visualizations/{pairplot_name}")},
        200,
    )


def _held_output(user_vis_dir: Path, names, what: str) -> str | None:
    """A message when a file that the request replaces is open in another program, or None.

    On Windows a spreadsheet program keeps an open file locked, and a write to the
    file fails with "[Errno 13] Permission denied".
    """
    for name in names:
        if file_is_held(user_vis_dir / name):
            return _held_message(name, what)
    return None


def _held_message(name: str, what: str) -> str:
    return (
        f"The file {name} of the earlier {what} is open in another program. "
        f"DiGiTerra cannot replace an open file. Close the file, then plot the {what} again."
    )


SAMPLE_MAP_METHODS = ("pca", "tsne")
SAMPLE_MAP_LOADING_ROWS = 8


def _quoted(names) -> str:
    """Column names in quotes. The page draws a quoted column name as a badge."""
    return ", ".join(f"'{name}'" for name in names)


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _no_number(columns: list) -> str:
    one = len(columns) == 1
    return (
        f"{_count(len(columns), 'column has', 'columns have')} no number and "
        f"{'is' if one else 'are'} not on the map: {_quoted(columns[:10])}."
    )


def _count(n: int, one: str, many: str) -> str:
    return f"{n:,} {one if n == 1 else many}"


def handle_sample_map(
    store: dict,
    data: dict,
    user_vis_dir: Path,
    with_prefix_fn,
):
    """Draw the rows of the file as a PCA or t-SNE map. Return (response_dict, status_code)."""
    from python_scripts.plotting.plot_sample_map import (
        MAX_DRAWN_ROWS,
        MAX_TSNE_ROWS,
        MIN_ROWS,
        color_values,
        default_perplexity,
        draw_sample_map,
        pca_coordinates,
        sample_map_table,
        tsne_coordinates,
    )
    from python_scripts.preprocessing.holdout_rows import file_row, table_file_rows

    if not data:
        return ({"error": "No data provided"}, 400)
    if "data" not in store:
        return ({"error": "No data uploaded. Upload a file first."}, 400)
    if "colsIgnore" not in data:
        return ({"error": "Missing required field: colsIgnore"}, 400)
    method = str(data.get("method", "pca")).lower()
    if method not in SAMPLE_MAP_METHODS:
        return ({"error": "The map type must be pca or tsne."}, 400)
    df = store["data"]
    if data["colsIgnore"] == "all":
        cols_names = df.columns
    else:
        try:
            cols_names = _selected_columns(df, data["colsIgnore"])
        except (KeyError, IndexError, TypeError):
            return ({"error": "Invalid column indices provided."}, 400)
    color_by = data.get("colorBy")
    color_by = None if color_by in (None, "") else str(color_by)
    names = {str(c): c for c in df.columns}
    if color_by is not None and color_by not in names:
        return ({"error": f"The color column '{color_by}' is not in the file."}, 400)
    # No seed: t-SNE starts from the PCA coordinates. A seed: t-SNE starts from random positions.
    seed = None
    if method == "tsne" and data.get("seed") not in (None, ""):
        raw_seed = data.get("seed")
        try:
            if isinstance(raw_seed, bool) or float(raw_seed) != int(float(raw_seed)):
                raise ValueError
            seed = int(float(raw_seed))
        except (TypeError, ValueError, OverflowError):
            return ({"error": "The seed must be a whole number."}, 400)
        if not 0 <= seed <= 2**32 - 1:
            return ({"error": "The seed must be between 0 and 4294967295."}, 400)

    drop_missing = data.get("dropMissing", "none")
    impute_strategy = data.get("imputeStrategy", "none")
    drop_zero = data.get("dropZero", "none")
    zero_handle = data.get("zeroHandle", "drop")
    if impute_strategy in {"0", "0.01"}:
        impute_strategy = float(impute_strategy)
    if isinstance(zero_handle, str) and zero_handle in {"0", "0.01"}:
        zero_handle = float(zero_handle)
    numeric = df[cols_names].select_dtypes(include="number")
    # The color column does not change the map columns, so a change of the color
    # changes no coordinate. Columns to explore sets the map columns.
    map_columns = list(numeric.columns)
    # A column without a number would remove each row, so the column is left out and named.
    values = numeric[map_columns].to_numpy(dtype=float) if map_columns else np.empty((len(df), 0))
    has_number = np.isfinite(values).any(axis=0)
    empty_columns = [str(c) for c, ok in zip(map_columns, has_number, strict=True) if not ok]
    map_columns = [c for c, ok in zip(map_columns, has_number, strict=True) if ok]
    if len(map_columns) < 2:
        message = "The map needs 2 or more numeric columns."
        if empty_columns:
            message += f" {_no_number(empty_columns)}"
        return ({"error": message}, 400)
    names_out = [f"sample_map_{method}.png", f"sample_map_{method}_coordinates.csv"]
    if method == "pca":
        names_out.append("sample_map_pca_weights.csv")
    held = _held_output(user_vis_dir, names_out, "map")
    if held:
        return ({"error": held}, 400)
    # No target columns: preprocess_data does not fill a target, and the map has none.
    cleaned = preprocess_data(
        df=numeric[map_columns],
        target_cols=[],
        indicator_cols=map_columns,
        drop_missing=drop_missing,
        impute_strategy=impute_strategy,
        drop_zero=drop_zero,
        zero_handle=zero_handle,
    )
    Z, info = sample_map_table(cleaned, map_columns)
    if Z.shape[1] < 2:
        message = "The map needs 2 or more numeric columns with more than one value."
        if len(Z) == 0:
            message = "No row is left for the map because each row has a blank in a map column."
        elif info["constant_columns"]:
            message += f" These columns have one value: {_quoted(info['constant_columns'][:10])}."
        return ({"error": message}, 400)
    if len(Z) < MIN_ROWS:
        return ({"error": f"The map needs {MIN_ROWS} or more rows without a blank in the map columns."}, 400)

    n_complete = len(Z)
    sampled = False
    text = []
    user_vis_dir.mkdir(parents=True, exist_ok=True)
    result = {"method": method, "seed": seed}
    if method == "pca":
        coords, ratio, components = pca_coordinates(Z)
        x_label = f"PC1 ({_percent(ratio[0])} of variance)"
        y_label = f"PC2 ({_percent(ratio[1])} of variance)"
        title = (
            f"PCA map of {_count(len(Z), 'sample', 'samples')}\n"
            f"Principal components of {Z.shape[1]} standardized numeric columns"
        )
        together = ratio[0] + ratio[1]
        loadings = pd.DataFrame({"column": info["columns"], "PC1": components[0], "PC2": components[1]})
        order = loadings[["PC1", "PC2"]].abs().max(axis=1).sort_values(ascending=False, kind="stable").index
        loadings = loadings.loc[order].reset_index(drop=True)
        text_cells_as_text(loadings).to_csv(user_vis_dir / "sample_map_pca_weights.csv", index=False)
        shown = loadings.head(SAMPLE_MAP_LOADING_ROWS)
        result["pca"] = {
            "explained": [float(ratio[0]), float(ratio[1])],
            "together": float(together),
            "weights": [
                {"column": str(r.column), "pc1": round(float(r.PC1), 3), "pc2": round(float(r.PC2), 3)}
                for r in shown.itertuples()
            ],
            "weights_total": int(len(loadings)),
            "weights_file": "sample_map_pca_weights.csv",
        }
        text.append(
            f"The map shows {_count(len(Z), 'sample', 'samples')} on the first two principal components "
            f"of {Z.shape[1]} standardized numeric columns."
        )
        text.append(
            f"PC1 has {_percent(ratio[0])} of the variance and PC2 has {_percent(ratio[1])}. "
            f"The two axes together have {_percent(together)}."
        )
        if together < 0.5:
            text.append(
                "The two axes show less than half of the variance, "
                "and samples that are close on the map can differ in the other directions."
            )
        text.append(
            "The table lists the weight of each column on each axis. "
            "A column with a large positive or negative weight moves a sample far along that axis."
        )
        perplexity = None
    else:
        if len(Z) > MAX_TSNE_ROWS:
            pick = np.sort(np.random.default_rng(seed or 0).choice(len(Z), MAX_TSNE_ROWS, replace=False))
            Z = Z.iloc[pick]
            sampled = True
        raw = data.get("perplexity")
        if raw in (None, ""):
            perplexity = default_perplexity(len(Z))
        else:
            try:
                perplexity = float(raw)
            except (TypeError, ValueError):
                return ({"error": "The perplexity must be a number."}, 400)
            if not np.isfinite(perplexity) or perplexity < 1 or perplexity >= len(Z):
                return (
                    {
                        "error": f"The perplexity must be 1 or more and less than the number of samples "
                        f"on the map ({len(Z):,})."
                    },
                    400,
                )
        try:
            coords, kl = tsne_coordinates(Z, perplexity, seed)
        except Exception as e:
            logger.error("t-SNE map failed: %s", e, exc_info=True)
            return ({"error": f"The t-SNE map was not computed: {e}"}, 500)
        x_label, y_label = "t-SNE 1", "t-SNE 2"
        start = "start from PCA" if seed is None else f"random start with seed {seed}"
        title = (
            f"t-SNE map of {_count(len(Z), 'sample', 'samples')} from {Z.shape[1]} standardized numeric columns\n"
            f"Perplexity {perplexity:g}, {start}"
        )
        result["tsne"] = {
            "perplexity": float(perplexity),
            "start": "pca" if seed is None else "random",
            "kl_divergence": kl,
            "rows": int(len(Z)),
        }
        text.append(
            f"The map shows {_count(len(Z), 'sample', 'samples')} from {Z.shape[1]} standardized numeric columns, "
            f"with perplexity {perplexity:g}."
        )
        if seed is None:
            text.append("t-SNE started from the PCA map. A repeat with this data and perplexity gives the same map.")
        else:
            text.append(f"t-SNE started from random positions with seed {seed}.")
        if sampled:
            text.append(f"The map uses {MAX_TSNE_ROWS:,} of {n_complete:,} samples, selected at random.")
        text.append("Samples that are close on the map have similar values in the map columns.")
        text.append("The distance between two groups and the size of a group have no meaning on a t-SNE map.")
        text.append(
            "The map changes with the perplexity and with a seed. "
            "A group that stays together for several values is more likely a property of the data."
        )
        text.append("The map has no tick values because the axes have no units.")

    color_kind, color, color_note = "none", None, ""
    if color_by is not None:
        color_kind, color, reason = color_values(df[names[color_by]].reindex(Z.index))
        if color_kind == "none":
            color = None
            color_note = f"The column '{color_by}' {reason}. The map has no color."
        else:
            if color_by in info["columns"]:
                text.append(f"The color column '{color_by}' is also a map column, and the map uses its values.")
            blank = int(color.isna().sum())
            if blank:
                text.append(f"{_count(blank, 'sample has', 'samples have')} no value in '{color_by}' and are gray.")
    if color_note:
        text.append(color_note)
    left_out = int(len(df) - n_complete)
    if left_out:
        text.append(
            f"{_count(left_out, 'row is', 'rows are')} not on the map because of a blank in a map column "
            f"or the settings under Blanks and zeros."
        )
    if info["constant_columns"]:
        text.append(
            f"{_count(len(info['constant_columns']), 'column has', 'columns have')} one value and "
            f"{'is' if len(info['constant_columns']) == 1 else 'are'} not on the map: "
            f"{_quoted(info['constant_columns'][:10])}."
        )
    if empty_columns:
        text.append(_no_number(empty_columns))
    if len(Z) > MAX_DRAWN_ROWS:
        text.append(
            f"The figure plots {MAX_DRAWN_ROWS:,} samples selected at random, and the file of coordinates has all."
        )

    # The page shows the summary under the figure and the other sentences in a closed region.
    if method == "pca":
        summary = f"PC1 has {_percent(ratio[0])} of the variance and PC2 has {_percent(ratio[1])}."
    else:
        summary = "The distance between two groups and the size of a group have no meaning on a t-SNE map."
    if color_note:
        summary = f"{summary} {color_note}"

    image_name = f"sample_map_{method}.png"
    draw_sample_map(
        coords,
        user_vis_dir / image_name,
        title,
        x_label,
        y_label,
        color_kind=color_kind,
        color=color,
        color_name=color_by or "",
        hide_ticks=method == "tsne",
        seed=seed or 0,
    )
    axis = ("PC1", "PC2") if method == "pca" else ("tSNE1", "tSNE2")
    listed = table_file_rows(store, len(df))
    table = pd.DataFrame({"File row": [file_row(label, listed) for label in Z.index]})
    table[axis[0]] = coords[:, 0]
    table[axis[1]] = coords[:, 1]
    if color_by is not None:
        table[color_by] = df[names[color_by]].reindex(Z.index).to_numpy()
    coordinates_name = f"sample_map_{method}_coordinates.csv"
    text_cells_as_text(table).to_csv(user_vis_dir / coordinates_name, index=False)

    result.update(
        {
            "image": with_prefix_fn(f"/user-visualizations/{image_name}"),
            "image_file": image_name,
            "coordinates_file": coordinates_name,
            "rows": int(len(Z)),
            "rows_complete": int(n_complete),
            "rows_left_out": left_out,
            "columns": info["columns"],
            "constant_columns": info["constant_columns"],
            "empty_columns": empty_columns,
            "color_by": color_by if color_kind != "none" else None,
            "color_kind": color_kind,
            "summary": summary,
            "text": text,
        }
    )
    return (result, 200)

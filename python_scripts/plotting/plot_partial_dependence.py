#!/usr/bin/env python

"""
Partial Dependence Plot (PDP) and Individual Conditional Expectation (ICE) plotting
using scikit-learn's PartialDependenceDisplay.
"""

import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FixedFormatter, FixedLocator, MaxNLocator
from sklearn.inspection import PartialDependenceDisplay

from python_scripts.config import VIS_DIR
from python_scripts.plotting.graphics_pdf import title_model
from python_scripts.plotting.plot_style import drawing, legend_name


def _feature_in_data_units(x_scaler, name):
    """A function from scaled values of one feature to the units of the data, or None.

    Every scaler DiGiTerra offers transforms one column at a time, so the inverse of
    one column does not depend on the others. Returns None when the scaler does not
    know the column, and the axis then keeps the scaled values.
    """
    columns = getattr(x_scaler, "feature_names_in_", None)
    if x_scaler is None or columns is None:
        return None
    columns = [str(c) for c in columns]
    if str(name) not in columns:
        return None
    j = columns.index(str(name))

    def convert(values):
        rows = np.zeros((len(values), len(columns)))
        rows[:, j] = values
        return np.asarray(x_scaler.inverse_transform(rows), dtype=float)[:, j]

    return convert


def _target_in_data_units(y_scaler):
    """A function from scaled predictions to the units of the target, or None.

    Returns None when no target scaler was fitted or the scaler holds more than one
    target, and the axis then keeps the values the model returns.
    """
    if y_scaler is None or getattr(y_scaler, "n_features_in_", None) != 1:
        return None

    def convert(values):
        column = np.asarray(values, dtype=float).reshape(-1, 1)
        return np.asarray(y_scaler.inverse_transform(column), dtype=float)[:, 0]

    return convert


# Points along an axis at which the scaler is asked. Between two of them a line is used.
_POINTS_ALONG_AN_AXIS = 513


def _round_ticks(axis, convert, n_ticks: int) -> bool:
    """Put the ticks of a scaled axis at round values of the data. False when that is not possible.

    With ticks at round scaled values, the labels in data units were uneven numbers such
    as 110, 129 and 148.
    """
    low, high = axis.get_view_interval()
    scaled = np.linspace(low, high, _POINTS_ALONG_AN_AXIS)
    try:
        data = np.asarray(convert(scaled), dtype=float)
    except Exception:
        return False
    if not np.isfinite(data).all() or data[0] == data[-1]:
        return False
    if data[0] > data[-1]:
        scaled, data = scaled[::-1], data[::-1]
    if (np.diff(data) < 0).any():
        return False
    values = MaxNLocator(nbins=n_ticks, steps=[1, 2, 2.5, 5, 10]).tick_values(data[0], data[-1])
    values = values[(values >= data[0]) & (values <= data[-1])]
    if not len(values):
        return False
    axis.set_major_locator(FixedLocator(np.interp(values, data, scaled)))
    axis.set_major_formatter(FixedFormatter([f"{value:.6g}" for value in values]))
    return True


def label_panels(disp, x_scaler=None, y_scaler=None) -> bool:
    """Name the feature under every panel, and show its axis in the units of the data.

    Returns True when at least one axis was converted through the scaler.
    """
    converted = False
    axes = np.ravel(disp.axes_)
    names = [disp.feature_names[f[0]] for f in disp.features]
    target_units = _target_in_data_units(y_scaler)
    for ax, name in zip([a for a in axes if a is not None], names, strict=False):
        ax.set_xlabel(str(name))
        ax.xaxis.label.set_visible(True)
        ax.tick_params(axis="x", labelbottom=True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        feature_units = _feature_in_data_units(x_scaler, name)
        if feature_units is not None and _round_ticks(ax.xaxis, feature_units, 4):
            converted = True
        if target_units is not None and _round_ticks(ax.yaxis, target_units, 6):
            ax.tick_params(axis="y", labelleft=True)
    if type(y_scaler).__name__ == "LogTarget" and target_units is not None:
        # The curve is the mean of the log predictions, shown in data units. That value
        # is the geometric mean of the predictions, which is below their arithmetic mean.
        disp.figure_.supylabel("Geometric mean of the predictions (units of the data)", fontsize=10)
    return converted


# With more classes than this, the lines and the legend cover the panels.
MAX_CLASS_LINES = 20


def _add_class_lines(disp, class_names):
    """Draw the line of every class in each panel, with one legend for the figure.

    The values of all classes are in the display. Its own plot shows the first class.
    """
    shown = min(len(class_names), MAX_CLASS_LINES)
    colors = plt.get_cmap("tab10" if shown <= 10 else "tab20")
    lines = []
    for ax, own, values in zip(np.ravel(disp.axes_), np.ravel(disp.lines_), disp.pd_results, strict=False):
        own.remove()
        lines = [
            ax.plot(values["grid_values"][0], values["average"][k], color=colors(k), linewidth=1.6)[0]
            for k in range(shown)
        ]
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
    title = "Class" if shown == len(class_names) else f"Class (first {shown} of {len(class_names)})"
    disp.figure_.legend(
        lines,
        [legend_name(name) for name in class_names[:shown]],
        title=title,
        loc="outside lower center",
        ncols=min(shown, 5),
        fontsize=9,
        title_fontsize=9,
        frameon=False,
    )


def plot_partial_dependence(
    estimator,
    X,
    features,
    model_name,
    pdf_pages=None,
    sample_weight=None,
    categorical_features=None,
    feature_names=None,
    target=None,
    response_method="auto",
    n_cols=3,
    grid_resolution=100,
    percentiles=(0.05, 0.95),
    method="auto",
    n_jobs=None,
    verbose=0,
    kind="average",
    centered=False,
    subsample=1000,
    random_state=None,
    file_suffix="",
    label_suffix="",
    x_scaler=None,
    y_scaler=None,
    class_names=None,
    **kwargs,
):
    """
    Plot partial dependence plots using scikit-learn's PartialDependenceDisplay.from_estimator.

    Args:
        estimator: Fitted estimator object
        X: Input data (used to generate grid and complement features)
        features: List of feature indices or names for PDPs
        model_name: Name of the model
        pdf_pages: PdfPages object for saving to PDF (optional)
        sample_weight: Sample weights
        categorical_features: Indicates categorical features
        feature_names: Name of each feature
        target: In multiclass/multioutput, specifies class/task
        response_method: {'auto', 'predict_proba', 'decision_function'}
        n_cols: Maximum number of columns in grid plot
        grid_resolution: Number of equally spaced points on axes
        percentiles: Lower and upper percentile for PDP axes
        method: {'auto', 'recursion', 'brute'}
        n_jobs: Number of CPUs to use
        verbose: Verbose output
        kind: {'average', 'individual', 'both'}
        centered: Whether to center ICE and PD lines at origin
        subsample: Sampling for ICE curves
        random_state: Random state
        file_suffix: Suffix for filename
        label_suffix: Suffix for plot title
        x_scaler: The fitted feature scaler; when given, each x axis shows the units of the data
        y_scaler: The fitted target scaler of a regression; when given, each y axis shows target units
        class_names: The classes in the order of the model; with three or more, each panel has a line for each class
        **kwargs: Additional keyword arguments

    Returns:
        PartialDependenceDisplay object
    """
    # One axis for each feature, in a grid with room under every panel for its name.
    # The display's own grid leaves no room there, and a lower panel covers the name.
    n_panels = len(features)
    grid_cols = max(1, min(int(n_cols), n_panels))
    grid_rows = int(np.ceil(n_panels / grid_cols))
    size = (3.6 * grid_cols, 3.1 * grid_rows)

    lines_for = list(class_names) if class_names is not None and len(class_names) > 2 and kind == "average" else None
    if lines_for and target is None:
        # The library asks for one class. It returns the values of all of them.
        target = list(estimator.classes_)[0]

    # The model predicts many times here, so the values are computed before the drawing step.
    # The display always draws, and this first figure belongs to no pyplot list and is dropped.
    first = Figure(figsize=size)
    # Create display from estimator
    disp = PartialDependenceDisplay.from_estimator(
        estimator,
        X,
        features,
        ax=[first.add_subplot(1, n_panels, i + 1) for i in range(n_panels)],
        sample_weight=sample_weight,
        categorical_features=categorical_features,
        feature_names=feature_names,
        target=target,
        response_method=response_method,
        n_cols=n_cols,
        grid_resolution=grid_resolution,
        percentiles=percentiles,
        method=method,
        n_jobs=n_jobs,
        verbose=verbose,
        kind=kind,
        centered=centered,
        subsample=subsample,
        random_state=random_state,
        **kwargs,
    )

    with drawing():
        _draw_partial_dependence(
            disp,
            (grid_rows, grid_cols),
            size,
            n_cols,
            centered,
            model_name,
            pdf_pages,
            file_suffix,
            label_suffix,
            x_scaler,
            y_scaler,
            lines_for,
            **kwargs,
        )
    return disp


def _draw_partial_dependence(
    disp,
    shape,
    size,
    n_cols,
    centered,
    model_name,
    pdf_pages,
    file_suffix,
    label_suffix,
    x_scaler,
    y_scaler,
    class_names,
    **kwargs,
):
    """Draw the computed curves into a figure with one panel for each feature, and save it."""
    n_panels = len(disp.features)
    limits = None
    if class_names:
        size = (size[0], size[1] + 0.35 + 0.22 * np.ceil(min(len(class_names), MAX_CLASS_LINES) / 5))
        values = [np.asarray(panel["average"])[: len(class_names)] for panel in disp.pd_results]
        low, high = min(v.min() for v in values), max(v.max() for v in values)
        margin = 0.05 * (high - low) or 0.05
        limits = {1: (low - margin, high + margin)}
    fig, grid = plt.subplots(*shape, figsize=size, squeeze=False, constrained_layout=True)
    panel_axes = list(grid.ravel())
    for extra in panel_axes[n_panels:]:
        extra.remove()
    disp.plot(ax=panel_axes[:n_panels], n_cols=n_cols, centered=centered, pdp_lim=limits, **kwargs)
    if class_names:
        _add_class_lines(disp, class_names)

    label_panels(disp, x_scaler, y_scaler)

    # Add title
    title_base = f"{title_model(model_name)} | Partial Dependence Plot"
    title_with_label = f"{title_base} {label_suffix}" if label_suffix else title_base
    if disp.figure_ is not None:
        disp.figure_.suptitle(title_with_label, fontsize=14)

    # Save to file
    plot_filename = f"partial_dependence{file_suffix}.png"
    plot_path = VIS_DIR / plot_filename
    if disp.figure_ is not None:
        disp.figure_.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor="white")
        import logging

        logger = logging.getLogger(__name__)
        logger.debug(f"Partial dependence plot saved to {plot_path}")

        # Save to PDF if provided
        if pdf_pages is not None:
            pdf_pages.savefig(disp.figure_, bbox_inches="tight", facecolor="white")
        plt.close(disp.figure_)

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
from matplotlib.ticker import FuncFormatter, MaxNLocator
from sklearn.inspection import PartialDependenceDisplay

from python_scripts.config import VIS_DIR
from python_scripts.plotting.plot_style import drawing


def _original_units_formatter(x_scaler, name):
    """A tick formatter that shows a scaled feature value in the units of the data.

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

    def _format(value, _pos):
        row = np.zeros((1, len(columns)))
        row[0, j] = value
        try:
            return f"{float(x_scaler.inverse_transform(row)[0, j]):.3g}"
        except Exception:
            return f"{value:.3g}"

    return FuncFormatter(_format)


def _target_units_formatter(y_scaler):
    """A tick formatter that shows a scaled prediction in the units of the target.

    Returns None when no target scaler was fitted or the scaler holds more than one
    target, and the axis then keeps the values the model returns.
    """
    if y_scaler is None or getattr(y_scaler, "n_features_in_", None) != 1:
        return None

    def _format(value, _pos):
        try:
            return f"{float(y_scaler.inverse_transform(np.array([[value]]))[0, 0]):.3g}"
        except Exception:
            return f"{value:.3g}"

    return FuncFormatter(_format)


def label_panels(disp, x_scaler=None, y_scaler=None) -> bool:
    """Name the feature under every panel, and show its axis in the units of the data.

    Returns True when at least one axis was converted through the scaler.
    """
    converted = False
    axes = np.ravel(disp.axes_)
    names = [disp.feature_names[f[0]] for f in disp.features]
    for ax, name in zip([a for a in axes if a is not None], names, strict=False):
        ax.set_xlabel(str(name))
        ax.xaxis.label.set_visible(True)
        ax.tick_params(axis="x", labelbottom=True)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        formatter = _original_units_formatter(x_scaler, name)
        if formatter is not None:
            ax.xaxis.set_major_formatter(formatter)
            converted = True
        target_formatter = _target_units_formatter(y_scaler)
        if target_formatter is not None:
            ax.yaxis.set_major_formatter(target_formatter)
            ax.tick_params(axis="y", labelleft=True)
    if type(y_scaler).__name__ == "LogTarget" and _target_units_formatter(y_scaler) is not None:
        # The curve is the mean of the log predictions, shown in data units. That value
        # is the geometric mean of the predictions, which is below their arithmetic mean.
        disp.figure_.supylabel("Geometric mean of the predictions (units of the data)", fontsize=10)
    return converted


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
            **kwargs,
        )
    return disp


def _draw_partial_dependence(
    disp, shape, size, n_cols, centered, model_name, pdf_pages, file_suffix, label_suffix, x_scaler, y_scaler, **kwargs
):
    """Draw the computed curves into a figure with one panel for each feature, and save it."""
    n_panels = len(disp.features)
    fig, grid = plt.subplots(*shape, figsize=size, squeeze=False, constrained_layout=True)
    panel_axes = list(grid.ravel())
    for extra in panel_axes[n_panels:]:
        extra.remove()
    disp.plot(ax=panel_axes[:n_panels], n_cols=n_cols, centered=centered, **kwargs)

    label_panels(disp, x_scaler, y_scaler)

    # Add title
    title_base = f"{model_name} | Partial Dependence Plot"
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

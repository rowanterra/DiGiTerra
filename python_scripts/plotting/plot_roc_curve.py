#!/usr/bin/env python

"""
ROC Curve plotting using scikit-learn's RocCurveDisplay.
"""

import logging
import re

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay

from python_scripts.config import VIS_DIR
from python_scripts.plotting.graphics_pdf import title_model
from python_scripts.plotting.plot_style import drawing

logger = logging.getLogger(__name__)


def _finite_metric(x):
    """True if x is a finite scalar (not None, not NaN, not inf)."""
    if x is None:
        return False
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _finalize_roc_figure(disp, default_legend_name: str):
    """Strip invalid AUC from legend labels and give axes room so y-label is not clipped."""
    if disp.ax_ is None:
        return
    leg = disp.ax_.get_legend()
    if leg is not None:
        for text in leg.get_texts():
            s = text.get_text()
            if "nan" in s.lower():
                cleaned = re.sub(
                    r"\s*\([^)]*AUC\s*=\s*nan[^)]*\)",
                    "",
                    s,
                    flags=re.IGNORECASE,
                ).strip()
                text.set_text(cleaned if cleaned else default_legend_name)
    if disp.figure_ is not None:
        disp.figure_.set_size_inches(7.0, 5.75)
        disp.figure_.tight_layout()
        disp.figure_.subplots_adjust(left=0.16, bottom=0.14)


def binary_scores(estimator, X, pos_label=None, response_method="auto"):
    """(scores of the positive class, positive class) of a classifier with two classes."""
    classes = list(estimator.classes_)
    if len(classes) != 2:
        raise ValueError(f"The curve needs a classifier with two classes, and this one has {len(classes)}.")
    if pos_label is None:
        pos_label = classes[1]
    if pos_label not in classes:
        raise ValueError(f"pos_label={pos_label!r} is not a class of the model.")
    if response_method != "decision_function" and hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(X))[:, classes.index(pos_label)], pos_label
    scores = np.asarray(estimator.decision_function(X)).ravel()
    return (scores if pos_label == classes[1] else -scores), pos_label


@drawing()
def plot_roc_curve(
    y_true,
    y_score,
    model_name,
    pdf_pages=None,
    sample_weight=None,
    drop_intermediate=True,
    pos_label=None,
    name=None,
    ax=None,
    plot_chance_level=False,
    despine=False,
    file_suffix="",
    label_suffix="",
    **kwargs,
):
    """
    Plot ROC curve using scikit-learn's RocCurveDisplay.from_predictions.

    Args:
        y_true: True binary labels
        y_score: Target scores (probability estimates or decision function output)
        model_name: Name of the model
        pdf_pages: PdfPages object for saving to PDF (optional)
        sample_weight: Sample weights
        drop_intermediate: Whether to drop intermediate thresholds
        pos_label: The class considered as the positive class
        name: Name of ROC curve for legend labeling
        ax: Axes object to plot on
        plot_chance_level: Whether to plot the chance level
        despine: Whether to remove the top and right spines
        file_suffix: Suffix for filename
        label_suffix: Suffix for plot title
        **kwargs: Additional keyword arguments passed to matplotlib plot function

    Returns:
        RocCurveDisplay object
    """
    # Create display from predictions
    disp = RocCurveDisplay.from_predictions(
        y_true,
        y_score,
        sample_weight=sample_weight,
        drop_intermediate=drop_intermediate,
        pos_label=pos_label,
        name=name or model_name,
        ax=ax,
        plot_chance_level=plot_chance_level,
        despine=despine,
        **kwargs,
    )

    # Add title (NaN is not None — only show AUC when finite)
    roc_auc = getattr(disp, "roc_auc", None)
    title_base = f"{title_model(model_name)} | ROC Curve"
    if _finite_metric(roc_auc):
        title_base += f" (AUC = {float(roc_auc):.3f})"
    elif roc_auc is not None:
        logger.debug("ROC AUC non-finite or invalid; omitting from title")
    title_with_label = f"{title_base} {label_suffix}" if label_suffix else title_base
    if disp.ax_ is not None:
        disp.ax_.set_title(title_with_label, fontsize=14, pad=20)

    _finalize_roc_figure(disp, name or model_name)

    # Save to file
    plot_filename = f"roc_curve{file_suffix}.png"
    plot_path = VIS_DIR / plot_filename
    if disp.figure_ is not None:
        disp.figure_.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor="white")
        logger.debug("ROC curve plot saved to %s", plot_path)

        # Save to PDF if provided
        if pdf_pages is not None:
            pdf_pages.savefig(disp.figure_, bbox_inches="tight", facecolor="white")
        # Avoid leaking figures into later plots (e.g. SHAP) when we own the figure
        if ax is None:
            plt.close(disp.figure_)

    return disp


def plot_roc_curve_from_estimator(
    estimator,
    X,
    y,
    model_name,
    pdf_pages=None,
    sample_weight=None,
    drop_intermediate=True,
    response_method="auto",
    pos_label=None,
    name=None,
    ax=None,
    plot_chance_level=False,
    despine=False,
    file_suffix="",
    label_suffix="",
    **kwargs,
):
    """
    Plot ROC curve of a classifier with two classes.

    Args:
        estimator: Fitted classifier
        X: Input values
        y: Target values
        model_name: Name of the model
        pdf_pages: PdfPages object for saving to PDF (optional)
        sample_weight: Sample weights
        drop_intermediate: Whether to drop intermediate thresholds
        response_method: {'predict_proba', 'decision_function', 'auto'}
        pos_label: The class considered as the positive class
        name: Name of ROC curve for legend labeling
        ax: Axes object to plot on
        plot_chance_level: Whether to plot the chance level
        despine: Whether to remove the top and right spines
        file_suffix: Suffix for filename
        label_suffix: Suffix for plot title
        **kwargs: Additional keyword arguments passed to matplotlib plot function

    Returns:
        RocCurveDisplay object
    """
    # The model predicts here, before the drawing step of plot_roc_curve().
    scores, pos_label = binary_scores(estimator, X, pos_label, response_method)
    return plot_roc_curve(
        y,
        scores,
        model_name,
        pdf_pages=pdf_pages,
        sample_weight=sample_weight,
        drop_intermediate=drop_intermediate,
        pos_label=pos_label,
        name=name,
        ax=ax,
        plot_chance_level=plot_chance_level,
        despine=despine,
        file_suffix=file_suffix,
        label_suffix=label_suffix,
        **kwargs,
    )

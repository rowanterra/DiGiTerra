"""Plot bundles for regression, classification, and clustering (export_plots and helpers)."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from sklearn.calibration import CalibrationDisplay
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    silhouette_samples,
)
from sklearn.preprocessing import label_binarize

from python_scripts.config import VIS_DIR
from python_scripts.plotting.graphics_pdf import title_model
from python_scripts.plotting.plot_partial_dependence import plot_partial_dependence
from python_scripts.plotting.plot_precision_recall_curve import plot_precision_recall_curve
from python_scripts.plotting.plot_roc_curve import plot_roc_curve
from python_scripts.plotting.plot_shap_summary_graphic import plot_shap_summary
from python_scripts.plotting.plot_style import drawing, graphic, legend_name

logger = logging.getLogger(__name__)

# The graphics of each bundle in drawing order, with the share of the drawing time that
# each one takes in an ordinary run. The progress of the visualization stage reads them.
# The SHAP summary calls the model many times for each row, so it takes the largest share.
SHAP_PART = ("SHAP summary", 110)
REGRESSION_PARTS = (
    ("Predicted and actual values", 3),
    ("Residuals histogram", 3),
    ("Residuals and fitted values", 3),
    ("Density of predicted and actual values", 3),
    ("Feature importance", 6),
    ("Partial dependence", 10),
)
CLASSIFICATION_PARTS = (
    ("Confusion matrix", 4),
    ("ROC curves", 6),
    ("Precision-recall curve", 4),
    ("Calibration curves", 6),
    SHAP_PART,
    ("Feature importance", 6),
    ("Partial dependence", 10),
)
CLUSTER_PARTS = (("Silhouette plot", 4), ("Cluster map", 5), ("Cluster sizes", 2))


def _save_graphic(fig, path: Path, pdf_pages) -> None:
    """Save a figure as the picture of the results page and as a page of the graphics PDF."""
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    if pdf_pages is not None:
        pdf_pages.savefig(fig, bbox_inches="tight", facecolor="white")


def _no_progress(_name: str) -> None:
    """Stands in for the progress of a bundle that is drawn outside a run."""


def _y_test_aligned_with_classifier(y_test, int_to_label: dict | None) -> pd.Series:
    """
    Ordinal classification fits on integer codes. The splits can still contain the raw string labels.
    sklearn RocCurveDisplay / PrecisionRecallDisplay.from_estimator require y to match model.classes_.
    """
    if int_to_label is None:
        return y_test if isinstance(y_test, pd.Series) else pd.Series(np.asarray(y_test).ravel())
    lut = {str(v): k for k, v in int_to_label.items()}
    s = y_test if isinstance(y_test, pd.Series) else pd.Series(np.asarray(y_test).ravel())

    def _one(x):
        if pd.isna(x):
            return np.nan
        return lut[str(x)]

    return s.map(_one)


def _scatter_pca_by_cluster(ax, pc1, pc2, labels, sns_module, centers_2d=None) -> None:
    """
    PCA scatter colored by cluster id using explicit RGBA lists (no string categorical axes).
    Avoids matplotlib.category INFO from seaborn legend labels like "0"/"1".
    """
    x = np.asarray(pc1, dtype=float)
    y = np.asarray(pc2, dtype=float)
    labs = np.asarray(labels).astype(int)
    uniq = np.sort(np.unique(labs))
    n = max(len(uniq), 1)
    if sns_module is not None:
        palette = list(sns_module.color_palette("muted", n))
    else:
        palette = [plt.cm.tab10(i % 10) for i in range(n)]
    rank = {v: i for i, v in enumerate(uniq)}
    colors = [palette[rank[lv] % len(palette)] for lv in labs]
    ax.scatter(x, y, c=colors, s=35, alpha=0.85, edgecolors="none")
    handles = [Patch(facecolor=palette[rank[u] % len(palette)], edgecolor="none", label=str(int(u))) for u in uniq]
    if centers_2d is not None:
        ax.scatter(
            np.asarray(centers_2d[:, 0], dtype=float),
            np.asarray(centers_2d[:, 1], dtype=float),
            s=120,
            marker="X",
            c="black",
            zorder=5,
        )
        handles.append(
            Line2D(
                [0],
                [0],
                marker="X",
                color="w",
                markerfacecolor="black",
                markersize=10,
                linestyle="None",
                label="Centroids",
            )
        )
    ax.legend(handles=handles, title="Cluster", loc="best", fontsize=9)


def _model_importance(model):
    """The importance of each feature that the model states (tree importances or coefficients), or None."""
    try:
        if hasattr(model, "feature_importances_"):
            return np.asarray(model.feature_importances_)
        if hasattr(model, "coef_"):
            coefficients = np.asarray(model.coef_)
            return np.mean(np.abs(coefficients), axis=0) if coefficients.ndim > 1 else np.abs(coefficients)
    except Exception:
        logger.debug("The model states no importance", exc_info=True)
    return None


def _permutation_scores(model, X, y, n_repeats=10, random_state=42):
    """The mean permutation importance of each feature, or None. The model predicts many times here."""
    try:
        result = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=None)
    except Exception:
        return None
    return result.importances_mean


def _draw_importance(feature_names, values, title: str, axis: str):
    """Bars of the 30 largest importances. Called inside drawing()."""
    try:
        import seaborn as sns
    except ImportError:
        sns = None
    order = np.argsort(values)[::-1][:30]
    names = [feature_names[i] for i in order][::-1]
    widths = values[order][::-1]
    fig, ax = plt.subplots(figsize=(7, min(12, 0.35 * len(order) + 2)))
    if sns is not None:
        sns.barplot(x=widths, y=names, hue=names, ax=ax, palette="muted", orient="h", legend=False)
        ax.set_xlabel(axis, fontsize=11)
    else:
        ax.barh(names, widths, color=".7", edgecolor="none")
    ax.set_title(title, fontsize=12)
    plt.tight_layout()
    return fig


def plot_regression_bundle(art: dict, units: str = "", progress=None, pdf_pages=None):
    begin = progress.begin if progress is not None else _no_progress
    # Pred vs Actual, Residuals hist, Residuals vs Fitted, 2D density
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    try:
        import seaborn as sns
    except ImportError:
        sns = None
    y_test = art["splits"]["y_test"]
    y_pred = art["predictions"]["y_test_pred"]
    tname = y_test.columns[0] if isinstance(y_test, pd.DataFrame) else "y"
    yt = y_test[tname] if isinstance(y_test, pd.DataFrame) else pd.Series(np.ravel(y_test), name="y")
    yp = y_pred[tname] if isinstance(y_pred, pd.DataFrame) else pd.Series(np.ravel(y_pred), name="ŷ")

    lo, hi = float(min(yt.min(), yp.min())), float(max(yt.max(), yp.max()))
    res = yt.values - yp.values

    # 1) Pred vs Actual
    begin("Predicted and actual values")
    with graphic("Predicted vs Actual", VIS_DIR / "regression_predicted_vs_actual.png"), drawing():
        fig, ax = plt.subplots(figsize=(6, 6))
        if sns is not None:
            sns.scatterplot(x=yt, y=yp, alpha=0.65, s=28, ax=ax, color=".4")
        else:
            ax.scatter(yt, yp, alpha=0.65, edgecolors="none", s=28)
        ax.plot([lo, hi], [lo, hi], linestyle="--", color=".45", linewidth=1.5)
        ax.set_xlabel(f"Actual {units}".strip())
        ax.set_ylabel(f"Predicted {units}".strip())
        ax.set_title(f"Predicted vs Actual: {tname}")
        plt.tight_layout()
        _save_graphic(fig, VIS_DIR / "regression_predicted_vs_actual.png", pdf_pages)
        plt.close(fig)

    # 2) Residuals histogram (seaborn histplot with KDE when available)
    begin("Residuals histogram")
    with graphic("Residuals histogram", VIS_DIR / "regression_residuals_hist.png"), drawing():
        fig, ax = plt.subplots(figsize=(6, 4))
        if sns is not None:
            sns.histplot(res, bins=30, kde=True, ax=ax, color=".5", edgecolor="white", linewidth=0.8)
        else:
            ax.hist(res, bins=30, edgecolor="white", linewidth=0.8)
        ax.axvline(0, linestyle="--", color=".5")
        ax.set_xlabel("Residual (y − ŷ)")
        ax.set_ylabel("Count")
        ax.set_title(f"Residuals: {tname}")
        plt.tight_layout()
        _save_graphic(fig, VIS_DIR / "regression_residuals_hist.png", pdf_pages)
        plt.close(fig)

    # 3) Residuals vs Fitted
    begin("Residuals and fitted values")
    with graphic("Residuals vs Fitted", VIS_DIR / "regression_residuals_vs_fitted.png"), drawing():
        fig, ax = plt.subplots(figsize=(6, 4))
        if sns is not None:
            sns.scatterplot(x=yp, y=res, alpha=0.65, s=28, ax=ax, color=".4")
        else:
            ax.scatter(yp, res, alpha=0.65, edgecolors="none", s=28)
        ax.axhline(0, linestyle="--", color=".5")
        ax.set_xlabel("Fitted (ŷ)")
        ax.set_ylabel("Residual")
        ax.set_title("Residuals vs Fitted")
        plt.tight_layout()
        _save_graphic(fig, VIS_DIR / "regression_residuals_vs_fitted.png", pdf_pages)
        plt.close(fig)

    # 4) Actual vs Predicted density
    begin("Density of predicted and actual values")
    # The bin count follows the row count, so a small test set still fills cells: about
    # the square root of n per axis, between 8 and 40. No cell is hidden by a threshold.
    density_bins = int(min(40, max(8, round(np.sqrt(len(yt))))))
    with graphic("Actual vs Predicted (density)", VIS_DIR / "regression_density.png"), drawing():
        fig, ax = plt.subplots(figsize=(6, 6))
        if sns is not None:
            try:
                sns.histplot(x=yt.values, y=yp.values, bins=density_bins, cmap="Blues", cbar=True, ax=ax)
            except TypeError:
                ax.hist2d(yt.values, yp.values, bins=density_bins, cmap="Blues")
        else:
            ax.hist2d(yt.values, yp.values, bins=density_bins, cmap="Blues")
        ax.plot([lo, hi], [lo, hi], linestyle="--", color=".45", linewidth=1.5)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.set_title("Actual vs Predicted (density)")
        plt.tight_layout()
        _save_graphic(fig, VIS_DIR / "regression_density.png", pdf_pages)
        plt.close(fig)

    # 5) Importance (model-based or permutation)
    begin("Feature importance")
    model = art["model"]
    feat_names = art.get("feature_names", [])
    X_test = art["splits"]["X_test"]
    values = _model_importance(model)
    if values is not None:
        with graphic("Feature importance", VIS_DIR / "regression_feature_importance.png"), drawing():
            fig = _draw_importance(feat_names, values, "Feature importance (model)", "Importance")
            _save_graphic(fig, VIS_DIR / "regression_feature_importance.png", pdf_pages)
    else:
        # The model predicts in scaled target space when a y scaler was fit, so the
        # scores have to be compared against the scaled targets, not the raw ones.
        y_for_perm = yt.values if hasattr(yt, "values") else np.asarray(yt)
        y_scaler = art.get("y_scaler")
        if y_scaler is not None:
            try:
                y_for_perm = y_scaler.transform(np.asarray(y_for_perm).reshape(-1, 1)).ravel()
            except Exception:
                logger.debug("Could not scale targets for permutation importance", exc_info=True)
        values = _permutation_scores(model, X_test.values, y_for_perm)
        if values is not None:
            with graphic("Permutation importance", VIS_DIR / "regression_permutation_importance.png"), drawing():
                fig = _draw_importance(feat_names, values, "Permutation importance", "Mean importance")
                _save_graphic(fig, VIS_DIR / "regression_permutation_importance.png", pdf_pages)

    # 6) Partial Dependence Plots (for tree-based models)
    with graphic("Partial dependence"):
        # Only generate PDP for tree-based models that support it
        if hasattr(model, "feature_importances_") and len(feat_names) > 0:
            # Plot top 6 most important features
            importances = model.feature_importances_
            top_features_idx = np.argsort(importances)[::-1][:6]
            top_features = [feat_names[i] if i < len(feat_names) else i for i in top_features_idx]

            if top_features:
                begin("Partial dependence")
                plot_partial_dependence(
                    model,
                    X_test,
                    features=top_features,
                    model_name=art.get("model_name", "Model"),
                    pdf_pages=pdf_pages,
                    feature_names=feat_names,
                    n_cols=3,
                    grid_resolution=50,
                    x_scaler=art.get("X_scaler"),
                    y_scaler=art.get("y_scaler"),
                )


def _plot_single_confusion_matrix(y_true, y_pred, classes, plot_path: Path, title_suffix: str = "", pdf_pages=None):
    """Draw and save one confusion matrix to plot_path. Uses consistent string labels and clear grid."""
    import numpy as np

    classes = list(classes)
    class_list = [str(c).strip() for c in classes]
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    y_true_str = np.array([str(x).strip() for x in y_true])
    y_pred_str = np.array([str(x).strip() for x in y_pred])
    cm = confusion_matrix(y_true_str, y_pred_str, labels=class_list)
    short_classes = [label if len(label) <= 12 else label[:10] + "…" for label in class_list]
    with drawing():
        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=short_classes)
        disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=True)
        ax.grid(False)
        ax.set_xlabel("Predicted label", fontsize=12)
        ax.set_ylabel("True label", fontsize=12)
        ax.set_title("Confusion Matrix" + (f" ({title_suffix})" if title_suffix else ""), fontsize=13)
        plt.xticks(rotation=45, ha="right")
        for text in disp.text_.ravel():
            text.set_fontsize(11)
        ax.tick_params(axis="both", labelsize=10)
        ax.set_aspect("equal")
        plt.tight_layout()
        _save_graphic(fig, plot_path, pdf_pages)
        plt.close(fig)


def _names_of_two_classes(y_bin, classes):
    """The measured class of each row as text, from the indicator columns of two classes."""
    return np.where(np.asarray(y_bin)[:, 1] == 1, str(classes[1]), str(classes[0]))


def _why_no_curve(is_class) -> str | None:
    """Why a class has no curve: the test rows need a row of the class and a row of another class."""
    is_class = np.asarray(is_class)
    if not (is_class == 1).any():
        return "not in the test rows"
    return None if (is_class != 1).any() else "the only class in the test rows"


def _plot_precision_recall_per_class(y_bin, y_score, classes, model_name, pdf_pages):
    """One precision-recall curve for each class, against all other classes."""
    curves = []
    for i, cls in enumerate(classes):
        reason = _why_no_curve(y_bin[:, i])
        if reason:
            curves.append((cls, [], [], reason))
            continue
        precision, recall, _ = precision_recall_curve(y_bin[:, i], y_score[:, i])
        curves.append((cls, recall, precision, average_precision_score(y_bin[:, i], y_score[:, i])))
    with drawing():
        fig, ax = plt.subplots(figsize=(6, 5))
        for cls, recall, precision, score in curves:
            shown = score if isinstance(score, str) else f"AP={score:.3f}"
            ax.plot(recall, precision, linewidth=2, label=legend_name(f"{cls} ({shown})"))
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"{title_model(model_name)} | Precision-Recall Curve")
        ax.legend(loc="best", fontsize=9)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.7)
        plt.tight_layout()
        _save_graphic(fig, VIS_DIR / "precision_recall_curve.png", pdf_pages)
        plt.close(fig)


def plot_classification_bundle(art: dict, svctrue: bool, progress=None, pdf_pages=None):
    begin = progress.begin if progress is not None else _no_progress
    # Confusion matrix (train + test), ROC, PR, Calibration
    import matplotlib.pyplot as plt
    import numpy as np

    y_test = art["splits"]["y_test"]
    art["splits"]["y_train"]
    art["splits"]["X_train"]
    X_test = art["splits"]["X_test"]
    classes = art["metrics"]["classes"]
    y_pred = art["predictions"]["y_test_pred"]
    model = art["model"]

    # The model is fitted on class numbers, and the predictions of the run are class names.
    # The run passes the names of the numbers, because the model gets them after the graphics.
    int_to_label = art.get("int_to_label")
    if int_to_label is not None:
        y_test = pd.Series([str(v) for v in np.asarray(y_test).ravel()])

    y_for_sklearn = _y_test_aligned_with_classifier(y_test, int_to_label)

    # 1) Confusion matrix – test set only (train matrix removed; no separate train confusion matrix)
    begin("Confusion matrix")
    y_test_1d = np.asarray(y_test).ravel()
    y_pred_labels = np.asarray(y_pred).ravel()
    matrix_path = VIS_DIR / "confusion_matrix.png"
    with graphic("Confusion matrix", matrix_path):
        _plot_single_confusion_matrix(y_test_1d, y_pred_labels, classes, matrix_path, "Test", pdf_pages)

    # prepare scores
    # Binarize y for multi-class. For binary problems sklearn returns shape (n, 1); expand to (n, 2)
    # so per-class indexing matches len(classes) and predict_proba columns.
    y_bin = label_binarize(y_test, classes=classes)
    if y_bin.ndim == 2 and y_bin.shape[1] == 1 and len(classes) == 2:
        y_bin = np.hstack([1.0 - y_bin, y_bin])
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)
    elif hasattr(model, "decision_function"):
        dfc = model.decision_function(X_test)
        if getattr(dfc, "ndim", 1) == 1:
            import numpy as np

            y_score = np.c_[-dfc, dfc]
        else:
            y_score = dfc
    else:
        y_score = None

    # 2) ROC curve -> roc_curve.png, which the result page offers as "ROC Curve (micro)".
    #
    # RocCurveDisplay.from_estimator takes a binary classifier only. On a three-class
    # target it raised, the warning was logged, and roc_curve.png was never written,
    # so the page asked for a file that did not exist and drew its alt text instead.
    # The micro-average is what the option names: every one-against-rest score
    # pooled into a single curve, which is defined for any number of classes.
    if y_score is not None:
        begin("ROC curves")
        if len(classes) == 2:
            with graphic("ROC curve", VIS_DIR / "roc_curve.png"):
                plot_roc_curve(
                    _names_of_two_classes(y_bin, classes),
                    y_score[:, 1],
                    pos_label=str(classes[1]),
                    model_name=art.get("model_name", "Model"),
                    # The title names the model, and the long name in the legend covered the curve.
                    name="Model",
                    pdf_pages=pdf_pages,
                    plot_chance_level=True,
                    despine=True,
                )
        else:
            with graphic("ROC curve (micro)", VIS_DIR / "roc_curve.png"):
                fpr_micro, tpr_micro, _ = roc_curve(y_bin.ravel(), np.asarray(y_score).ravel())
                auc_micro = roc_auc_score(y_bin, y_score, average="micro", multi_class="ovr")
                with drawing():
                    fig_micro, ax_micro = plt.subplots(figsize=(6, 5))
                    ax_micro.plot(
                        fpr_micro,
                        tpr_micro,
                        linewidth=2,
                        label=f"Micro-average over {len(classes)} classes (AUC={auc_micro:.3f})",
                    )
                    ax_micro.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
                    ax_micro.set_xlabel("False Positive Rate")
                    ax_micro.set_ylabel("True Positive Rate")
                    ax_micro.set_title(f"{title_model(art.get('model_name', 'Model'))} | ROC (micro-average)")
                    ax_micro.legend(loc="lower right", fontsize=9)
                    ax_micro.set_xlim([0, 1])
                    ax_micro.set_ylim([0, 1.05])
                    ax_micro.grid(True, alpha=0.7)
                    plt.tight_layout()
                    _save_graphic(fig_micro, VIS_DIR / "roc_curve.png", pdf_pages)
                    plt.close(fig_micro)
        # Per-class ROC (one curve per class) -> roc_curve_per_class.png
        with graphic("ROC curve (per class)", VIS_DIR / "roc_curve_per_class.png"):
            with drawing():
                fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
                for i, cls in enumerate(classes):
                    reason = _why_no_curve(y_bin[:, i])
                    if reason:
                        ax_roc.plot([], [], linewidth=2, label=legend_name(f"{cls} ({reason})"))
                        continue
                    fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
                    auc_i = roc_auc_score(y_bin[:, i], y_score[:, i])
                    ax_roc.plot(fpr, tpr, linewidth=2, label=legend_name(f"{cls} (AUC={auc_i:.3f})"))
                ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
                ax_roc.set_xlabel("False Positive Rate")
                ax_roc.set_ylabel("True Positive Rate")
                ax_roc.set_title(f"{title_model(art.get('model_name', 'Model'))} | ROC (per class)")
                ax_roc.legend(loc="lower right", fontsize=9)
                ax_roc.set_xlim([0, 1])
                ax_roc.set_ylim([0, 1.05])
                ax_roc.grid(True, alpha=0.7)
                plt.tight_layout()
                _save_graphic(fig_roc, VIS_DIR / "roc_curve_per_class.png", pdf_pages)
                plt.close(fig_roc)

        # 3) Precision-recall curves: the curve of the second class for two classes, as for
        # the ROC curve, and one curve for each class for three or more.
        begin("Precision-recall curve")
        with graphic("Precision-recall curve", VIS_DIR / "precision_recall_curve.png"):
            if len(classes) == 2:
                plot_precision_recall_curve(
                    _names_of_two_classes(y_bin, classes),
                    y_score[:, 1],
                    pos_label=str(classes[1]),
                    model_name=art.get("model_name", "Model"),
                    # The title names the model, and the long name in the legend covered the curve.
                    name="Model",
                    pdf_pages=pdf_pages,
                    plot_chance_level=True,
                    despine=True,
                )
            else:
                _plot_precision_recall_per_class(y_bin, y_score, classes, art.get("model_name", "Model"), pdf_pages)

        # 4) Calibration curves (require predict_proba; decision_function scores not in [0,1])
        if not svctrue and hasattr(model, "predict_proba"):
            begin("Calibration curves")
            # A class seen in the file but not in the training rows has no probability
            # column, so only the columns both arrays have are drawn (probe of
            # 2026-12-18: a 5-row file stopped here with an index error).
            fitted = list(getattr(getattr(model, "best_estimator_", model), "classes_", classes))
            # The model can hold class numbers where the report holds class names. The
            # numbers are read as names here, by the label record of the model or by
            # position, so the two lists are compared in one form.
            names = [str(cls) for cls in classes]
            if int_to_label is not None:
                fitted = [str(int_to_label.get(int(c), c)) if str(c).lstrip("-").isdigit() else str(c) for c in fitted]
            else:
                fitted = [str(c) for c in fitted]
            if not set(names) & set(fitted) and len(names) == len(fitted):
                fitted = list(names)
            pairs = [
                (i, fitted.index(name), classes[i])
                for i, name in enumerate(names)
                if name in fitted and i < y_bin.shape[1] and fitted.index(name) < y_score.shape[1]
            ]
            for i, (col_true, col_prob, cls) in enumerate(pairs):
                with graphic("Calibration curve", *([VIS_DIR / "calibration_curve.png"] if i == 0 else [])), drawing():
                    fig_cal, ax_cal = plt.subplots(figsize=(6, 5))
                    CalibrationDisplay.from_predictions(
                        y_true=y_bin[:, col_true], y_prob=y_score[:, col_prob], n_bins=10, ax=ax_cal
                    )
                    ax_cal.set_title(f"{title_model(art.get('model_name', 'Model'))} | Calibration: {cls}")
                    ax_cal.grid(False)
                    plt.tight_layout()
                    if i == 0:
                        _save_graphic(fig_cal, VIS_DIR / "calibration_curve.png", pdf_pages)
                    plt.close(fig_cal)

    # 4b) SHAP feature importance for classifiers
    with graphic("SHAP summary", VIS_DIR / "shap_summary.png"):
        effective_model = model.best_estimator_ if hasattr(model, "best_estimator_") else model
        X_train_art = art["splits"]["X_train"]
        shap_feat_names = list(art.get("feature_names", []))
        if not shap_feat_names and hasattr(X_train_art, "columns"):
            shap_feat_names = X_train_art.columns.tolist()
        if shap_feat_names and len(X_train_art) > 0:
            begin(SHAP_PART[0])
            plot_shap_summary(
                effective_model,
                X_train_art,
                shap_feat_names,
                art.get("model_name", "Model"),
                pdf_pages=pdf_pages,
                file_suffix="",
                seed=int(art.get("seed", 42)),
                on_row=(lambda done, rows: progress.within(done, rows, "row")) if progress is not None else None,
            )

    # 5) Feature importance / permutation (fallback when SHAP not used)
    begin("Feature importance")
    feat_names = art.get("feature_names", [])
    values, title, axis = _model_importance(model), "Feature importance (model)", "Importance"
    ok = values is not None
    if not ok:
        values = _permutation_scores(model, X_test.values, np.asarray(y_for_sklearn).ravel())
        title, axis = "Permutation importance", "Mean importance"
    if values is not None:
        # A page of the graphics PDF. The results page of a classification shows no such picture.
        with graphic("Feature importance"), drawing():
            fig = _draw_importance(feat_names, values, title, axis)
            pdf_pages.savefig(fig, bbox_inches="tight", facecolor="white")

    # 6) Partial Dependence Plots (for tree-based models)
    with graphic("Partial dependence"):
        # Only generate PDP for tree-based models that support it
        if hasattr(model, "feature_importances_") and len(feat_names) > 0:
            # Plot top 6 most important features
            if ok and hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                top_features_idx = np.argsort(importances)[::-1][:6]
                top_features = [feat_names[i] if i < len(feat_names) else i for i in top_features_idx]
            else:
                # Use first few features if no importance available
                top_features = feat_names[:6] if len(feat_names) >= 6 else feat_names

            if top_features:
                begin("Partial dependence")
                plot_partial_dependence(
                    model,
                    X_test,
                    features=top_features,
                    model_name=art.get("model_name", "Model"),
                    pdf_pages=pdf_pages,
                    feature_names=feat_names,
                    n_cols=3,
                    grid_resolution=50,
                    x_scaler=art.get("X_scaler"),
                    class_names=[str(c) for c in classes],
                )


def plot_clustering_bundle(art: dict, progress=None, pdf_pages=None):
    begin = progress.begin if progress is not None else _no_progress
    # Silhouette plot, PCA scatter (train/test), cluster size bar
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    try:
        import seaborn as sns
    except ImportError:
        sns = None
    X_train = art["splits"]["X_train"].values
    labels_train = art["clusters"]["labels_train"]
    centers = art["clusters"]["centers"]
    best_k = art["clusters"]["best_k"]
    X_test_df = art["splits"]["X_test"]
    X_test = X_test_df.values if len(X_test_df) else None
    labels_test = art["clusters"]["labels_test"] if len(X_test_df) else None
    n_test = len(X_test_df) if X_test is not None else 0
    lt = np.asarray(labels_test).ravel() if labels_test is not None else np.array([])
    labels_test_ok = n_test > 0 and labels_test is not None and lt.size == n_test

    # 1) Silhouette plot (iterate actual cluster labels — not range(best_k), which breaks for DBSCAN etc.)
    begin("Silhouette plot")
    if len(np.unique(labels_train)) > 1:
        with graphic("Silhouette plot", VIS_DIR / "cluster_silhouette.png"):
            sample_sil = silhouette_samples(X_train, labels_train)
            y_lower = 10
            with drawing():
                fig, ax = plt.subplots(figsize=(7, 5))
                cluster_ids = sorted(np.unique(labels_train))
                n_pal = max(1, len(cluster_ids))
                palette = sns.color_palette("muted", n_pal) if sns else None
                for idx, cid in enumerate(cluster_ids):
                    ith = sample_sil[labels_train == cid]
                    if ith.size == 0:
                        continue
                    ith.sort()
                    size_i = ith.shape[0]
                    y_upper = y_lower + size_i
                    color = palette[idx % len(palette)] if palette is not None else f"C{idx % 10}"
                    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith, alpha=0.7, color=color)
                    ax.text(-0.02, y_lower + 0.5 * size_i, str(cid), fontsize=10, va="center")
                    y_lower = y_upper + 10
                ax.axvline(np.mean(sample_sil), linestyle="--", color=".4")
                ax.set_xlabel("Silhouette coefficient")
                ax.set_ylabel("Samples")
                ax.set_title("Silhouette plot (train)")
                ax.grid(False)
                plt.tight_layout()
                _save_graphic(fig, VIS_DIR / "cluster_silhouette.png", pdf_pages)
                plt.close(fig)

    # 2) PCA scatter (matplotlib RGB per point — avoids matplotlib.category INFO from seaborn)
    begin("Cluster map")
    if X_train.shape[1] >= 2:
        with graphic("Cluster map (train)", VIS_DIR / "cluster_pca_train.png"):
            pca = PCA(n_components=2, random_state=42).fit(X_train)
            Z = pca.transform(X_train)
            with drawing():
                fig, ax = plt.subplots(figsize=(6.5, 5.5))
                Cz = pca.transform(centers) if centers is not None else None
                _scatter_pca_by_cluster(ax, Z[:, 0], Z[:, 1], labels_train, sns, centers_2d=Cz)
                ax.set_title(f"Clusters (PCA 2D): k={best_k} (train)")
                ax.set_xlabel("PC1")
                ax.set_ylabel("PC2")
                plt.tight_layout()
                _save_graphic(fig, VIS_DIR / "cluster_pca_train.png", pdf_pages)
                plt.close(fig)

        if X_test is not None and labels_test_ok:
            with graphic("Cluster map (test)", VIS_DIR / "cluster_pca_test.png"):
                pca = PCA(n_components=2, random_state=42).fit(X_train)
                Zt = pca.transform(X_test)
                Cz = pca.transform(centers) if centers is not None else None
                with drawing():
                    fig, ax = plt.subplots(figsize=(6.5, 5.5))
                    _scatter_pca_by_cluster(ax, Zt[:, 0], Zt[:, 1], lt, sns, centers_2d=Cz)
                    ax.set_title(f"Clusters (PCA 2D): k={best_k} (test)")
                    ax.set_xlabel("PC1")
                    ax.set_ylabel("PC2")
                    plt.tight_layout()
                    _save_graphic(fig, VIS_DIR / "cluster_pca_test.png", pdf_pages)
                    plt.close(fig)

    # 3) Cluster sizes (matplotlib bar + numeric x — avoids seaborn → matplotlib.category INFO)
    begin("Cluster sizes")
    counts = pd.Series(labels_train).value_counts().sort_index()
    with graphic("Cluster sizes", VIS_DIR / "cluster_sizes.png"), drawing():
        fig, ax = plt.subplots(figsize=(6, 4))
        x_vals = counts.index.astype(float).to_numpy()
        heights = counts.values.astype(float)
        n_bars = len(x_vals)
        if n_bars == 0:
            ax.text(0.5, 0.5, "No clusters", ha="center", va="center", transform=ax.transAxes)
        else:
            if sns is not None:
                bar_colors = sns.color_palette("muted", n_bars)
            else:
                bar_colors = [".65"] * n_bars
            w = min(0.72, 2.2 / max(n_bars, 1))
            ax.bar(x_vals, heights, width=w, color=bar_colors, edgecolor="none", align="center")
            # Cluster numbers are whole numbers, and with many clusters some are left out.
            ax.xaxis.set_major_locator(MaxNLocator(nbins=20, integer=True, min_n_ticks=1))
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("Cluster")
        ax.set_ylabel("Count")
        ax.set_title("Cluster sizes (train)")
        ax.grid(False)
        plt.tight_layout()
        _save_graphic(fig, VIS_DIR / "cluster_sizes.png", pdf_pages)
        plt.close(fig)


def export_plots(art: dict, pdf_pages, units: str = "", svctrue=False, progress=None) -> str | None:
    """
    Generate the bundle of plots of the problem type art['type'].
    Each plot of the results page is also a page of pdf_pages.
    progress: a GraphicsProgress whose parts include those of the bundle, or None.
    """
    ptype = art["type"]
    if ptype == "regression":
        plot_regression_bundle(art, units=units, progress=progress, pdf_pages=pdf_pages)
    elif ptype == "classification":
        plot_classification_bundle(art, svctrue=svctrue, progress=progress, pdf_pages=pdf_pages)
    elif ptype == "cluster":
        plot_clustering_bundle(art, progress=progress, pdf_pages=pdf_pages)
    else:
        raise ValueError("Unknown problem type for export_plots.")

    return pdf_pages

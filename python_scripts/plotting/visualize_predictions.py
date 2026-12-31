import matplotlib.pyplot as plt

# import scipy.stats as stats
import numpy as np
import pandas as pd
import seaborn as sns

from python_scripts.config import VIS_DIR
from python_scripts.plotting.graphics_pdf import title_model
from python_scripts.plotting.plot_style import drawing, graphic


def visualize_predictions(
    model_name,
    y_train,
    y_train_pred,
    y_test,
    y_test_pred,
    target_names,
    units,
    sigfig,
    pdf_pages,
    train_results=None,
    test_results=None,
    file_suffix="",
    label_suffix="",
    plot_run_id=None,
    on_target=None,
    name_suffix="",
):

    # Convert to arrays and handle index alignment for DataFrames
    if isinstance(y_train_pred, pd.DataFrame):
        y_train_pred_array = y_train_pred.values
        train_pred_index = y_train_pred.index
    else:
        y_train_pred_array = np.array(y_train_pred)
        train_pred_index = None

    if isinstance(y_test_pred, pd.DataFrame):
        y_test_pred_array = y_test_pred.values
        test_pred_index = y_test_pred.index
    else:
        y_test_pred_array = np.array(y_test_pred)
        test_pred_index = None

    if y_train_pred_array.ndim == 1:
        y_train_pred_array = y_train_pred_array.reshape(-1, 1)
        y_test_pred_array = y_test_pred_array.reshape(-1, 1)

    for i, target in enumerate(target_names):
        # Axis labels name the unit in parentheses, and no unit when none was given.
        unitstr = f" ({units})" if units else ""

        # Align y_train with y_train_pred indices if they're DataFrames
        if isinstance(y_train, pd.DataFrame) and train_pred_index is not None:
            y_train_aligned = y_train.loc[train_pred_index, target]
        elif isinstance(y_train, pd.DataFrame):
            y_train_aligned = y_train[target]
        else:
            y_train_aligned = y_train if y_train.ndim == 1 else y_train[:, i]

        # Align y_test with y_test_pred indices if they're DataFrames
        if isinstance(y_test, pd.DataFrame) and test_pred_index is not None:
            y_test_aligned = y_test.loc[test_pred_index, target]
        elif isinstance(y_test, pd.DataFrame):
            y_test_aligned = y_test[target]
        else:
            y_test_aligned = y_test if y_test.ndim == 1 else y_test[:, i]

        # Ensure arrays have the same length
        if len(y_train_aligned) != len(y_train_pred_array[:, i]):
            raise ValueError(
                f"Size mismatch: y_train has {len(y_train_aligned)} samples but y_train_pred has "
                f"{len(y_train_pred_array[:, i])} samples. "
                f"This may be due to outlier removal. Ensure y_train matches the filtered predictions."
            )
        if len(y_test_aligned) != len(y_test_pred_array[:, i]):
            raise ValueError(
                f"Size mismatch: y_test has {len(y_test_aligned)} samples but y_test_pred has "
                f"{len(y_test_pred_array[:, i])} samples."
            )

        min_val = min(y_train_aligned.min(), y_test_aligned.min())
        max_val = max(y_train_aligned.max(), y_test_aligned.max())
        title_base = f"{title_model(model_name)} | {target}\nPredicted vs Actual"
        title_with_label = f"{title_base} {label_suffix}" if label_suffix else title_base
        residuals_test = y_test_aligned - y_test_pred_array[:, i]
        residuals_title_base = f"{title_model(model_name)} | {target}\nTest Residuals"
        residuals_title_with_label = f"{residuals_title_base} {label_suffix}" if label_suffix else residuals_title_base
        if plot_run_id is not None:
            plot_filename = f"target_plot_{i + 1}{file_suffix}_{plot_run_id}.png"
        else:
            plot_filename = f"target_plot_{i + 1}{file_suffix}.png"
        plot_path = VIS_DIR / plot_filename
        pa_filename = f"target_plot_pred_actual_{i + 1}{file_suffix}.png"
        res_filename = f"target_plot_residuals_{i + 1}{file_suffix}.png"

        with graphic(f"Predicted vs Actual and residuals of {target}{name_suffix}", plot_path), drawing():
            if train_results is not None and test_results is not None:
                fig, axs = plt.subplots(1, 3, figsize=(18, 5), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
            else:
                fig, axs = plt.subplots(1, 2, figsize=(13, 5))

            # === Scatter Plot ===
            axs[0].scatter(
                y_train_aligned,
                y_train_pred_array[:, i],
                alpha=0.65,
                label="Train",
                color="#4a7cb8",
                s=28,
                edgecolors="none",
            )
            axs[0].scatter(
                y_test_aligned,
                y_test_pred_array[:, i],
                alpha=0.65,
                label="Test",
                color="#3d8f5c",
                s=28,
                edgecolors="none",
            )
            axs[0].plot([min_val, max_val], [min_val, max_val], "--", color=".45", lw=1.5)
            axs[0].set_title(title_with_label)
            axs[0].set_xlabel(f"Actual{unitstr}")
            axs[0].set_ylabel(f"Predicted{unitstr}")
            axs[0].legend()
            axs[0].grid(True, alpha=0.7)

            # === Residuals ===
            sns.histplot(
                residuals_test, bins=15, ax=axs[1], kde=True, color="#3d8f5c", edgecolor="white", linewidth=0.8
            )
            axs[1].axvline(0, color=".5", linestyle="--")
            axs[1].set_title(residuals_title_with_label)
            axs[1].set_xlabel(f"Residual{unitstr}")
            axs[1].set_ylabel("Count")
            # === Metrics Table (only if present) ===
            if train_results is not None and test_results is not None:
                axs[2].axis("off")
                metrics_df = pd.DataFrame(
                    {
                        "Metric": ["R²", "MSE", "RMSE", "MAE"],
                        "Train": train_results.iloc[i][1:].round(sigfig).values,
                        "Test": test_results.iloc[i][1:].round(sigfig).values,
                    }
                )
                table = axs[2].table(
                    cellText=metrics_df.values, colLabels=metrics_df.columns, loc="center", cellLoc="center"
                )
                table.scale(1.2, 1.5)
                axs[2].set_title("Summary Metrics", pad=20)
            plt.tight_layout()
            fig.savefig(plot_path)
            pdf_pages.savefig(fig)
            plt.close(fig)

        with graphic(f"Predicted vs Actual of {target}{name_suffix}", VIS_DIR / pa_filename), drawing():
            # Save separate Predicted vs Actual only (single-panel figure)
            fig_pa, ax_pa = plt.subplots(figsize=(6, 5))
            ax_pa.scatter(
                y_train_aligned,
                y_train_pred_array[:, i],
                alpha=0.65,
                label="Train",
                color="#4a7cb8",
                s=28,
                edgecolors="none",
            )
            ax_pa.scatter(
                y_test_aligned,
                y_test_pred_array[:, i],
                alpha=0.65,
                label="Test",
                color="#3d8f5c",
                s=28,
                edgecolors="none",
            )
            ax_pa.plot([min_val, max_val], [min_val, max_val], "--", color=".45", lw=1.5)
            ax_pa.set_title(title_with_label)
            ax_pa.set_xlabel(f"Actual{unitstr}")
            ax_pa.set_ylabel(f"Predicted{unitstr}")
            ax_pa.legend()
            ax_pa.grid(True, alpha=0.7)
            plt.tight_layout()
            fig_pa.savefig(VIS_DIR / pa_filename, dpi=150, bbox_inches="tight", facecolor="white")
            pdf_pages.savefig(fig_pa)
            plt.close(fig_pa)

        with graphic(f"Test residuals of {target}{name_suffix}", VIS_DIR / res_filename), drawing():
            # Save separate Test Residuals only (single-panel figure)
            fig_res, ax_res = plt.subplots(figsize=(6, 4))
            sns.histplot(
                residuals_test, bins=15, ax=ax_res, kde=True, color="#3d8f5c", edgecolor="white", linewidth=0.8
            )
            ax_res.axvline(0, color=".5", linestyle="--")
            ax_res.set_title(residuals_title_with_label)
            ax_res.set_xlabel(f"Residual{unitstr}")
            ax_res.set_ylabel("Count")
            plt.tight_layout()
            fig_res.savefig(VIS_DIR / res_filename, dpi=150, bbox_inches="tight", facecolor="white")
            pdf_pages.savefig(fig_res)
            plt.close(fig_res)
        if on_target is not None:
            on_target(i + 1, len(target_names))


@drawing()
def plot_inference_pred_vs_actual(
    y_train_actual,
    y_train_pred,
    y_test_actual,
    y_test_pred,
    inference_pred,
    target_name,
    units,
    model_name,
    out_path,
    inference_measured=None,
    inference_lower=None,
    inference_upper=None,
):
    """Draw predicted against measured values for the training, test, and new rows.

    New rows with a measured value are drawn at (measured, predicted), with the 90%
    interval as a vertical bar when one is given. New rows without a measured value
    have no x position on this plot, so they are drawn in a narrow panel on the
    right, on the same predicted axis.
    """
    y_train_actual = np.asarray(y_train_actual, dtype=float).ravel()
    y_train_pred = np.asarray(y_train_pred, dtype=float).ravel()
    y_test_actual = np.asarray(y_test_actual, dtype=float).ravel()
    y_test_pred = np.asarray(y_test_pred, dtype=float).ravel()
    inference_pred = np.asarray(inference_pred, dtype=float).ravel()
    n = len(inference_pred)

    def _arr(v):
        if v is None:
            return None
        a = np.asarray(v, dtype=float).ravel()
        return a if len(a) == n else None

    measured = _arr(inference_measured)
    lower = _arr(inference_lower)
    upper = _arr(inference_upper)
    has_measured = np.isfinite(measured) if measured is not None else np.zeros(n, dtype=bool)
    blind = ~has_measured
    unitstr = f" ({units})" if units else ""
    new_color = "#c71585"

    fig, (ax, ax_new) = plt.subplots(
        1, 2, figsize=(7.2, 5), sharey=True, gridspec_kw={"width_ratios": [5, 1.1], "wspace": 0.05}
    )
    ax.scatter(y_train_actual, y_train_pred, alpha=0.55, label="Train", color="#4a7cb8", s=24, edgecolors="none")
    ax.scatter(y_test_actual, y_test_pred, alpha=0.65, label="Test", color="#3d8f5c", s=24, edgecolors="none")
    if has_measured.any():
        if lower is not None and upper is not None:
            ok = has_measured & np.isfinite(lower) & np.isfinite(upper)
            ax.errorbar(
                measured[ok],
                inference_pred[ok],
                yerr=[inference_pred[ok] - lower[ok], upper[ok] - inference_pred[ok]],
                fmt="none",
                ecolor=new_color,
                alpha=0.45,
                elinewidth=1,
                zorder=4,
            )
        ax.scatter(
            measured[has_measured],
            inference_pred[has_measured],
            label="New rows (measured value in file)",
            color=new_color,
            s=34,
            edgecolors="white",
            linewidths=0.6,
            zorder=5,
        )
    finite = [a[np.isfinite(a)] for a in (y_train_actual, y_train_pred, y_test_actual, y_test_pred, inference_pred)]
    if has_measured.any():
        finite.append(measured[has_measured])
    allv = np.concatenate([a for a in finite if len(a)])
    lo, hi = float(allv.min()), float(allv.max())
    ax.plot([lo, hi], [lo, hi], "--", color=".45", lw=1.3)
    ax.set_xlabel(f"Measured{unitstr}")
    ax.set_ylabel(f"Predicted{unitstr}")
    ax.set_title(f"{title_model(model_name)} | {target_name}\nPredicted and measured values", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.5)

    # Right panel: every new row on the predicted axis, with its interval when one is given.
    x = np.random.default_rng(0).uniform(-0.25, 0.25, size=n)
    if blind.any():
        if lower is not None and upper is not None:
            ok = blind & np.isfinite(lower) & np.isfinite(upper)
            ax_new.errorbar(
                x[ok],
                inference_pred[ok],
                yerr=[inference_pred[ok] - lower[ok], upper[ok] - inference_pred[ok]],
                fmt="none",
                ecolor=new_color,
                alpha=0.35,
                elinewidth=1,
            )
        ax_new.scatter(
            x[blind], inference_pred[blind], color=new_color, s=26, edgecolors="white", linewidths=0.5, zorder=3
        )
    if has_measured.any():
        ax_new.scatter(
            x[has_measured],
            inference_pred[has_measured],
            facecolors="none",
            edgecolors=new_color,
            s=22,
            linewidths=0.8,
            zorder=3,
        )
    ax_new.set_xlim(-0.6, 0.6)
    ax_new.set_xticks([])
    ax_new.set_title("New rows\n(predicted)", fontsize=8)
    ax_new.grid(True, axis="y", alpha=0.5)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)

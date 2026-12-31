#!/usr/bin/env python

import logging
import os
import threading
import time

import matplotlib
import numpy as np

matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt
import shap
import shap.explainers._kernel as _shap_kernel

from python_scripts.config import VIS_DIR
from python_scripts.plotting.graphics_pdf import title_model
from python_scripts.plotting.plot_style import drawing

logger = logging.getLogger(__name__)

# The kernel method draws its feature subsets with np.random, one generator for the whole
# process, so two runs at the same time would change the SHAP values of each other. In
# the module of the kernel method, np.random is the generator of the calling thread.
_own_random = threading.local()


class _NumpyWithOwnRandom:
    @property
    def random(self):
        return getattr(_own_random, "generator", None) or np.random

    def __getattr__(self, name):
        return getattr(np, name)


_shap_kernel.np = _NumpyWithOwnRandom()


# Most features for which the SHAP summary is computed. DIGITERRA_SHAP_MAX_FEATURES changes it; 0 removes the limit.
SHAP_MAX_FEATURES = 200


def shap_feature_limit() -> int:
    import os

    raw = os.environ.get("DIGITERRA_SHAP_MAX_FEATURES", "").strip()
    try:
        return max(0, int(raw)) if raw else SHAP_MAX_FEATURES
    except ValueError:
        return SHAP_MAX_FEATURES


# Longest estimated time for the SHAP summary, in seconds. DIGITERRA_SHAP_MAX_SECONDS changes it; 0 removes the limit.
SHAP_MAX_SECONDS = 180.0


def shap_time_limit() -> float:
    raw = os.environ.get("DIGITERRA_SHAP_MAX_SECONDS", "").strip()
    try:
        return max(0.0, float(raw)) if raw else SHAP_MAX_SECONDS
    except ValueError:
        return SHAP_MAX_SECONDS


def _estimated_seconds(explainer, rows) -> float:
    """Time of the SHAP values for one row, multiplied by the row count.

    The trial row restores the state of the random generator, so the values of a run
    that computes the plot are the values without the trial.
    """
    generator = getattr(_own_random, "generator", None) or np.random
    state = generator.get_state()
    try:
        started = time.perf_counter()
        explainer.shap_values(rows[:1], silent=True)
        return (time.perf_counter() - started) * len(rows)
    finally:
        generator.set_state(state)


def _seconds_of_the_trial_row(model, rows, n_background: int, n_features: int) -> float:
    """Estimated time of the model calls for the SHAP values of one row, from two short calls.

    The kernel method asks the model for the background rows times the number of feature
    subsets, in one call. With 10 features and 100 background rows that is 102,200 rows.
    A model with a slow prediction, such as TabICL, takes minutes for that call, and the
    trial row of _estimated_seconds would take that time before the limit is read. The time
    of each added row is measured here on 16 and on 64 rows, which takes two short calls.
    """
    if len(rows) < 2:
        return 0.0
    few, more = rows[: min(16, len(rows) // 2)], rows[: min(64, len(rows))]
    if len(more) <= len(few):
        return 0.0

    def seconds(batch) -> float:
        best = float("inf")
        for _ in range(2):
            started = time.perf_counter()
            model.predict(batch)
            best = min(best, time.perf_counter() - started)
        return best

    each_row = max(0.0, seconds(more) - seconds(few)) / (len(more) - len(few))
    subsets = min(2 * n_features + 2048, 2**n_features - 2) if n_features < 30 else 2 * n_features + 2048
    return each_row * n_background * max(1, subsets)


def _count_rows(explainer, n_rows: int, on_row) -> None:
    """Call on_row(done, n_rows) after each row that the explainer explains.

    shap_values() calls explain() once for each row. The wrapper returns the answer of
    explain() as it is, so the SHAP values do not change.
    """
    explain = explainer.explain
    done = 0

    def explain_and_count(*args, **kwargs):
        nonlocal done
        values = explain(*args, **kwargs)
        done += 1
        on_row(done, n_rows)
        return values

    explainer.explain = explain_and_count


@drawing()
def _save_note_figure(text: str, title: str, file_suffix: str, pdf_pages) -> None:
    """Save a figure that holds a sentence in place of the plot."""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    ax.set_title(title, fontsize=12)
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=11, wrap=True)
    fig.savefig(VIS_DIR / f"shap_summary{file_suffix}.png", dpi=150, bbox_inches="tight", facecolor="white")
    if pdf_pages is not None:
        pdf_pages.savefig(fig, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_shap_summary(
    model,
    X_train,
    feature_names,
    model_name,
    pdf_pages,
    file_suffix="",
    label_suffix="",
    seed=42,
    output_scale="",
    on_row=None,
):
    """
    Generate SHAP summary plot with optimized background sampling.

    Uses ``shap.KernelExplainer``; the ``shap`` package logs detailed INFO during
    Shapley estimation (not errors). App startup sets the ``shap`` logger to WARNING
    so the console stays readable. LOG_LEVEL=DEBUG restores the ``shap`` output.

    Args:
        model: Trained model with predict method
        X_train: Training data (numpy array or DataFrame)
        feature_names: List of feature names
        model_name: Name of the model
        pdf_pages: PdfPages object for saving to PDF
        on_row: called with (rows done, rows) after the SHAP values of each row
    """
    # Convert to numpy array if needed
    if hasattr(X_train, "values"):
        X_train_array = X_train.values
    else:
        X_train_array = X_train

    # The kernel method evaluates the model 2 x features + 2,048 times for each explained
    # row and each background row. Above the limit the step would take the run from
    # seconds to many minutes, so the plot states the limit and the run goes on.
    n_features = int(X_train_array.shape[1]) if getattr(X_train_array, "ndim", 1) == 2 else len(feature_names)
    limit = shap_feature_limit()
    if limit and n_features > limit:
        logger.warning("SHAP summary not computed: %d features, limit %d", n_features, limit)
        _save_note_figure(
            f"SHAP values were not computed.\nThe model has {n_features:,} features after encoding, "
            f"and the limit for this plot is {limit:,}.",
            f"{title_model(model_name)} | SHAP Summary Plot {label_suffix}".strip(),
            file_suffix,
            pdf_pages,
        )
        return None, None

    # Sample background data for faster computation (max 100 samples)
    # This reduces computation time significantly
    # Background and subset sampling both draw at random; an explicit generator
    # keeps the plot the same across two runs with the same seed.
    rng = np.random.RandomState(seed)
    _own_random.generator = np.random.RandomState(seed)
    n_samples = min(100, len(X_train_array))
    if len(X_train_array) > n_samples:
        # Use k-means to summarize background data
        try:
            background_data = shap.kmeans(X_train_array, n_samples)
            logger.debug(f"Using {n_samples} background samples (k-means summary) for SHAP computation")
        except Exception:
            # Fallback to random sampling if k-means fails
            indices = rng.choice(len(X_train_array), n_samples, replace=False)
            background_data = X_train_array[indices]
            logger.debug(f"Using {n_samples} background samples (random sample) for SHAP computation")
    else:
        background_data = X_train_array
        logger.debug(f"Using all {len(X_train_array)} samples for SHAP computation")

    # Create explainer with sampled background
    explainer = shap.KernelExplainer(model.predict, background_data)

    # Compute SHAP values for all training samples (or a subset if too many)
    # Limit to 200 samples for SHAP value computation to avoid long computation times
    max_shap_samples = min(200, len(X_train_array))
    if len(X_train_array) > max_shap_samples:
        indices = rng.choice(len(X_train_array), max_shap_samples, replace=False)
        X_shap = X_train_array[indices]
        logger.debug(f"Computing SHAP values for {max_shap_samples} samples (random subset)")
    else:
        X_shap = X_train_array

    # The time of the kernel method depends on the model, the feature count and the row
    # counts. A text column with 100 values on 600 rows took about 25 minutes, below
    # the feature limit. One row is timed, and above the limit the note takes the place
    # of the plot.
    seconds_limit = shap_time_limit()
    if seconds_limit:
        # When the model calls of the trial row alone would pass the limit, the trial is not run.
        estimate = _seconds_of_the_trial_row(model, X_shap, n_samples, n_features) * len(X_shap)
        if estimate <= seconds_limit * len(X_shap):
            estimate = _estimated_seconds(explainer, X_shap)
        if estimate > seconds_limit:
            logger.warning("SHAP summary not computed: estimated %.0f s, limit %.0f s", estimate, seconds_limit)
            _save_note_figure(
                f"SHAP values were not computed.\nThe estimated time for this plot is about "
                f"{max(1, round(estimate / 60)):,} minutes for {n_features:,} features after encoding, "
                f"and the limit is {max(1, round(seconds_limit / 60)):,} minutes.",
                f"{title_model(model_name)} | SHAP Summary Plot {label_suffix}".strip(),
                file_suffix,
                pdf_pages,
            )
            return None, None

    if on_row is not None:
        _count_rows(explainer, len(X_shap), on_row)
    shap_values = explainer.shap_values(X_shap)

    # Validate SHAP values
    if shap_values is None:
        raise ValueError("SHAP values computation returned None")

    # Convert to numpy array if needed
    if isinstance(shap_values, list):
        shap_values = np.array(shap_values)

    # Ensure shap_values and X_shap have compatible shapes
    if shap_values.shape[0] != X_shap.shape[0]:
        raise ValueError(f"SHAP values shape {shap_values.shape} doesn't match X_shap shape {X_shap.shape}")

    with drawing():
        _draw_summary(
            shap_values, X_shap, feature_names, model_name, pdf_pages, file_suffix, label_suffix, seed, output_scale
        )

    return shap_values, explainer  # Return both shap_values and explainer


def _draw_summary(
    shap_values, X_shap, feature_names, model_name, pdf_pages, file_suffix, label_suffix, seed, output_scale
):
    """Draw the summary of computed SHAP values and save it. Called inside drawing()."""
    # Create the summary plot
    # shap.summary_plot creates its own figure internally, so don't create one beforehand
    plot_created = False
    fig = None

    # record the figures open before the call, so only new figures are closed
    initial_fig_nums = set(plt.get_fignums())

    try:
        # shap.summary_plot creates its own figure and axes
        shap.summary_plot(shap_values, X_shap, feature_names=feature_names, show=False, rng=seed)
        plot_created = True
        # Get the current figure (created by shap.summary_plot)
        fig = plt.gcf()
    except Exception as e:
        logger.warning(f"shap.summary_plot failed: {e}. Trying alternative plot method...")
        # Close any figures created by shap.summary_plot before trying fallback
        current_fig_nums = set(plt.get_fignums())
        for fig_num in current_fig_nums - initial_fig_nums:
            plt.close(fig_num)
        # Fallback: use beeswarm plot
        try:
            shap.plots.beeswarm(shap_values, X_shap, feature_names=feature_names, show=False)
            plot_created = True
            fig = plt.gcf()
        except Exception as e2:
            logger.warning(f"shap.plots.beeswarm also failed: {e2}. Creating simple bar plot...")
            # Close any figures created by shap.plots.beeswarm before creating bar plot
            current_fig_nums = set(plt.get_fignums())
            for fig_num in current_fig_nums - initial_fig_nums:
                plt.close(fig_num)
            # Last resort: create a simple bar plot of mean absolute SHAP values
            fig, ax = plt.subplots(figsize=(10, 8))
            mean_shap = np.abs(shap_values).mean(axis=0)

            # Bug 2 Fix: Validate that mean_shap length matches feature_names length
            if len(mean_shap) == 0:
                plt.close(fig)  # close the new figure
                raise ValueError("No SHAP values to plot. Mean SHAP is empty.") from None
            if len(mean_shap) != len(feature_names):
                plt.close(fig)  # close the new figure
                raise ValueError(
                    f"SHAP values shape mismatch: {len(mean_shap)} SHAP values but {len(feature_names)} feature names. "
                    f"This indicates a data alignment issue."
                ) from None

            # Create the bar plot with validated data
            y_pos = np.arange(len(feature_names))
            ax.barh(y_pos, mean_shap)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(feature_names)
            # The values explain the output of the model. With a scaled or log target that
            # output is not in the units of the data, so the axis states the scale.
            ax.set_xlabel(f"Mean |SHAP value| ({output_scale})" if output_scale else "Mean |SHAP value|", fontsize=12)
            title_base = f"{title_model(model_name)} | SHAP Feature Importance (Mean Absolute)"
            title_with_label = f"{title_base} {label_suffix}" if label_suffix else title_base
            ax.set_title(title_with_label, fontsize=14, pad=20)
            ax.grid(axis="x", alpha=0.3)
            plot_created = True

    if not plot_created or fig is None:
        # close figures opened in this call before raising
        current_fig_nums = set(plt.get_fignums())
        for fig_num in current_fig_nums - initial_fig_nums:
            plt.close(fig_num)
        raise ValueError("Failed to create SHAP plot with any method")

    # Ensure the plot has content by checking figure size
    if fig.get_size_inches()[0] == 0 or fig.get_size_inches()[1] == 0:
        plt.close(fig)  # Close the invalid figure
        raise ValueError("SHAP plot figure has zero size")

    plt.tight_layout()

    # save the explicit figure, not the current figure left by earlier plots
    plot_filename = f"shap_summary{file_suffix}.png"
    plot_path = VIS_DIR / plot_filename
    fig.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor="white")
    logger.debug(f"SHAP plot saved to {plot_path}")

    # Verify file was created and has content
    if not plot_path.exists():
        plt.close(fig)  # Close figure before raising error
        raise FileNotFoundError(f"SHAP plot file was not created at {plot_path}")
    if plot_path.stat().st_size == 0:
        plt.close(fig)  # Close figure before raising error
        raise ValueError(f"SHAP plot file is empty at {plot_path}")

    # Save to PDF if provided
    if pdf_pages is not None:
        pdf_pages.savefig(fig, bbox_inches="tight", facecolor="white")

    # Bug 1 Fix: Close the specific figure we created
    plt.close(fig)

    # Clean up any remaining orphaned figures that may have been created during the process
    # (e.g., if shap.summary_plot created additional internal figures)
    current_fig_nums = set(plt.get_fignums())
    for fig_num in current_fig_nums - initial_fig_nums:
        plt.close(fig_num)

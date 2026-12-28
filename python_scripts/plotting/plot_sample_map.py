"""Sample map for Data Exploration: the rows of the file as points in two dimensions.

sample_map_table selects the numeric map columns, removes rows with a blank or a
non-finite value, and standardizes each column with its mean and standard deviation.
pca_coordinates projects the rows onto the first two principal components and returns
the share of variance and the weight of each column on each axis. tsne_coordinates
computes a t-SNE embedding with scikit-learn. draw_sample_map draws the points, with
a color for the values of one column of the file.

Principal components keep the directions with the largest variance, so distances
on a PCA map are distances in the two plotted directions. t-SNE keeps near
neighbors together and does not keep the distance between groups or the density
of a group, and its result depends on the perplexity and on the start positions
(van der Maaten and Hinton, 2008, J. Mach. Learn. Res. 9, 2579-2605; Wattenberg,
Viegas, and Johnson, 2016, Distill, doi:10.23915/distill.00002).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from python_scripts.plotting.plot_feature_map import principal_axes
from python_scripts.plotting.plot_style import drawing, legend_name

# t-SNE time grows faster than the row count, so a larger table is sampled.
MAX_TSNE_ROWS = 5000
# A scatter of more points than this hides the points under each other.
MAX_DRAWN_ROWS = 20000
MAX_COLOR_CLASSES = 20
# A numeric color column with this many values or fewer is drawn as classes.
MAX_NUMERIC_CLASSES = 10
DEFAULT_PERPLEXITY = 30.0
MIN_ROWS = 5


def sample_map_table(frame: pd.DataFrame, columns: list) -> tuple[pd.DataFrame, dict]:
    """Standardized map columns and a record of the rows and columns that were left out."""
    X = frame[list(columns)].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    kept = X.loc[finite]
    std = kept.std(ddof=0)
    constant = [str(c) for c in kept.columns[~(std > 0)]]
    kept = kept.loc[:, std > 0]
    info = {
        "rows_with_blank": int((~finite).sum()),
        "constant_columns": constant,
        "columns": [str(c) for c in kept.columns],
    }
    if kept.shape[1] == 0 or len(kept) == 0:
        return kept, info
    Z = (kept - kept.mean()) / kept.std(ddof=0)
    return Z, info


def pca_coordinates(Z: pd.DataFrame) -> tuple[np.ndarray, list[float], np.ndarray]:
    """Coordinates on PC1 and PC2, the share of variance of each, and the weights (2 by columns)."""
    values = Z.to_numpy(dtype=float)
    components, ratio = principal_axes(values, 2)
    return values @ components.T, ratio, components


def default_perplexity(n_rows: int) -> float:
    """30, or a third of the rows for a small table. scikit-learn needs a value below the row count."""
    return float(min(DEFAULT_PERPLEXITY, max(2.0, np.floor((n_rows - 1) / 3.0))))


def tsne_coordinates(Z: pd.DataFrame, perplexity: float, seed: int | None = None) -> tuple[np.ndarray, float]:
    """t-SNE coordinates and the Kullback-Leibler divergence at the end of the optimization.

    Without a seed the optimization starts from the PCA coordinates of the rows, and
    the same rows give the same map. With a seed the start is random, so maps of
    several seeds show which groups do not depend on the start.
    """
    from sklearn.manifold import TSNE

    model = TSNE(
        n_components=2,
        perplexity=float(perplexity),
        init="pca" if seed is None else "random",
        learning_rate="auto",
        random_state=0 if seed is None else int(seed),
    )
    coords = model.fit_transform(Z.to_numpy(dtype=float))
    return np.asarray(coords, dtype=float), float(model.kl_divergence_)


def color_values(column: pd.Series) -> tuple[str, pd.Series, str]:
    """How one column colors the points: ("numeric" | "class" | "none", values, reason for "none")."""
    numeric = pd.to_numeric(column, errors="coerce")
    present = column.notna()
    if present.sum() == 0:
        return "none", column, "has no values"
    if numeric[present].notna().all() and numeric[present].nunique() > MAX_NUMERIC_CLASSES:
        return "numeric", numeric.astype(float), ""
    labels = column.where(present).map(lambda v: v if pd.isna(v) else str(v))
    count = int(labels.nunique(dropna=True))
    if count > MAX_COLOR_CLASSES:
        return "none", column, f"has {count} values, and the map colors at most {MAX_COLOR_CLASSES}"
    return "class", labels, ""


def _class_order(labels: pd.Series) -> list[str]:
    values = [str(v) for v in pd.unique(labels.dropna())]
    try:
        return sorted(values, key=float)
    except ValueError:
        return sorted(values)


@drawing()
def draw_sample_map(
    coords: np.ndarray,
    out_path: Path,
    title: str,
    x_label: str,
    y_label: str,
    color_kind: str = "none",
    color: pd.Series | None = None,
    color_name: str = "",
    hide_ticks: bool = False,
    seed: int = 0,
) -> Path:
    """Draw the points. More than MAX_DRAWN_ROWS points are thinned at random for the figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = np.arange(len(coords))
    if len(idx) > MAX_DRAWN_ROWS:
        idx = np.sort(np.random.default_rng(seed).choice(idx, MAX_DRAWN_ROWS, replace=False))
    xy = coords[idx]
    values = color.iloc[idx] if color is not None else None
    size = 18 if len(xy) <= 500 else 12 if len(xy) <= 3000 else 6

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    if color_kind == "numeric" and values is not None:
        v = values.to_numpy(dtype=float)
        blank = ~np.isfinite(v)
        if blank.any():
            ax.scatter(
                xy[blank, 0], xy[blank, 1], s=size, color="#c9cfcd", edgecolors="none", label="no value", zorder=1
            )
            ax.legend(fontsize=7, frameon=False, loc="best")
        sc = ax.scatter(
            xy[~blank, 0], xy[~blank, 1], c=v[~blank], cmap="viridis", s=size, alpha=0.8, edgecolors="none", zorder=2
        )
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(color_name, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    elif color_kind == "class" and values is not None:
        labels = _class_order(values)
        cmap = plt.get_cmap("tab10" if len(labels) <= 10 else "tab20")
        arr = values.to_numpy(dtype=object)
        blank = pd.isna(arr)
        if blank.any():
            ax.scatter(
                xy[blank, 0], xy[blank, 1], s=size, color="#c9cfcd", edgecolors="none", label="no value", zorder=1
            )
        for i, lab in enumerate(labels):
            m = arr == lab
            ax.scatter(
                xy[m, 0],
                xy[m, 1],
                s=size,
                alpha=0.8,
                color=cmap(i % cmap.N),
                edgecolors="none",
                label=legend_name(lab),
                zorder=2,
            )
        ax.legend(fontsize=7, frameon=False, loc="best", title=color_name, title_fontsize=7)
    else:
        ax.scatter(xy[:, 0], xy[:, 1], s=size, alpha=0.7, color="#4c6f68", edgecolors="none", zorder=1)
    ax.set_xlabel(x_label, fontsize=9)
    ax.set_ylabel(y_label, fontsize=9)
    ax.tick_params(labelsize=8)
    if hide_ticks:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        ax.grid(True, alpha=0.3)
    ax.set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return out_path

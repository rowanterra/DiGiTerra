"""Feature-space map for the Inference page.

write_training_map is called by the pipelines with the raw numeric training
features and the training target. It standardizes the features with the training
mean and standard deviation, computes the first two principal components, and
writes the basis and the projected training rows to a JSON file in the output
directory.

plot_feature_map projects the rows of a prediction file onto that basis and draws
them over the training rows. A new row inside the training cloud is predicted by
interpolation; a row outside it is predicted by extrapolation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from python_scripts.plotting.plot_style import drawing, legend_name

logger = logging.getLogger(__name__)

MAP_FILE = "training_feature_map.json"
MAX_TRAINING_POINTS = 3000


def principal_axes(Z: np.ndarray, n: int = 2) -> tuple[np.ndarray, list[float]]:
    """First n principal axes of the standardized rows Z, and the share of variance of each axis.

    The sign of an axis is set so that its largest weight is positive, so a second
    computation on the same rows draws the same map.
    """
    _, s, vt = np.linalg.svd(Z, full_matrices=False)
    components = vt[:n].copy()
    for k in range(components.shape[0]):
        j = int(np.argmax(np.abs(components[k])))
        if components[k, j] < 0:
            components[k] = -components[k]
    variance = s**2
    total = variance.sum()
    ratio = (variance[:n] / total).tolist() if total > 0 else [0.0] * components.shape[0]
    return components, ratio


def write_training_map(X_train_raw: pd.DataFrame, y_train=None, out_dir: Path | str = ".") -> None:
    """Record a two-component PCA of the numeric training features."""
    try:
        path = Path(out_dir) / MAP_FILE
        X = X_train_raw.apply(pd.to_numeric, errors="coerce")
        X = X.loc[:, X.notna().sum() > 1]
        X = X.loc[:, X.std(ddof=0) > 0]
        if X.shape[1] < 2:
            path.unlink(missing_ok=True)
            return
        finite = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
        X = X.loc[finite]
        if len(X) < 3:
            path.unlink(missing_ok=True)
            return
        mean = X.mean()
        std = X.std(ddof=0)
        Z = ((X - mean) / std).to_numpy(dtype=float)
        components, ratio = principal_axes(Z)
        coords = Z @ components.T

        target_name = None
        target_values = None
        target_kind = None
        if y_train is not None:
            y = pd.DataFrame(y_train) if not isinstance(y_train, pd.DataFrame) else y_train
            if y.shape[1] >= 1:
                target_name = str(y.columns[0])
                col = y.iloc[:, 0].reindex(X.index)
                numeric = pd.to_numeric(col, errors="coerce")
                if numeric.notna().all() and numeric.nunique() > 10:
                    target_kind = "numeric"
                    target_values = numeric.astype(float).tolist()
                else:
                    target_kind = "class"
                    target_values = col.astype(str).tolist()

        idx = np.arange(len(coords))
        if len(idx) > MAX_TRAINING_POINTS:
            idx = np.sort(np.random.default_rng(0).choice(idx, MAX_TRAINING_POINTS, replace=False))
        record = {
            "columns": [str(c) for c in X.columns],
            "mean": [float(v) for v in mean],
            "std": [float(v) for v in std],
            "components": components.tolist(),
            "explained": [float(v) for v in ratio],
            "coords": coords[idx].tolist(),
            "n_training": int(len(coords)),
            "target_name": target_name,
            "target_kind": target_kind,
            "target_values": [target_values[i] for i in idx] if target_values is not None else None,
        }
        with open(path, "w") as f:
            json.dump(record, f)
    except Exception as e:  # a run must not fail because this record could not be written
        logger.debug("Training feature map not written: %s", e)


def project_rows(record: dict, rows: pd.DataFrame) -> tuple[np.ndarray, pd.Index]:
    """Project rows onto the stored basis. Rows with a blank or non-numeric value are left out."""
    cols = record["columns"]
    missing = [c for c in cols if c not in rows.columns]
    if missing:
        return np.empty((0, 2)), pd.Index([])
    X = rows[cols].apply(pd.to_numeric, errors="coerce")
    ok = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    X = X.loc[ok]
    Z = (X.to_numpy(dtype=float) - np.asarray(record["mean"])) / np.asarray(record["std"])
    return Z @ np.asarray(record["components"]).T, X.index


@drawing()
def plot_feature_map(
    map_path: Path,
    new_rows: pd.DataFrame,
    novel_mask: pd.Series | None,
    out_path: Path,
) -> Path | None:
    """Draw the training rows and the new rows on the first two principal components."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        with open(map_path) as f:
            record = json.load(f)
    except (OSError, ValueError):
        return None
    new_xy, new_index = project_rows(record, new_rows)
    train_xy = np.asarray(record["coords"], dtype=float)
    if train_xy.size == 0:
        return None

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    kind = record.get("target_kind")
    values = record.get("target_values")
    name = record.get("target_name") or "target"
    if kind == "numeric" and values is not None:
        sc = ax.scatter(
            train_xy[:, 0], train_xy[:, 1], c=values, cmap="viridis", s=14, alpha=0.75, edgecolors="none", zorder=1
        )
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label(f"{name} (training rows)", fontsize=8)
        cb.ax.tick_params(labelsize=7)
    elif kind == "class" and values is not None:
        labels = sorted(set(values))
        cmap = plt.get_cmap("tab10" if len(labels) <= 10 else "tab20")
        vals = np.asarray(values)
        for i, lab in enumerate(labels):
            m = vals == lab
            ax.scatter(
                train_xy[m, 0],
                train_xy[m, 1],
                s=14,
                alpha=0.7,
                color=cmap(i % cmap.N),
                edgecolors="none",
                label=legend_name(lab),
                zorder=1,
            )
    else:
        ax.scatter(
            train_xy[:, 0],
            train_xy[:, 1],
            s=14,
            alpha=0.6,
            color="#9aa7a3",
            edgecolors="none",
            label="training rows",
            zorder=1,
        )

    if len(new_xy):
        mask = np.zeros(len(new_xy), dtype=bool)
        if novel_mask is not None:
            mask = pd.Series(novel_mask).reindex(new_index).fillna(False).astype(bool).to_numpy()
        ax.scatter(
            new_xy[~mask, 0],
            new_xy[~mask, 1],
            s=46,
            facecolors="white",
            edgecolors="black",
            linewidths=1.1,
            label="new rows",
            zorder=3,
        )
        if mask.any():
            ax.scatter(
                new_xy[mask, 0],
                new_xy[mask, 1],
                s=52,
                marker="D",
                facecolors="black",
                edgecolors="black",
                label="new rows far from the training rows",
                zorder=4,
            )
    ex = record.get("explained") or [0.0, 0.0]
    ax.set_xlabel(f"PC1 ({100 * ex[0]:.0f}% of variance)", fontsize=9)
    ax.set_ylabel(f"PC2 ({100 * ex[1]:.0f}% of variance)", fontsize=9)
    ax.tick_params(labelsize=8)
    n_feat = len(record["columns"])
    ax.set_title(
        f"Feature space: {record.get('n_training', len(train_xy))} training rows and {len(new_xy)} new rows\n"
        f"Principal components of {n_feat} standardized numeric features",
        fontsize=9,
        loc="left",
    )
    ax.grid(True, alpha=0.3)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            handles,
            labels,
            fontsize=7,
            frameon=False,
            loc="best",
            title=name if kind == "class" else None,
            title_fontsize=7,
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return out_path

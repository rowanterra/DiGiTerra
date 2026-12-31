"""Graphics of a prediction with a model that was opened from a model file.

A model file has no training rows, so the graphics of a run in this session cannot be
drawn. The run record of the file states the smallest and largest value of each feature
in the training rows, and the predictions are in the session. These graphics use those
two sources and no training row.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

from python_scripts.plotting.plot_style import drawing

logger = logging.getLogger(__name__)

RANGES_FILE = "file_model_ranges.png"
PREDICTIONS_FILE = "file_model_predictions.png"
MEASURED_FILE = "file_model_measured.png"
FILES = (RANGES_FILE, PREDICTIONS_FILE, MEASURED_FILE)
MAX_FEATURES_DRAWN = 20
MAX_CLASSES_DRAWN = 20
MAX_POINTS_DRAWN = 5000
# The plum of the app (--app-plum), a pale wash of it, and a red for rows outside a range.
_PLUM = "#6a4a74"
_BAND = "#e7e1ea"
_OUTSIDE = "#b3261e"


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def stated_ranges(inputs, columns) -> list[dict]:
    """The numeric features of the record that have a range and a column in the new rows."""
    out = []
    for record in inputs or []:
        if not isinstance(record, dict) or record.get("kind") != "number":
            continue
        low, high = _number(record.get("min")), _number(record.get("max"))
        name = str(record.get("name"))
        if low is None or high is None or high < low or name not in columns:
            continue
        out.append({"name": name, "min": low, "max": high})
    return out


def _clean(ax) -> None:
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)


def _short(text, limit: int = 28) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


@drawing()
def plot_training_ranges(inputs, new_rows: pd.DataFrame, out_path: Path) -> dict | None:
    """Each feature of the new rows on the scale of its training range.

    The range of every feature is drawn from 0 to 1, so features with other units fit one
    axis. Returns the counts for the text of the page, or None when nothing was drawn.
    """
    import matplotlib.pyplot as plt

    ranges = stated_ranges(inputs, new_rows.columns)
    total = len(ranges)
    ranges = ranges[:MAX_FEATURES_DRAWN]
    if not ranges:
        return None
    n = len(ranges)
    fig, ax = plt.subplots(figsize=(8.0, max(2.4, 0.42 * n + 1.3)))
    rng = np.random.default_rng(0)
    outside_rows = pd.Series(False, index=new_rows.index)
    drew_outside = False
    for i, r in enumerate(ranges):
        y = n - 1 - i
        values = pd.to_numeric(new_rows[r["name"]], errors="coerce").dropna()
        width = r["max"] - r["min"]
        scaled = (values - r["min"]) / width if width > 0 else (values - r["min"]).clip(-1, 1) + 0.5
        out = (values < r["min"]) | (values > r["max"])
        outside_rows.loc[out[out].index] = True
        ax.plot([0.0, 1.0], [y, y], color=_BAND, linewidth=11, solid_capstyle="round", zorder=1)
        if len(scaled) > MAX_POINTS_DRAWN:
            keep = rng.choice(len(scaled), MAX_POINTS_DRAWN, replace=False)
            scaled, out = scaled.iloc[keep], out.iloc[keep]
        # A value far outside is drawn beside the track, clear of the numbers at its ends.
        shown = scaled.clip(-0.11, 1.11)
        jitter = rng.uniform(-0.13, 0.13, size=len(shown))
        inside = ~out.values
        ax.scatter(shown.values[inside], y + jitter[inside], s=30, color=_PLUM, alpha=0.8, linewidths=0, zorder=3)
        if out.any():
            drew_outside = True
            ax.scatter(
                shown.values[~inside], y + jitter[~inside], s=42, marker="D", color=_OUTSIDE, linewidths=0, zorder=4
            )
        ax.text(-0.17, y, f"{r['min']:.4g}", ha="right", va="center", fontsize=8, color="0.3")
        ax.text(1.17, y, f"{r['max']:.4g}", ha="left", va="center", fontsize=8, color="0.3")
        if out.any():
            ax.text(1.4, y, f"{int(out.sum())} outside", ha="left", va="center", fontsize=8, color=_OUTSIDE)
    ax.set_yticks(range(n))
    ax.set_yticklabels([_short(r["name"]) for r in reversed(ranges)], fontsize=9)
    ax.set_xlim(-0.36, 1.72 if drew_outside else 1.36)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["training minimum", "training maximum"], fontsize=8)
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=_BAND, label="training range"),
        plt.Line2D([], [], marker="o", linestyle="", color=_PLUM, label="new row"),
    ]
    if drew_outside:
        handles.append(
            plt.Line2D([], [], marker="D", linestyle="", color=_OUTSIDE, label="new row outside the training range")
        )
    fig.legend(handles=handles, loc="lower center", fontsize=8, frameon=False, ncol=len(handles))
    fig.suptitle("New rows and the training range of each feature", fontsize=10, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return {"features": n, "features_not_drawn": total - n, "rows_outside": int(outside_rows.sum())}


@drawing()
def plot_predictions(predicted: pd.Series, model_type: str, title: str, out_path: Path) -> dict | None:
    """A histogram of predicted numbers, or the count of rows for each predicted class or cluster."""
    import matplotlib.pyplot as plt

    predicted = predicted.dropna()
    if predicted.empty:
        return None
    numbers = pd.to_numeric(predicted, errors="coerce")
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    if model_type == "regression" and numbers.notna().all():
        ax.hist(numbers.values, bins=min(30, max(5, int(math.sqrt(len(numbers))))), color=_PLUM, edgecolor="white")
        ax.set_xlabel(title, fontsize=9)
        ax.set_ylabel("New rows", fontsize=9)
        kind, not_drawn = "histogram", 0
    else:
        counts = predicted.astype(str).value_counts()
        not_drawn = max(0, len(counts) - MAX_CLASSES_DRAWN)
        counts = counts.head(MAX_CLASSES_DRAWN)[::-1]
        bars = ax.barh([_short(c) for c in counts.index], counts.values, color=_PLUM, edgecolor="white", linewidth=0.7)
        ax.bar_label(bars, fontsize=8, padding=2)
        ax.set_xlabel("New rows", fontsize=9)
        ax.set_ylabel(title, fontsize=9)
        ax.xaxis.get_major_locator().set_params(integer=True)
        kind = "counts"
    ax.tick_params(labelsize=8)
    _clean(ax)
    fig.suptitle(f"{title} of the new rows", fontsize=9, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return {"kind": kind, "rows": int(len(predicted)), "not_drawn": not_drawn}


@drawing()
def plot_measured_numbers(measured, predicted, lower, upper, target: str, out_path: Path) -> dict | None:
    """Predicted against measured values of the new rows, with the line of equal values."""
    import matplotlib.pyplot as plt

    frame = pd.DataFrame(
        {"measured": pd.to_numeric(pd.Series(measured), errors="coerce"), "predicted": pd.Series(predicted)}
    )
    frame["lower"] = pd.Series(lower) if lower is not None else np.nan
    frame["upper"] = pd.Series(upper) if upper is not None else np.nan
    frame = frame[np.isfinite(frame["measured"]) & np.isfinite(frame["predicted"])]
    if frame.empty:
        return None
    if len(frame) > MAX_POINTS_DRAWN:
        frame = frame.sample(MAX_POINTS_DRAWN, random_state=0)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    bars = frame[np.isfinite(frame["lower"]) & np.isfinite(frame["upper"])]
    if len(bars):
        ax.vlines(
            bars["measured"],
            bars["lower"],
            bars["upper"],
            color="#c0a6c9",
            linewidth=0.9,
            zorder=2,
            label="90% interval",
        )
    ax.scatter(
        frame["measured"], frame["predicted"], s=22, color=_PLUM, alpha=0.85, linewidths=0, zorder=3,
        label="new row",
    )  # fmt: skip
    low = float(min(frame["measured"].min(), frame["predicted"].min()))
    high = float(max(frame["measured"].max(), frame["predicted"].max()))
    pad = (high - low) * 0.05 or 1.0
    ax.plot([low - pad, high + pad], [low - pad, high + pad], color="0.35", linewidth=0.9, linestyle="--", zorder=1,
            label="predicted equals measured")  # fmt: skip
    ax.set_xlim(low - pad, high + pad)
    ax.set_xlabel(f"Measured {target}", fontsize=9)
    ax.set_ylabel(f"Predicted {target}", fontsize=9)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    _clean(ax)
    fig.suptitle("Predicted and measured values of the new rows", fontsize=9, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return {"kind": "regression", "rows": int(len(frame)), "intervals": int(len(bars))}


@drawing()
def plot_measured_classes(labels, matrix, target: str, out_path: Path) -> dict | None:
    """The count of new rows for each measured class (rows) and predicted class (columns)."""
    import matplotlib.pyplot as plt

    table = np.asarray(matrix, dtype=float)
    if table.ndim != 2 or table.shape[0] != len(labels) or not 1 <= len(labels) <= MAX_CLASSES_DRAWN:
        return None
    n = len(labels)
    side = max(4.2, 0.55 * n + 2.4)
    fig, ax = plt.subplots(figsize=(side + 0.6, side))
    # The highest count stays a light purple, so the black numbers are readable on every cell.
    ax.imshow(table, cmap="Purples", vmin=0, vmax=max(1.0, table.max()) * 2.2)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{int(table[i, j])}", ha="center", va="center", fontsize=9, color="black")
    names = [_short(c, 16) for c in labels]
    ax.set_xticks(range(n))
    ax.set_xticklabels(names, fontsize=8, rotation=45 if n > 4 else 0, ha="right" if n > 4 else "center")
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xlabel(f"Predicted {target}", fontsize=9)
    ax.set_ylabel(f"Measured {target}", fontsize=9)
    ax.grid(False)
    fig.suptitle("Predicted and measured classes of the new rows", fontsize=9, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return {"kind": "classification", "rows": int(table.sum()), "classes": n}


def draw_file_model_graphics(folder: Path, manifest: dict, pred_df: pd.DataFrame, model_type: str, check) -> list[dict]:
    """Draw the graphics into `folder` and return one record for each, for the page.

    A record has the key, the label of the list, the file name, the description for a
    screen reader, and the note under the graphic. A graphic that fails is left out.
    """
    folder = Path(folder)
    for name in FILES:
        try:
            (folder / name).unlink(missing_ok=True)
        except OSError:
            pass
    out: list[dict] = []

    def add(key, label, file, alt, note):
        out.append({"key": key, "label": label, "file": file, "alt": alt, "note": note})

    pred_cols = [c for c in pred_df.columns if str(c).startswith("Predicted_")]
    try:
        counts = plot_training_ranges((manifest or {}).get("inputs"), pred_df, folder / RANGES_FILE)
        if counts:
            left_out = (
                f" The first {counts['features']} features are drawn, and {counts['features_not_drawn']} are not."
                if counts["features_not_drawn"]
                else ""
            )
            rows = counts["rows_outside"]
            add(
                "ranges",
                "New rows and training ranges",
                RANGES_FILE,
                f"Each new row on the training range of {counts['features']} features. "
                f"{rows} new {'row has' if rows == 1 else 'rows have'} a value outside a training range.",
                "The pale band is the range of a feature in the training rows, as the model file states it."
                + (" A red diamond is a new row outside that range." if rows else "")
                + left_out,
            )
    except Exception as e:
        logger.debug("Training ranges of a model file not drawn: %s", e)
    if pred_cols:
        first = pred_cols[0]
        title = "Predicted cluster" if model_type == "cluster" else f"Predicted {first[len('Predicted_') :]}"
        try:
            drawn = plot_predictions(pred_df[first], model_type, title, folder / PREDICTIONS_FILE)
            if drawn:
                counted = drawn["kind"] == "counts"
                add(
                    "predictions",
                    "Predictions",
                    PREDICTIONS_FILE,
                    (
                        f"Count of the {drawn['rows']} new rows for each value of {title}"
                        if counted
                        else f"Histogram of {title} for the {drawn['rows']} new rows"
                    ),  # fmt: skip
                    (
                        "The number of new rows for each predicted value."
                        if counted
                        else "The spread of the predicted values of the new rows."
                    )  # fmt: skip
                    + (f" {drawn['not_drawn']} values with fewer rows are not drawn." if drawn["not_drawn"] else ""),
                )
        except Exception as e:
            logger.debug("Predictions of a model file not drawn: %s", e)
    if isinstance(check, dict) and check.get("found") and pred_cols and model_type != "cluster":
        first = pred_cols[0]
        target = first[len("Predicted_") :]
        try:
            if check.get("kind") == "regression" and check.get("column") in pred_df.columns:
                lower = [c for c in pred_df.columns if str(c).startswith("lower_90")]
                upper = [c for c in pred_df.columns if str(c).startswith("upper_90")]
                drawn = plot_measured_numbers(
                    pred_df[check["column"]],
                    pd.to_numeric(pred_df[first], errors="coerce"),
                    pd.to_numeric(pred_df[lower[0]], errors="coerce") if lower else None,
                    pd.to_numeric(pred_df[upper[0]], errors="coerce") if upper else None,
                    target,
                    folder / MEASURED_FILE,
                )
                if drawn:
                    add(
                        "measured",
                        "Predicted and measured values",
                        MEASURED_FILE,
                        f"Predicted against measured {target} for {drawn['rows']} new rows",
                        "Each point is a new row with a measured value in the file. "
                        "On the dashed line, the predicted value equals the measured value."
                        + (" The vertical lines are the 90% intervals." if drawn["intervals"] else ""),
                    )
            elif check.get("kind") == "classification":
                drawn = plot_measured_classes(
                    check.get("labels") or [], check.get("confusion") or [], target, folder / MEASURED_FILE
                )
                if drawn:
                    add(
                        "measured",
                        "Predicted and measured classes",
                        MEASURED_FILE,
                        f"Count of {drawn['rows']} new rows by measured and predicted {target}",
                        "Each cell is the number of new rows with the measured class of its row "
                        "and the predicted class of its column.",
                    )
        except Exception as e:
            logger.debug("Measured values of a model file not drawn: %s", e)
    return out

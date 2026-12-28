"""What the graphics of a run show: curves, names, ticks, and the first page of the Graphics PDF."""

import uuid
from pathlib import Path

import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from core.flask_app import app
from python_scripts import app_exploration
from python_scripts.plotting import graphics_pdf
from python_scripts.plotting.plot_partial_dependence import _round_ticks
from python_scripts.plotting.plot_style import legend_name
from tests.unit.test_features_2026_12_19 import _run


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


@pytest.fixture
def drawn(monkeypatch):
    """The contents of each saved graphic, by file name, as they were when the file was written."""
    seen = {}
    pages = []
    original = matplotlib.figure.Figure.savefig

    def savefig(fig, target, *args, **kwargs):
        fig.canvas.draw()
        content = {
            "texts": [t.get_text() for t in fig.texts],
            "axes": [
                {
                    "lines": [(line.get_label(), np.asarray(line.get_xydata())) for line in ax.lines],
                    "legend": [t.get_text() for t in ax.get_legend().get_texts()] if ax.get_legend() else [],
                    "x_ticks": [t.get_text() for t in ax.get_xticklabels()],
                    "y_ticks": [t.get_text() for t in ax.get_yticklabels()],
                    "title": ax.get_title(),
                    "numbers_in_cells": len(ax.texts),
                }
                for ax in fig.axes
                if ax.get_visible()
            ],
            "legends": [[t.get_text() for t in legend.get_texts()] for legend in fig.legends],
        }
        if isinstance(target, (str, Path)):
            seen[Path(target).name] = content
        else:
            pages.append(content)
        return original(fig, target, *args, **kwargs)

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", savefig)
    seen["pages"] = pages
    return seen


def _table(n=160, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))


def _curve(content):
    """The longest line of a graphic, which is the curve and not the line of chance."""
    return max((xy for ax in content["axes"] for _, xy in ax["lines"]), key=len)


@pytest.mark.parametrize("names", [("neg", "pos"), (1, 2), (0, 1)])
def test_the_curves_of_two_classes_are_drawn_whatever_the_classes_are_called(client, drawn, names):
    """The ROC graphic had no curve for classes with names (0.2.2 to 2026-12-27)."""
    frame = _table()
    frame["y"] = np.where(frame["a"] + 0.4 * frame["b"] > 0, names[1], names[0])
    result = _run(client, frame, [0, 1, 2], [3], "Logistic_classifier")
    assert "error" not in result
    roc = _curve(drawn["roc_curve.png"])
    assert len(roc) > 3 and np.isfinite(roc).all()
    # The first class has the low scores and the second the high ones, so the curve is above chance.
    assert np.trapezoid(roc[:, 1], roc[:, 0]) > 0.9
    recall_precision = _curve(drawn["precision_recall_curve.png"])
    assert len(recall_precision) > 3 and recall_precision[:, 1].mean() > 0.8


def test_three_classes_have_one_curve_and_one_line_each_and_every_name_is_in_the_legend(client, drawn):
    frame = _table(240)
    frame["y"] = np.where(frame["a"] > 0.4, "_high", np.where(frame["a"] < -0.4, "low", "mid"))
    _run(client, frame, [0, 1, 2], [3], "RF_classifier", hyperparameters={"n_estimators": 10})
    for name in ("roc_curve_per_class.png", "precision_recall_curve.png"):
        legend = " ".join(drawn[name]["axes"][0]["legend"])
        for cls in ("_high", "low", "mid"):
            assert cls in legend, (name, legend)
    dependence = next(v for k, v in drawn.items() if k.startswith("partial_dependence"))
    assert [[t.strip("\u200a") for t in names] for names in dependence["legends"]] == [["_high", "low", "mid"]]
    panels = [ax for ax in dependence["axes"] if len(ax["lines"]) >= 3]
    assert len(panels) == 3
    # The classes follow the first column, so their lines differ in its panel.
    lines = [xy[:, 1] for _, xy in panels[0]["lines"][:3]]
    assert not np.allclose(lines[0], lines[1]) and not np.allclose(lines[1], lines[2])


def test_a_legend_keeps_a_name_that_starts_with_an_underscore():
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], label=legend_name("_site"))
    ax.plot([0, 1], [1, 0], label=legend_name("b"))
    assert [t.strip("\u200a") for t in ax.get_legend_handles_labels()[1]] == ["_site", "b"]
    plt.close(fig)


def test_the_ticks_of_a_scaled_axis_are_round_numbers_of_the_data():
    fig, ax = plt.subplots()
    ax.set_xlim(-2, 2)
    assert _round_ticks(ax.xaxis, lambda z: np.asarray(z) * 18.7 + 129.3, 4)
    labels = [float(t.get_text()) for t in ax.get_xticklabels()]
    assert len(labels) >= 3
    assert all(value % 10 == 0 for value in labels), labels
    np.testing.assert_allclose(ax.get_xticks() * 18.7 + 129.3, labels, atol=0.05)
    plt.close(fig)


def test_an_axis_without_a_usable_scale_keeps_its_ticks():
    fig, ax = plt.subplots()
    assert not _round_ticks(ax.xaxis, lambda z: np.zeros(len(z)), 4)
    assert not _round_ticks(ax.xaxis, lambda z: np.full(len(z), np.nan), 4)
    plt.close(fig)


def test_the_cluster_sizes_have_whole_numbers_on_both_axes(client, drawn):
    from sklearn.datasets import make_blobs

    points, _ = make_blobs(60, centers=3, random_state=0)
    frame = pd.DataFrame(points, columns=["a", "b"])
    _run(client, frame, [0, 1], [], "kmeans", hyperparameters={"n_clusters": 3})
    sizes = [v for k, v in drawn.items() if "size" in k and k.endswith(".png")]
    assert sizes, sorted(drawn)
    for ax in sizes[0]["axes"]:
        for label in ax["x_ticks"] + ax["y_ticks"]:
            if label:
                assert float(label.replace("−", "-")).is_integer(), label


def test_the_first_page_of_the_pdf_names_the_data_and_the_target(client, drawn):
    frame = _table()
    frame["y"] = 3 * frame["a"] + frame["b"]
    _run(client, frame, [0, 1, 2], [3], "Ridge")
    first = "\n".join(drawn["pages"][0]["texts"])
    assert "x.csv" in first
    assert "y" in first.split("Target")[-1]
    assert not any("x.csv" in "\n".join(page["texts"]) for page in drawn["pages"][1:])


def test_a_long_file_name_stays_inside_the_first_page(tmp_path, monkeypatch, drawn):
    monkeypatch.setattr(graphics_pdf, "VIS_DIR", tmp_path)
    graphics_pdf.begin_run_pdf([("Data file", "n" * 230 + ".csv"), ("Joined file", "")])
    try:
        fig = plt.figure()
        graphics_pdf.add_run_page(fig)
        plt.close(fig)
    finally:
        graphics_pdf.end_run_pdf()
    text = drawn["pages"][0]["texts"][1]
    assert all(len(line) <= 76 for line in text.split("\n"))
    assert "Joined" not in text
    assert len(drawn["pages"]) == 2
    # The file is closed, so it can be removed on Windows, and a later page is not written to it.
    (tmp_path / graphics_pdf.GRAPHICS_PDF).unlink()
    graphics_pdf.add_run_page(plt.figure())
    assert not (tmp_path / graphics_pdf.GRAPHICS_PDF).exists()
    plt.close("all")


@pytest.mark.parametrize("columns", [app_exploration.MAX_ANNOTATED_COLUMNS, app_exploration.MAX_ANNOTATED_COLUMNS + 1])
def test_a_wide_correlation_matrix_has_no_numbers_in_its_cells(client, drawn, columns):
    from tests.unit.test_features_2026_12_19 import _upload

    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(30, columns)), columns=[f"v{i}" for i in range(columns)])
    assert _upload(client, frame).status_code == 200
    answer = client.post(
        "/correlationMatrices",
        json={"colsIgnore": list(range(columns)), "dropMissing": "none", "imputeStrategy": "none", "dropZero": "none"},
    )
    assert answer.status_code == 200, answer.get_json()
    most = max((ax["numbers_in_cells"] for page in drawn["pages"] for ax in page["axes"]), default=0)
    others = max((ax["numbers_in_cells"] for k, v in drawn.items() if k != "pages" for ax in v["axes"]), default=0)
    assert (max(most, others) >= columns) == (columns <= app_exploration.MAX_ANNOTATED_COLUMNS)

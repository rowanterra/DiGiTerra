"""True/False features in What If and in the note of left-out columns, and graphics that cannot be drawn."""

import io

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from python_scripts.plotting import bundles, plot_style, visualize_predictions
from tests.unit.test_class_names_and_failed_folds import _predict, _run


def _table(blank: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    a, b = rng.normal(10, 3, 100), rng.normal(0, 1, 100)
    wet = pd.Series(b > 0)
    if blank:
        wet = wet.astype(object)
        wet[[4, 40]] = None
    return pd.DataFrame({"a": a, "wet": wet, "y": 2 * a + 5 * (b > 0) + rng.normal(0, 0.1, 100)})


def _codes(body) -> dict:
    return {w["code"]: w for w in body["data_checks"]["warnings"]}


@pytest.mark.parametrize("blank", [False, True])
@pytest.mark.parametrize("model", ["Ridge", "RF"])
def test_what_if_reads_an_encoded_true_false_column(blank, model):
    frame = _table(blank)
    client, _, _, folder = _run(frame, ["a", "wet"], ["y"], model, useTransformer="Yes", transformerCols=[1])
    form = client.get("/what-if?row=2").get_json()
    assert set(form["inputs"][1]["levels"]) >= {"True", "False"}
    for wet in (True, False):
        row = pd.DataFrame({"a": frame.a[:1], "wet": [wet]})
        expected = _predict(client, folder, row)[1]["Predicted_y"][0]
        values = dict(form["row"]["values"], wet=str(wet))
        answer = client.post("/what-if", json={"values": values, "curve": None})
        assert answer.status_code == 200, answer.get_json()
        assert answer.get_json()["outputs"][0]["value"] == pytest.approx(expected, rel=1e-6)


def test_a_true_false_feature_that_is_not_encoded_is_named():
    noted = _codes(_run(_table(), ["a", "wet"], ["y"], "Ridge")[2])
    assert noted["text_feature_left_out"]["columns"] == ["wet"]
    encoded = _run(_table(), ["a", "wet"], ["y"], "Ridge", useTransformer="Yes", transformerCols=[1])[2]
    assert "text_feature_left_out" not in _codes(encoded)


def _no_histogram(*_args, **_kwargs):
    raise ValueError("Too many bins for data range. Cannot create 15 finite-sized bins.")


def test_a_run_keeps_its_model_when_a_histogram_cannot_be_drawn(monkeypatch):
    import seaborn

    monkeypatch.setattr(seaborn, "histplot", _no_histogram)
    client, _, result, folder = _run(_table(), ["a"], ["y"], "Ridge")
    note = _codes(result)["graphics_not_drawn"]
    assert "Test residuals of y" in note["message"] and "Residuals histogram" in note["message"]
    assert "Too many bins" not in note["message"]
    assert "Predicted vs Actual of y" not in note["message"]
    for name in ("target_plot_residuals_1.png", "target_plot_pred_actual_1.png", "regression_residuals_hist.png"):
        assert (folder / name).stat().st_size > 0
    assert _predict(client, folder, _table())[1]["Predicted_y"].notna().all()


@pytest.mark.parametrize(
    "columns,target,model",
    [(["a"], ["y"], "RF"), (["a"], ["k"], "RF_classifier"), (["a", "y"], [], "kmeans")],
)
def test_no_single_graphic_stops_a_run(monkeypatch, columns, target, model):
    """Every figure of the run fails, and the run still has its model."""
    frame = _table()
    frame["k"] = np.where(frame.a > 10, "clay", "sand")

    def broken(*_args, **_kwargs):
        raise ValueError("no figure")

    for module in (bundles, visualize_predictions):
        monkeypatch.setattr(module.plt, "tight_layout", broken)
    client, store, result, _ = _run(frame, columns, target, model)
    assert store.get("model") is not None
    assert "graphics_not_drawn" in _codes(result)


def test_an_ordinary_run_has_no_such_note():
    frame = _table()
    frame["k"] = np.where(frame.a > 11, "clay", np.where(frame.a > 8, "sand", "silt"))
    for columns, target, model in (
        (["a"], ["y"], "SVM"),
        (["a", "y"], ["k"], "SVC_classifier"),
        (["a", "y"], [], "kmeans"),
    ):
        assert "graphics_not_drawn" not in _codes(_run(frame, columns, target, model)[2])


def test_the_note_picture_and_an_error_of_the_file(tmp_path):
    plot_style.begin_graphics_of_run()
    path = tmp_path / "graphic.png"
    with plot_style.graphic("Residuals", path), plot_style.drawing():
        plt.figure()
        raise ValueError("no")
    assert path.stat().st_size > 0 and plot_style.graphics_not_drawn() == ["Residuals"]
    assert not plt.get_fignums()
    with pytest.raises(PermissionError), plot_style.graphic("Residuals", path):
        raise PermissionError("open in another program")


def _wet_table(blank_in_training):
    rng = np.random.default_rng(9)
    frame = pd.DataFrame({"a": rng.normal(5, 1, 80), "wet": rng.random(80) < 0.5})
    frame["y"] = 2 * frame.a + 4 * frame.wet + rng.normal(0, 0.2, 80)
    if blank_in_training:
        frame["wet"] = frame.wet.astype(object)
        frame.loc[:7, "wet"] = None
    return frame


@pytest.mark.parametrize("encoded", [True, False])
@pytest.mark.parametrize("blank_in_training", [True, False])
def test_an_opened_model_predicts_a_true_false_feature_as_the_first_session(monkeypatch, blank_in_training, encoded):
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    frame = _wet_table(blank_in_training)
    settings = dict(useTransformer="Yes", transformerCols=[1]) if encoded else {}
    client, store, result, folder = _run(frame, ["a", "wet"], ["y"], **settings)
    assert "error" not in result, result
    complete = frame.dropna().drop(columns="y").reset_index(drop=True)
    files = {
        "words": complete,
        "numbers": complete.assign(wet=complete.wet.astype(int)),
        "with a blank": complete.assign(wet=complete.wet.astype(object).where(complete.index != 3)),
    }
    first = {name: client.post("/predict", data=_file(new)) for name, new in files.items()}
    values = {name: _values(folder) for name, new in files.items() if _posted(client, new)}
    bundle = client.get("/export-bundle").data
    opened = client.post("/import-bundle", data={"bundle": (io.BytesIO(bundle), "b.zip")})
    assert opened.status_code == 200, opened.get_json()
    for name, new in files.items():
        again = client.post("/predict", data=_file(new))
        assert again.status_code == first[name].status_code, (name, again.get_json())
        assert again.status_code in (200, 400), (name, again.get_json())
        if again.status_code == 200:
            np.testing.assert_allclose(_values(folder), values[name], atol=1e-9)
    assert first["words"].status_code == first["numbers"].status_code == 200
    np.testing.assert_allclose(values["words"], values["numbers"], atol=1e-9)


def _file(frame):
    return {"predictFile": (io.BytesIO(frame.to_csv(index=False).encode()), "new.csv")}


def _posted(client, frame):
    return client.post("/predict", data=_file(frame)).status_code == 200


def _values(folder):
    return pd.read_csv(folder / "predictions.csv")["Predicted_y"].to_numpy()


@pytest.mark.parametrize(
    "model", ["birch", "kmeans", "gmm", "meanshift", "minibatch_kmeans", "bisecting_kmeans", "affinity_propagation"]
)
def test_an_opened_cluster_model_with_a_category_predicts_as_the_first_session(monkeypatch, model):
    """Birch is written as its prediction state, which had lost the encoder of the category (0.3.0 too)."""
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"a": rng.normal(5, 1, 60), "site": np.where(rng.random(60) < 0.5, "u", "v")})
    frame["a"] += 8 * (frame.site == "u")
    settings = dict(useTransformer="Yes", transformerCols=[1], outputType="Cluster")
    client, store, result, folder = _run(frame, ["a", "site"], [], model, **settings)
    assert "error" not in result, result
    assert client.post("/predict", data=_file(frame)).status_code == 200
    first = pd.read_csv(folder / "predictions.csv")["Predicted_Cluster"].tolist()
    bundle = client.get("/export-bundle").data
    assert client.post("/import-bundle", data={"bundle": (io.BytesIO(bundle), "b.zip")}).status_code == 200
    again = client.post("/predict", data=_file(frame))
    assert again.status_code == 200, again.get_json()
    assert pd.read_csv(folder / "predictions.csv")["Predicted_Cluster"].tolist() == first

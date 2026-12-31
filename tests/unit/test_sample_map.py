"""Sample map of Data Exploration: PCA values compared with scikit-learn, t-SNE settings, sentences, and the route."""

import io
import uuid

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from app import app
from python_scripts.plotting import plot_sample_map as sm
from tests.unit.test_features_2026_12_19 import _upload

DISTANCE = "The distance between two groups and the size of a group have no meaning on a t-SNE map."
CHANGES = "The map changes with the perplexity and with a seed."


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _frame(n=120, seed=0):
    """Three groups of rows in 5 numeric columns, with a text column and a numeric target."""
    rng = np.random.default_rng(seed)
    group = np.repeat(["a", "b", "c"], n // 3)
    centers = {"a": 0.0, "b": 4.0, "c": 8.0}
    X = rng.normal(size=(n, 5)) + np.array([centers[g] for g in group])[:, None] * np.array([1, 0.5, 0, -1, 0.2])
    frame = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    frame.insert(0, "site", group)
    frame["y"] = frame.x0 * 2 + rng.normal(size=n)
    return frame


def _map(client, frame, **kw):
    assert _upload(client, frame).status_code == 200
    return client.post("/sample-map", json={"colsIgnore": "all", **kw})


def _csv(client, name):
    answer = client.get(f"/download/{name}")
    assert answer.status_code == 200, name
    return pd.read_csv(io.BytesIO(answer.data))


def test_pca_coordinates_and_variance_equal_scikit_learn():
    frame = _frame()[[f"x{i}" for i in range(5)]]
    Z, info = sm.sample_map_table(frame, list(frame.columns))
    coords, ratio, components = sm.pca_coordinates(Z)
    scaled = StandardScaler().fit_transform(frame)
    assert np.allclose(Z.to_numpy(), scaled, atol=1e-12)
    reference = PCA(n_components=2).fit(scaled)
    assert np.allclose(ratio, reference.explained_variance_ratio_, atol=1e-10)
    expected = reference.transform(scaled)
    for k in range(2):
        # The direction of a principal axis is free, so the comparison allows the opposite sign.
        sign = np.sign(components[k] @ reference.components_[k])
        assert np.allclose(coords[:, k], sign * expected[:, k], atol=1e-8)
        assert np.isclose(np.sum(components[k] ** 2), 1.0)
        assert components[k, np.argmax(np.abs(components[k]))] > 0
    assert info["rows_with_blank"] == 0 and info["constant_columns"] == []


def test_table_leaves_out_rows_with_a_blank_and_columns_with_one_value():
    frame = _frame()[[f"x{i}" for i in range(5)]].copy()
    frame.loc[3, "x1"] = np.nan
    frame.loc[7, "x2"] = np.inf
    frame["flat"] = 2.0
    Z, info = sm.sample_map_table(frame, list(frame.columns))
    assert len(Z) == len(frame) - 2 and 3 not in Z.index and 7 not in Z.index
    assert info == {"rows_with_blank": 2, "constant_columns": ["flat"], "columns": [f"x{i}" for i in range(5)]}
    assert np.allclose(Z.mean(), 0, atol=1e-12) and np.allclose(Z.std(ddof=0), 1, atol=1e-12)


def test_default_perplexity_is_below_the_row_count():
    assert sm.default_perplexity(5000) == 30
    assert sm.default_perplexity(91) == 30
    assert sm.default_perplexity(40) == 13
    for n in range(sm.MIN_ROWS, 60):
        assert 1 <= sm.default_perplexity(n) < n


def test_color_values_numeric_class_and_too_many_classes():
    kind, values, _ = sm.color_values(pd.Series(np.linspace(0, 1, 50)))
    assert kind == "numeric" and values.dtype == float
    kind, values, _ = sm.color_values(pd.Series([1, 2, 3] * 10))
    assert kind == "class" and set(values) == {"1", "2", "3"}
    kind, values, _ = sm.color_values(pd.Series(["a", None, "b"] * 5))
    assert kind == "class" and int(values.isna().sum()) == 5
    kind, _, reason = sm.color_values(pd.Series([f"s{i}" for i in range(21)]))
    assert kind == "none" and "21 values" in reason
    kind, _, reason = sm.color_values(pd.Series([None, None]))
    assert kind == "none"


def test_pca_route_writes_the_figure_the_coordinates_and_the_weights(client):
    frame = _frame()
    r = _map(client, frame, method="pca")
    assert r.status_code == 200, r.get_json()
    data = r.get_json()
    assert data["method"] == "pca" and data["rows"] == 120 and data["rows_left_out"] == 0
    assert data["columns"] == ["x0", "x1", "x2", "x3", "x4", "y"]
    numeric = frame.select_dtypes("number")
    reference = PCA(n_components=2).fit(StandardScaler().fit_transform(numeric))
    assert np.allclose(data["pca"]["explained"], reference.explained_variance_ratio_, atol=1e-10)
    assert np.isclose(data["pca"]["together"], sum(data["pca"]["explained"]))
    assert f"{100 * data['pca']['explained'][0]:.1f}%" in data["text"][1]
    assert client.get("/download/sample_map_pca.png").data[:8] == b"\x89PNG\r\n\x1a\n"
    coordinates = _csv(client, data["coordinates_file"])
    assert list(coordinates.columns) == ["File row", "PC1", "PC2"]
    assert coordinates["File row"].tolist() == list(range(2, 122))
    weights = _csv(client, data["pca"]["weights_file"])
    assert sorted(weights["column"]) == sorted(data["columns"])
    assert np.isclose((weights.PC1**2).sum(), 1) and np.isclose((weights.PC2**2).sum(), 1)
    largest = weights[["PC1", "PC2"]].abs().max(axis=1)
    assert largest.is_monotonic_decreasing
    assert data["pca"]["weights"][0]["column"] == weights.column[0]
    assert not any("t-SNE" in sentence for sentence in data["text"])
    first, second = (f"{100 * v:.1f}%" for v in data["pca"]["explained"])
    assert data["summary"] == f"PC1 has {first} of the variance and PC2 has {second}."


@pytest.mark.parametrize("method", ["pca", "tsne"])
def test_the_color_column_moves_no_point(client, method):
    frame = _frame()
    plain = _map(client, frame, method=method).get_json()
    base = _csv(client, plain["coordinates_file"])
    axes = list(base.columns[1:3])
    for color in ["y", "x0", "site"]:
        colored = client.post("/sample-map", json={"colsIgnore": "all", "method": method, "colorBy": color}).get_json()
        assert colored["columns"] == plain["columns"] and colored["rows"] == plain["rows"]
        coordinates = _csv(client, colored["coordinates_file"])
        assert np.array_equal(coordinates[axes].to_numpy(), base[axes].to_numpy())
        assert coordinates["File row"].tolist() == base["File row"].tolist()
    colored = client.post("/sample-map", json={"colsIgnore": "all", "method": method, "colorBy": "y"}).get_json()
    assert colored["color_by"] == "y" and colored["color_kind"] == "numeric"
    assert "The color column 'y' is also a map column, and the map uses its values." in colored["text"]
    by_text = client.post("/sample-map", json={"colsIgnore": "all", "method": method, "colorBy": "site"}).get_json()
    assert by_text["color_kind"] == "class" and not any("also a map column" in t for t in by_text["text"])
    assert _csv(client, by_text["coordinates_file"])["site"].tolist() == frame["site"].tolist()


def test_selected_columns_set_the_map_columns(client):
    frame = _frame()
    assert _upload(client, frame).status_code == 200
    data = client.post("/sample-map", json={"colsIgnore": [1, 2, 3], "method": "pca"}).get_json()
    assert data["columns"] == ["x0", "x1", "x2"]


def test_tsne_route_states_the_settings_and_the_limits_of_the_map(client):
    frame = _frame()
    r = _map(client, frame, method="tsne", colorBy="site", perplexity="20", seed="5")
    assert r.status_code == 200, r.get_json()
    data = r.get_json()
    assert data["tsne"]["perplexity"] == 20 and data["seed"] == 5 and data["tsne"]["rows"] == 120
    assert data["tsne"]["start"] == "random"
    assert "perplexity 20." in data["text"][0]
    assert data["text"][1] == "t-SNE started from random positions with seed 5."
    assert DISTANCE in data["text"]
    assert data["summary"] == DISTANCE
    assert any(sentence.startswith(CHANGES) for sentence in data["text"])
    assert "pca" not in data
    coordinates = _csv(client, data["coordinates_file"])
    assert list(coordinates.columns) == ["File row", "tSNE1", "tSNE2", "site"]
    assert np.isfinite(coordinates[["tSNE1", "tSNE2"]].to_numpy()).all()
    # The three groups of the table are far apart in the columns, so each sample has
    # its nearest map neighbor in its own group.
    xy = coordinates[["tSNE1", "tSNE2"]].to_numpy()
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2)
    np.fill_diagonal(d, np.inf)
    assert (coordinates.site.to_numpy()[d.argmin(axis=1)] == coordinates.site.to_numpy()).mean() > 0.95


def test_tsne_without_a_seed_draws_one_map_and_seeds_draw_other_maps(client):
    frame = _frame(60)
    assert _upload(client, frame).status_code == 200

    def run(seed):
        data = client.post("/sample-map", json={"colsIgnore": "all", "method": "tsne", "seed": seed}).get_json()
        return data, _csv(client, data["coordinates_file"])[["tSNE1", "tSNE2"]].to_numpy()

    plain, p1 = run("")
    _, p2 = run(None)
    first, a = run(1)
    _, b = run("1")
    _, c = run(2)
    assert plain["tsne"]["start"] == "pca" and plain["seed"] is None
    assert (
        plain["text"][1] == "t-SNE started from the PCA map. A repeat with this data and perplexity gives the same map."
    )
    assert first["tsne"]["perplexity"] == sm.default_perplexity(60) == 19
    assert np.array_equal(p1, p2)
    assert np.array_equal(a, b)
    assert not np.allclose(a, c)
    assert not np.allclose(a, p1)


def test_pca_does_not_read_the_seed_or_the_perplexity(client):
    frame = _frame(60)
    assert _upload(client, frame).status_code == 200
    plain = client.post("/sample-map", json={"colsIgnore": "all", "method": "pca"}).get_json()
    a = _csv(client, plain["coordinates_file"])
    other = client.post(
        "/sample-map", json={"colsIgnore": "all", "method": "pca", "seed": "x", "perplexity": "9999"}
    ).get_json()
    assert other["seed"] is None and other["text"] == plain["text"]
    assert a.equals(_csv(client, other["coordinates_file"]))


@pytest.mark.parametrize("perplexity", ["60", "500", "0", "-3", "abc", "nan"])
def test_tsne_refuses_a_perplexity_outside_the_range(client, perplexity):
    r = _map(client, _frame(60), method="tsne", perplexity=perplexity)
    assert r.status_code == 400
    assert "perplexity" in r.get_json()["error"]


def test_tsne_samples_a_large_table(client, monkeypatch):
    monkeypatch.setattr(sm, "MAX_TSNE_ROWS", 50)
    data = _map(client, _frame(120), method="tsne", seed=3).get_json()
    assert data["rows"] == 50 and data["rows_complete"] == 120
    assert "The map uses 50 of 120 samples, selected at random." in data["text"]
    assert len(_csv(client, data["coordinates_file"])) == 50


def test_rows_with_a_blank_and_constant_columns_are_stated(client):
    frame = _frame()
    frame.loc[[4, 9, 30], "x3"] = np.nan
    frame["flat"] = 1.0
    data = _map(client, frame, method="pca").get_json()
    assert data["rows"] == 117 and data["rows_left_out"] == 3
    assert any(sentence.startswith("3 rows are not on the map") for sentence in data["text"])
    assert data["constant_columns"] == ["flat"]
    assert any("flat" in sentence and "one value" in sentence for sentence in data["text"])
    rows = _csv(client, data["coordinates_file"])["File row"].tolist()
    assert 6 not in rows and 11 not in rows and 32 not in rows and len(rows) == 117
    # A fill keeps the rows on the map.
    filled = client.post(
        "/sample-map",
        json={"colsIgnore": "all", "method": "pca", "dropMissing": "all", "imputeStrategy": "mean"},
    ).get_json()
    assert filled["rows"] == 120 and filled["rows_left_out"] == 0


def test_color_column_with_many_values_or_blanks(client):
    frame = _frame()
    frame["id"] = [f"s{i}" for i in range(len(frame))]
    frame.loc[:9, "site"] = None
    data = _map(client, frame, method="pca", colorBy="id").get_json()
    assert data["color_kind"] == "none" and data["color_by"] is None
    assert any("120 values" in sentence and "no color" in sentence for sentence in data["text"])
    assert "120 values" in data["summary"] and "no color" in data["summary"]
    data = client.post("/sample-map", json={"colsIgnore": "all", "method": "pca", "colorBy": "site"}).get_json()
    assert data["color_kind"] == "class"
    assert "10 samples have no value in 'site' and are gray." in data["text"]


def test_refusals(client):
    assert client.post("/sample-map", json={"colsIgnore": "all"}).status_code == 400  # no file
    frame = _frame()
    assert _map(client, frame, method="umap").status_code == 400
    assert client.post("/sample-map", json={"method": "pca"}).status_code == 400
    assert client.post("/sample-map", json={"colsIgnore": [99], "method": "pca"}).status_code == 400
    assert client.post("/sample-map", json={"colsIgnore": "all", "colorBy": "nope"}).status_code == 400
    assert client.post("/sample-map", json={"colsIgnore": "all", "method": "tsne", "seed": "x"}).status_code == 400
    assert client.post("/sample-map", json={"colsIgnore": "all", "method": "tsne", "seed": -1}).status_code == 400
    assert client.post("/sample-map", json={"colsIgnore": "all", "method": "tsne", "seed": 1.5}).status_code == 400
    r = client.post("/sample-map", json={"colsIgnore": [0, 1], "method": "pca"})
    assert r.status_code == 400 and "2 or more numeric columns" in r.get_json()["error"]
    # Two numeric columns, and one of the two is the color column.
    r = client.post("/sample-map", json={"colsIgnore": [1, 2], "method": "pca", "colorBy": "x0"})
    assert r.status_code == 200 and len(r.get_json()["columns"]) == 2
    r = _map(client, _frame().head(4), method="pca")
    assert r.status_code == 400 and "5 or more rows" in r.get_json()["error"]


def test_a_column_name_that_starts_a_formula_is_text_in_the_files(client):
    frame = _frame().rename(columns={"x0": "=1+1", "site": "@site"})
    data = _map(client, frame, method="pca", colorBy="@site").get_json()
    assert "'=1+1" in _csv(client, data["pca"]["weights_file"])["column"].tolist()
    assert "'@site" in _csv(client, data["coordinates_file"]).columns


def test_sentences_of_the_map_follow_the_sentence_length_limit(client):
    frame = _frame()
    frame.loc[0, "x1"] = np.nan
    frame["flat"] = 0.0
    sentences = []
    for kw in ({"method": "pca", "colorBy": "site"}, {"method": "tsne", "colorBy": "y"}):
        sentences += _map(client, frame, **kw).get_json()["text"]
    for item in sentences:
        for sentence in item.replace("t-SNE", "tSNE").split(". "):
            assert len(sentence.split()) <= 25, sentence


def test_a_column_without_a_number_is_left_out_and_named(client):
    frame = _frame()
    frame["empty"] = np.nan
    data = _map(client, frame, method="pca").get_json()
    assert data["rows"] == 120 and data["empty_columns"] == ["empty"] and "empty" not in data["columns"]
    assert "1 column has no number and is not on the map: 'empty'." in data["text"]
    # The setting that removes rows with a blank in any column keeps the rows of the map.
    dropped = client.post(
        "/sample-map", json={"colsIgnore": "all", "method": "tsne", "dropMissing": "all", "imputeStrategy": "none"}
    )
    assert dropped.status_code == 200 and dropped.get_json()["rows"] == 120
    r = client.post("/sample-map", json={"colsIgnore": [1, 7], "method": "pca"})
    assert r.status_code == 400
    assert "1 column has no number and is not on the map: 'empty'." in r.get_json()["error"]


def test_too_few_columns_message_names_the_columns_with_one_value(client):
    frame = _frame()[["x0"]].copy()
    frame["flat"] = 3.0
    r = _map(client, frame, method="pca")
    assert r.status_code == 400 and "These columns have one value: 'flat'." in r.get_json()["error"]


def test_no_row_without_a_blank_has_its_own_message(client):
    frame = _frame(60)[["x0", "x1"]].copy()
    frame.loc[::2, "x0"] = np.nan
    frame.loc[1::2, "x1"] = np.nan
    r = _map(client, frame, method="pca")
    assert r.status_code == 400 and "No row is left for the map" in r.get_json()["error"]


def test_a_map_file_that_is_open_in_another_program_gives_a_message(client, monkeypatch):
    from python_scripts import app_exploration

    frame = _frame()
    assert _map(client, frame, method="pca").status_code == 200
    monkeypatch.setattr(app_exploration, "file_is_held", lambda path: path.name == "sample_map_pca_weights.csv")
    r = client.post("/sample-map", json={"colsIgnore": "all", "method": "pca"})
    assert r.status_code == 400
    message = r.get_json()["error"]
    assert "sample_map_pca_weights.csv" in message and "open in another program" in message
    # The t-SNE map does not write the weights file.
    assert client.post("/sample-map", json={"colsIgnore": "all", "method": "tsne"}).status_code == 200


@pytest.mark.parametrize(
    "route, body",
    [
        ("/sample-map", {"colsIgnore": "all", "method": "pca"}),
        ("/correlationMatrices", {"colsIgnore": "all"}),
        ("/pairplot", {"colsIgnore": "all", "x": "x0", "y": "x1"}),
    ],
)
def test_a_refused_write_gives_a_message_and_not_status_500(client, monkeypatch, route, body):
    """Errno 13 at the write, as on Windows for a file that a spreadsheet program has open."""
    import matplotlib.figure
    import seaborn

    assert _upload(client, _frame()).status_code == 200

    def refuse(self, path, *args, **kwargs):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", refuse)
    monkeypatch.setattr(seaborn.axisgrid.Grid, "savefig", refuse)
    r = client.post(route, json=body)
    assert r.status_code == 400, r.get_json()
    assert "is open in another program" in r.get_json()["error"] and ".png" in r.get_json()["error"]

"""A model file written for another person, and its use in a copy of DiGiTerra that did not train it.

The sender and the recipient are two installations with two signing keys. The tests
set DIGITERRA_BUNDLE_KEY to one key for the export and to another for the import,
which is what two computers have.
"""

import io
import json
import uuid
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.state import get_session_storage
from python_scripts.reporting import artifact
from python_scripts.reporting.bundle import (
    MAX_SHARE_NOTE,
    BundleError,
    input_record,
    load_bundle,
    load_shared_bundle,
    model_summary,
    output_record,
    read_manifest,
)
from tests.unit.test_bundle import _train_in_session

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
DIABETES = ROOT / "examples" / "diabetes.csv"
SENDER_KEY = "sender-installation-key"
RECIPIENT_KEY = "recipient-installation-key"


@pytest.fixture
def client(monkeypatch):
    from app import app

    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    monkeypatch.setenv("DIGITERRA_ALLOW_OTHER_BUNDLES", "1")
    app.config["TESTING"] = True
    return app.test_client()


_SENDERS: dict = {}


def _shared_file(client, monkeypatch, query="share=1", extra=None) -> tuple[bytes, list]:
    """Train as the sender, predict five rows, and return (file bytes, sender predictions).

    One sender session per model serves the tests of this file, since a run takes
    several seconds. Each call exports again with its own query.
    """
    monkeypatch.setenv("DIGITERRA_BUNDLE_KEY", SENDER_KEY)
    model = (extra or {}).get("models", "Linear")
    if model not in _SENDERS:
        sid = uuid.uuid4().hex
        _train_in_session(sid, extra)
        client.set_cookie("digiterra_session", sid)
        _SENDERS[model] = (sid, _predict(client))
    sid, sender = _SENDERS[model]
    client.set_cookie("digiterra_session", sid)
    r = client.get(f"/export-bundle?{query}")
    assert r.status_code == 200, r.get_json()
    return r.data, sender


def _new_rows() -> bytes:
    return pd.read_csv(DIABETES).iloc[:5, :-1].to_csv(index=False).encode()


def _predict(client, data: bytes | None = None):
    r = client.post("/predict", data={"predictFile": (io.BytesIO(data or _new_rows()), "new.csv")})
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    return next(iter(body["predictions_preview"].values()))


def _as_recipient(client, monkeypatch) -> str:
    monkeypatch.setenv("DIGITERRA_BUNDLE_KEY", RECIPIENT_KEY)
    sid = uuid.uuid4().hex
    client.set_cookie("digiterra_session", sid)
    return sid


def _rezip(data: bytes, change) -> bytes:
    src = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name in src.namelist():
            payload = change(name, src.read(name))
            if payload is not None:
                z.writestr(name, payload)
    return out.getvalue()


def _post(client, url, data: bytes, **form):
    return client.post(url, data={"bundle": (io.BytesIO(data), "model.zip"), **form})


def test_a_file_of_another_installation_opens_only_on_request_and_predicts_the_same(client, monkeypatch):
    data, sender = _shared_file(client, monkeypatch)
    sid = _as_recipient(client, monkeypatch)

    refused = _post(client, "/import-bundle", data)
    assert refused.status_code == 400
    assert "signature does not verify" in refused.get_json()["error"]
    assert get_session_storage(sid).get("model") is None

    opened = _post(client, "/import-bundle", data, accept_other="1")
    assert opened.status_code == 200, opened.get_json()
    assert opened.get_json()["origin"] == "other"
    assert _predict(client) == sender

    state = client.get("/loaded-model").get_json()
    assert state["has_model"] and state["loaded"] and state["summary"]["origin"] == "other"


def test_a_deployment_without_the_switch_keeps_the_rule_of_one_key(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)
    _as_recipient(client, monkeypatch)
    monkeypatch.delenv("DIGITERRA_ALLOW_OTHER_BUNDLES")
    assert client.get("/import-bundle").get_json() == {"allowed": True, "other_allowed": False}
    r = _post(client, "/import-bundle", data, accept_other="1")
    assert r.status_code == 400 and "signature does not verify" in r.get_json()["error"]
    assert _post(client, "/inspect-bundle", data).get_json()["other_allowed"] is False
    monkeypatch.delenv("DIGITERRA_ALLOW_BUNDLE_IMPORT")
    assert _post(client, "/inspect-bundle", data).status_code == 403


def test_the_summary_is_read_from_the_record_and_the_model_is_not_read(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch, "share=1&note=Progression+score.+For+teaching.")
    _as_recipient(client, monkeypatch)
    # A model member that is not a model: the summary still comes back.
    broken = _rezip(data, lambda name, payload: b"not a model" if name == "model.skops" else payload)
    r = _post(client, "/inspect-bundle", broken)
    assert r.status_code == 200, r.get_json()
    summary = r.get_json()["summary"]
    assert summary["origin"] == "other"
    assert summary["note"] == "Progression score. For teaching."
    assert summary["problem_type"] == "regression" and summary["targets"] == ["target"]
    assert [i["name"] for i in summary["inputs"]] == list(pd.read_csv(DIABETES).columns[:-1])
    assert all(i["kind"] == "number" and i["min"] <= i["max"] for i in summary["inputs"])
    assert summary["outputs"][0]["kind"] == "number"
    assert summary["training_rows_in_model"] is None
    # The import of the same file is refused, because the hash of the model differs.
    assert _post(client, "/import-bundle", broken, accept_other="1").status_code == 400


def test_a_shared_file_leaves_out_the_workbook_and_the_plots_unless_asked(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)
    names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
    assert names == {"manifest.json", "model_card.json", "model_card.html", "model.skops"}
    manifest = read_manifest(io.BytesIO(data))
    assert manifest["share"] == {"note": "", "training_rows_in_model": None, "files": []}
    long_note = "n" * (MAX_SHARE_NOTE + 50)
    r = client.get(f"/export-bundle?share=1&note={long_note}")
    assert len(read_manifest(io.BytesIO(r.data))["share"]["note"]) == MAX_SHARE_NOTE
    # The ordinary Model ZIP of the same session has no share block.
    assert "share" not in read_manifest(io.BytesIO(client.get("/export-bundle").data))


def test_a_changed_model_of_another_installation_is_refused(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)
    _as_recipient(client, monkeypatch)
    changed = _rezip(data, lambda name, payload: payload + b"\x00" if name == "model.skops" else payload)
    r = _post(client, "/import-bundle", changed, accept_other="1")
    assert r.status_code == 400 and "does not match the hash" in r.get_json()["error"]


def test_a_file_without_a_hash_or_in_an_older_format_is_not_opened_from_another_installation(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)
    _as_recipient(client, monkeypatch)

    def edit(change):
        def apply(name, payload):
            if name != "manifest.json":
                return payload
            manifest = json.loads(payload)
            change(manifest)
            return json.dumps(manifest).encode()

        return _rezip(data, apply)

    no_hash = edit(lambda m: m["artifact"].pop("sha256"))
    assert _post(client, "/import-bundle", no_hash, accept_other="1").status_code == 400
    older = edit(lambda m: m.update(format="digiterra-bundle/2"))
    assert _post(client, "/import-bundle", older, accept_other="1").status_code == 400
    pickle_name = _rezip(data, lambda name, payload: payload)
    renamed = io.BytesIO()
    with zipfile.ZipFile(renamed, "w") as z:
        src = zipfile.ZipFile(io.BytesIO(pickle_name))
        for name in src.namelist():
            z.writestr("model.joblib" if name == "model.skops" else name, src.read(name))
    assert _post(client, "/import-bundle", renamed.getvalue(), accept_other="1").status_code == 400


def test_an_altered_file_of_this_installation_is_refused_also_on_request(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)

    def edit(name, payload):
        if name != "manifest.json":
            return payload
        manifest = json.loads(payload)
        manifest["metrics"]["valscore"] = "0.999"
        return json.dumps(manifest).encode()

    r = _post(client, "/import-bundle", _rezip(data, edit), accept_other="1")
    assert r.status_code == 400 and "run record" in r.get_json()["error"]


def test_a_type_outside_the_allowlist_is_refused_from_another_installation(tmp_path, monkeypatch):
    import skops.io as sio
    from sklearn.gaussian_process.kernels import RBF

    from python_scripts.reporting.bundle import BUNDLE_FORMAT, sha256_bytes

    model_bytes = sio.dumps({"model": RBF()})
    manifest = {
        "format": BUNDLE_FORMAT,
        "model": {"name": "x"},
        "artifact": {"sha256": sha256_bytes(model_bytes), "key_id": "0123456789abcdef"},
    }
    path = tmp_path / "b.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        z.writestr("model.skops", model_bytes)
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    monkeypatch.setenv("DIGITERRA_BUNDLE_KEY", RECIPIENT_KEY)
    with pytest.raises(BundleError, match="does not load"):
        load_shared_bundle(path, accept_other=True)
    with pytest.raises(BundleError, match="signature does not verify"):
        load_bundle(path)


def test_text_in_a_number_column_of_a_loaded_model_is_named(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)
    _as_recipient(client, monkeypatch)
    assert _post(client, "/import-bundle", data, accept_other="1").status_code == 200
    rows = pd.read_csv(DIABETES).iloc[:5, :-1].astype(object)
    rows.iloc[1, 2] = "heavy"
    r = client.post("/predict", data={"predictFile": (io.BytesIO(rows.to_csv(index=False).encode()), "new.csv")})
    assert r.status_code == 400
    assert "text where the model expects numbers" in r.get_json()["error"] and "heavy" in r.get_json()["error"]


def test_a_record_without_column_kinds_still_answers_text_with_a_plain_message(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)
    monkeypatch.setenv("DIGITERRA_BUNDLE_KEY", SENDER_KEY)
    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    assert _post(client, "/import-bundle", data).status_code == 200
    store = get_session_storage(client.get_cookie("digiterra_session").value)
    store["input_kinds"] = None
    rows = pd.read_csv(DIABETES).iloc[:5, :-1].astype(object)
    rows.iloc[1, 2] = "heavy"
    r = client.post("/predict", data={"predictFile": (io.BytesIO(rows.to_csv(index=False).encode()), "new.csv")})
    assert r.status_code == 400 and "expects a number" in r.get_json()["error"]


def test_the_template_has_the_feature_names_and_no_rows(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)
    _as_recipient(client, monkeypatch)
    assert client.get("/model-template.csv").status_code == 404
    assert _post(client, "/import-bundle", data, accept_other="1").status_code == 200
    r = client.get("/model-template.csv")
    text = r.data.decode("utf-8-sig")
    assert text.strip().split(",") == list(pd.read_csv(DIABETES).columns[:-1])
    assert len(text.strip().splitlines()) == 1


def test_a_run_after_a_loaded_model_clears_the_record_of_the_file(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)
    sid = _as_recipient(client, monkeypatch)
    assert _post(client, "/import-bundle", data, accept_other="1").status_code == 200
    # An export of the received model states that another installation wrote the model.
    again = read_manifest(io.BytesIO(client.get("/export-bundle?share=1").data))
    assert again["received"]["origin"] == "other"
    _train_in_session_keeping_store(sid)
    assert client.get("/loaded-model").get_json() == {"has_model": True, "loaded": False}
    assert "received" not in read_manifest(io.BytesIO(client.get("/export-bundle").data))


def _train_in_session_keeping_store(sid):
    """A training run in a session that already holds a loaded model."""
    from python_scripts import config
    from python_scripts.app_model_training import run_model_training
    from python_scripts.preprocessing.progress_tracker import get_result, remove_tracker
    from tests.unit.test_pipelines import BASE

    store = get_session_storage(sid)
    df = pd.read_csv(DIABETES)
    store["data"] = df
    n = len(df.columns)
    payload = dict(BASE, indicators=list(range(n - 1)), predictors=[n - 1], models="Linear", seedValue=7)
    token = config.set_session_scope(sid)
    try:
        run_model_training(sid, payload, sid, lambda s: get_session_storage(s))
        result = get_result(sid)
    finally:
        config.reset_session_scope(token)
    remove_tracker(sid)
    assert result is not None and "error" not in result, result


def test_column_records_state_number_ranges_and_category_values():
    frame = pd.DataFrame(
        {
            "depth": [1.5, 3.0, None, 2.0],
            "site": ["b", "a", "b", None],
            "iron": ["<0.5", "1.2", "3.4", "2.0"],
            "y": [1.0, 2.0, 3.0, 4.0],
            "kind": ["x", "y", "x", "y"],
        }
    )
    store = {"data": frame, "feature_order": ["depth", "site", "iron", "gone"], "predictor_names": ["y"]}
    inputs = input_record(store)
    assert inputs[0] == {"name": "depth", "kind": "number", "min": 1.5, "max": 3.0}
    assert inputs[1] == {"name": "site", "kind": "category", "levels": ["a", "b"], "level_count": 2}
    assert inputs[2] == {"name": "iron", "kind": "number", "min": 1.2, "max": 3.4}
    assert inputs[3] == {"name": "gone", "kind": "unknown"}
    assert output_record(store, "regression") == [{"name": "y", "kind": "number", "min": 1.0, "max": 4.0}]
    store["predictor_names"] = ["kind"]
    assert output_record(store, "classification")[0]["levels"] == ["x", "y"]
    assert output_record(store, "cluster") is None
    # A record from before these fields has the names alone.
    old = model_summary({"model": {"features": ["a", "b"]}})
    assert old["inputs"] == [{"name": "a", "kind": "unknown"}, {"name": "b", "kind": "unknown"}]


# ---------------------------------------------------------------------------
# Rows of the training data inside the fitted model.


def _fit(model):
    df = pd.read_csv(DIABETES)
    X, y = df.iloc[:, :-1].to_numpy(float), df.iloc[:, -1].to_numpy(float)
    return model.fit(X, y), X


def _rows_read_back(model, X) -> int:
    """Training rows found in any two-dimensional array of the model after a write and a read."""
    back = artifact.loads(artifact.dumps({"model": model}))["model"]
    found = 0
    for value in vars(back).values():
        if isinstance(value, np.ndarray) and value.ndim == 2 and value.shape[1] == X.shape[1]:
            found = max(found, sum(bool((np.abs(X - row).max(axis=1) < 1e-9).any()) for row in value))
    return found


@pytest.mark.parametrize("name", ["KNeighborsRegressor", "SVR", "KernelRidge"])
def test_models_that_keep_training_rows_are_reported(name):
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR

    model, X = _fit({"KNeighborsRegressor": KNeighborsRegressor, "SVR": SVR, "KernelRidge": KernelRidge}[name]())
    held = artifact.training_rows_held({"model": model})
    assert held is not None
    assert held["rows"] == _rows_read_back(model, X) > 0


@pytest.mark.parametrize("name", ["LinearRegression", "RandomForestRegressor", "GradientBoostingRegressor"])
def test_models_that_keep_no_training_rows_are_not_reported(name):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression

    classes = {
        "LinearRegression": LinearRegression,
        "RandomForestRegressor": lambda: RandomForestRegressor(n_estimators=5, random_state=0),
        "GradientBoostingRegressor": lambda: GradientBoostingRegressor(n_estimators=5, random_state=0),
    }
    model, X = _fit(classes[name]())
    assert artifact.training_rows_held({"model": model}) is None
    assert _rows_read_back(model, X) == 0


def test_a_shared_file_of_a_model_that_keeps_rows_states_the_count(client, monkeypatch):
    from sklearn.neighbors import KNeighborsRegressor

    _shared_file(client, monkeypatch)
    store = get_session_storage(_SENDERS["Linear"][0])
    trained = store["model"]
    # A run of a neighbor model takes over a minute, so the fitted model of the
    # session is replaced by a neighbor model for the two requests.
    store["model"] = KNeighborsRegressor().fit(*_small_data())
    try:
        info = client.get("/share-info").get_json()
        manifest = read_manifest(io.BytesIO(client.get("/export-bundle?share=1").data))
    finally:
        store["model"] = trained
    assert info["training_rows_in_model"]["rows"] == 80 and info["reveals"]
    assert manifest["share"]["training_rows_in_model"]["rows"] == 80
    assert model_summary(manifest)["training_rows_in_model"]["rows"] == 80


# ---------------------------------------------------------------------------
# Index arrays of the fitted objects.


def _small_data():
    rng = np.random.default_rng(0)
    return rng.random((80, 4)), rng.random(80)


def _bad_tree():
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.tree._tree import Tree

    X, y = _small_data()
    model = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, y)
    state = model.tree_.__getstate__()
    nodes = state["nodes"].copy()
    nodes["left_child"][0] = 500_000_000
    state["nodes"] = nodes
    tree = Tree(4, np.array([1], dtype=np.intp), 1)
    tree.__setstate__(state)
    model.tree_ = tree
    return model


def _bad_tree_feature():
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.tree._tree import Tree

    X, y = _small_data()
    model = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, y)
    state = model.tree_.__getstate__()
    nodes = state["nodes"].copy()
    nodes["feature"][0] = 4_000
    state["nodes"] = nodes
    tree = Tree(4, np.array([1], dtype=np.intp), 1)
    tree.__setstate__(state)
    model.tree_ = tree
    return model


def _bad_forest():
    from sklearn.ensemble import RandomForestRegressor

    X, y = _small_data()
    model = RandomForestRegressor(n_estimators=3, max_depth=3, random_state=0).fit(X, y)
    model.estimators_[2].tree_ = _bad_tree().tree_
    return model


def _bad_hist():
    from sklearn.ensemble import HistGradientBoostingRegressor

    X, y = _small_data()
    model = HistGradientBoostingRegressor(max_iter=3, random_state=0).fit(X, y)
    model._predictors[0][0].nodes["left"][0] = 4_000_000
    return model


def _bad_neighbors():
    from sklearn.neighbors import KDTree, KNeighborsRegressor

    X, y = _small_data()
    model = KNeighborsRegressor(algorithm="kd_tree").fit(X, y)
    state = list(model._tree.__getstate__())
    index = np.asarray(state[1]).copy()
    index[0] = 10_000_000
    state[1] = index
    tree = KDTree.__new__(KDTree)
    tree.__setstate__(tuple(state))
    model._tree = tree
    return model


def _bad_svm():
    from sklearn.svm import SVR

    X, y = _small_data()
    model = SVR().fit(X, y)
    model._n_support = np.array([model.support_vectors_.shape[0] + 1000], dtype=np.int32)
    return model


def _bad_centers():
    from sklearn.cluster import KMeans

    X, _ = _small_data()
    model = KMeans(n_clusters=3, n_init=1, random_state=0).fit(X)
    model.cluster_centers_ = model.cluster_centers_[:, :2].copy()
    return model


@pytest.mark.parametrize(
    "build, words",
    [
        (_bad_tree, "child index"),
        (_bad_tree_feature, "feature the model does not have"),
        (_bad_forest, "child index"),
        (_bad_hist, "gradient boosting tree"),
        (_bad_neighbors, "neighbor tree"),
        (_bad_svm, "support vector"),
        (_bad_centers, "centers"),
    ],
)
def test_an_index_outside_its_array_is_refused_before_a_prediction(build, words):
    problem = artifact.structure_problem({"model": build()})
    assert problem and words in problem
    with pytest.raises(artifact.ArtifactError, match="did not load"):
        artifact.check_structure({"model": build()})


def test_fitted_models_of_each_checked_kind_pass_the_structure_check():
    from sklearn.cluster import KMeans
    from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest, RandomForestRegressor
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVC, SVR, NuSVC, NuSVR

    X, y = _small_data()
    labels = (y > 0.5).astype(int)
    models = [
        RandomForestRegressor(n_estimators=3, random_state=0).fit(X, y),
        HistGradientBoostingRegressor(max_iter=3).fit(X, y),
        KNeighborsRegressor(algorithm="kd_tree").fit(X, y),
        SVR().fit(X, y),
        NuSVR().fit(X, y),
        NuSVC().fit(X, labels),
        SVC(probability=True).fit(X, labels),
        KMeans(n_clusters=3, n_init=1, random_state=0).fit(X),
        IsolationForest(n_estimators=5, random_state=0).fit(X),
    ]
    for model in models:
        back = artifact.loads(artifact.dumps({"model": model}))
        assert artifact.structure_problem(back) is None, type(model).__name__


# --- sender identity ---------------------------------------------------------------------


def _identity(monkeypatch, folder: Path) -> None:
    """Use `folder` as the place of the sender key and the trusted list, as one installation has."""
    from python_scripts.reporting import sender_identity

    folder.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(sender_identity, "_support_file", lambda name: folder / name)


def _signed_file(client, monkeypatch, tmp_path, query="share=1") -> tuple[bytes, str]:
    """A shared file written under the sender's identity, and the sender code."""
    from python_scripts.reporting import sender_identity

    _identity(monkeypatch, tmp_path / "sender")
    data, _ = _shared_file(client, monkeypatch, query)
    code = sender_identity.own_identity()["code"]
    _identity(monkeypatch, tmp_path / "recipient")
    _as_recipient(client, monkeypatch)
    return data, code


def _edit_manifest(data: bytes, edit) -> bytes:
    def change(name, payload):
        if name != "manifest.json":
            return payload
        manifest = json.loads(payload)
        edit(manifest)
        return json.dumps(manifest).encode()

    return _rezip(data, change)


def test_a_shared_file_states_a_sender_code_that_the_recipient_can_check(client, monkeypatch, tmp_path):
    data, code = _signed_file(client, monkeypatch, tmp_path, "share=1&sender=Field+lab")
    manifest = json.loads(zipfile.ZipFile(io.BytesIO(data)).read("manifest.json"))
    assert manifest["sender"]["algorithm"] == "Ed25519" and manifest["sender"]["name"] == "Field lab"
    assert len(code) == 24 and code.count("-") == 4

    sender = _post(client, "/inspect-bundle", data).get_json()["summary"]["sender"]
    assert sender == {"state": "unknown", "code": code, "name": "Field lab"}
    opened = _post(client, "/import-bundle", data, accept_other="1")
    assert opened.status_code == 200 and opened.get_json()["summary"]["sender"]["state"] == "unknown"


def test_a_trusted_sender_is_named_from_the_list_and_can_be_removed(client, monkeypatch, tmp_path):
    data, code = _signed_file(client, monkeypatch, tmp_path, "share=1&sender=Field+lab")
    assert client.get("/trusted-senders").get_json() == {"senders": []}

    trusted = _post(client, "/trust-sender", data, name="Rowan at the field lab")
    assert trusted.status_code == 200, trusted.get_json()
    assert trusted.get_json()["summary"]["sender"] == {
        "state": "trusted",
        "code": code,
        "name": "Rowan at the field lab",
    }
    listed = client.get("/trusted-senders").get_json()["senders"]
    assert [(s["code"], s["name"]) for s in listed] == [(code, "Rowan at the field lab")]
    # A later file of the same sender is trusted with no further step.
    assert _post(client, "/inspect-bundle", data).get_json()["summary"]["sender"]["state"] == "trusted"

    assert client.post("/forget-sender", json={"code": "0000-0000-0000-0000-0000"}).status_code == 404
    assert client.post("/forget-sender", json={"code": code}).get_json() == {"removed": True}
    assert _post(client, "/inspect-bundle", data).get_json()["summary"]["sender"]["state"] == "unknown"


def test_a_record_changed_after_the_sender_signed_is_reported_and_not_opened(client, monkeypatch, tmp_path):
    data, _code = _signed_file(client, monkeypatch, tmp_path)
    changed = _edit_manifest(data, lambda m: m["metrics"].update(valscore=0.99))

    summary = _post(client, "/inspect-bundle", changed).get_json()["summary"]
    assert summary["sender"]["state"] == "invalid"
    refused = _post(client, "/import-bundle", changed, accept_other="1")
    assert refused.status_code == 400 and "sender signature" in refused.get_json()["error"]
    assert _post(client, "/trust-sender", changed).status_code == 400
    assert client.get("/trusted-senders").get_json() == {"senders": []}


def test_a_model_changed_after_the_sender_signed_is_not_opened(client, monkeypatch, tmp_path):
    data, _code = _signed_file(client, monkeypatch, tmp_path)
    changed = _rezip(data, lambda name, payload: payload + b"\x00" if name == "model.skops" else payload)
    refused = _post(client, "/import-bundle", changed, accept_other="1")
    assert refused.status_code == 400 and "does not match the hash" in refused.get_json()["error"]


def test_a_file_signed_again_by_another_key_does_not_pass_as_the_trusted_sender(client, monkeypatch, tmp_path):
    from python_scripts.reporting import sender_identity
    from python_scripts.reporting.bundle import record_bytes

    data, code = _signed_file(client, monkeypatch, tmp_path)
    assert _post(client, "/trust-sender", data, name="Rowan").status_code == 200

    def sign_again(manifest):
        manifest["metrics"]["valscore"] = 0.99
        _identity(monkeypatch, tmp_path / "third")
        key = sender_identity.own_identity()["public_key"]
        manifest["sender"] = {"algorithm": "Ed25519", "name": "Rowan", "public_key": key}
        manifest["sender"] = sender_identity.sender_block(record_bytes(manifest), "Rowan")
        _identity(monkeypatch, tmp_path / "recipient")

    forged = _edit_manifest(data, sign_again)
    sender = _post(client, "/inspect-bundle", forged).get_json()["summary"]["sender"]
    assert sender["state"] == "unknown" and sender["code"] != code and sender["name"] == "Rowan"


def test_a_file_with_no_sender_block_opens_and_is_reported_as_unsigned(client, monkeypatch, tmp_path):
    data, _code = _signed_file(client, monkeypatch, tmp_path)
    stripped = _edit_manifest(data, lambda m: m.pop("sender"))
    summary = _post(client, "/inspect-bundle", stripped).get_json()["summary"]
    assert summary["sender"] == {"state": "none", "code": None, "name": ""}
    assert _post(client, "/import-bundle", stripped, accept_other="1").status_code == 200
    assert _post(client, "/trust-sender", stripped).status_code == 400


def test_a_model_zip_has_no_sender_block_and_the_writer_reads_its_own_shared_file(client, monkeypatch, tmp_path):
    _identity(monkeypatch, tmp_path / "sender")
    plain, _ = _shared_file(client, monkeypatch, "")
    assert "sender" not in json.loads(zipfile.ZipFile(io.BytesIO(plain)).read("manifest.json"))
    shared, _ = _shared_file(client, monkeypatch)
    assert _post(client, "/inspect-bundle", shared).get_json()["summary"]["sender"]["state"] == "own"
    assert _post(client, "/import-bundle", shared).status_code == 200


def test_without_the_cryptography_package_files_are_written_and_opened_with_no_sender_check(
    client, monkeypatch, tmp_path
):
    from python_scripts.reporting import sender_identity

    signed, _code = _signed_file(client, monkeypatch, tmp_path)
    monkeypatch.setattr(sender_identity, "_ed25519", lambda: None)
    assert _post(client, "/inspect-bundle", signed).get_json()["summary"]["sender"]["state"] == "unavailable"
    assert _post(client, "/import-bundle", signed, accept_other="1").status_code == 200

    unsigned, _ = _shared_file(client, monkeypatch)
    assert "sender" not in json.loads(zipfile.ZipFile(io.BytesIO(unsigned)).read("manifest.json"))
    assert client.get("/share-info").get_json()["sender_code"] is None


def test_the_trusted_list_is_closed_where_files_of_another_installation_are_closed(client, monkeypatch, tmp_path):
    data, _code = _signed_file(client, monkeypatch, tmp_path)
    monkeypatch.delenv("DIGITERRA_ALLOW_OTHER_BUNDLES")
    assert _post(client, "/trust-sender", data).status_code == 403
    assert client.post("/forget-sender", json={"code": "x"}).status_code == 403
    assert client.get("/trusted-senders").get_json() == {"senders": []}


def test_a_sender_name_is_one_line_of_at_most_eighty_characters():
    from python_scripts.reporting import sender_identity

    assert sender_identity.clean_name("  Rowan\n<b>\x00lab  ") == "Rowan <b> lab"
    assert len(sender_identity.clean_name("x" * 500)) == 80


def test_the_model_zip_has_the_results_workbook_and_a_shared_file_does_not(client, monkeypatch):
    from python_scripts.reporting.bundle import ALLOWED_BUNDLE_NAMES, RESULTS_WORKBOOK_NAME

    # A session of its own: an import into the shared sender session removes the workbook.
    monkeypatch.setenv("DIGITERRA_BUNDLE_KEY", SENDER_KEY)
    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    sender = _predict(client)
    plain = client.get("/export-bundle").data
    names = set(zipfile.ZipFile(io.BytesIO(plain)).namelist())
    assert RESULTS_WORKBOOK_NAME == "model_performance.xlsx" and RESULTS_WORKBOOK_NAME in names
    assert names <= ALLOWED_BUNDLE_NAMES
    # The workbook in the zip is the workbook that the results page offers.
    assert (
        zipfile.ZipFile(io.BytesIO(plain)).read(RESULTS_WORKBOOK_NAME)
        == client.get(f"/download/{RESULTS_WORKBOOK_NAME}").data
    )

    for query in ("share=1", "share=1&plots=1"):
        shared = client.get(f"/export-bundle?{query}").data
        assert RESULTS_WORKBOOK_NAME not in zipfile.ZipFile(io.BytesIO(shared)).namelist()

    # A zip with the workbook opens on the same installation and on another one.
    assert _post(client, "/import-bundle", plain).status_code == 200
    assert _predict(client) == sender
    _as_recipient(client, monkeypatch)
    assert _post(client, "/import-bundle", plain, accept_other="1").status_code == 200
    assert _predict(client) == sender

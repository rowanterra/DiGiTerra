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


def test_the_model_card_of_a_shared_file_says_how_to_open_it(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)
    code = client.get("/share-info").get_json()["sender_code"]
    card = zipfile.ZipFile(io.BytesIO(data)).read("model_card.html").decode("utf-8")
    first = card.split("<h2>Data</h2>")[0]
    version = client.get("/share-info").get_json()["needs"]["version"]
    assert "How to open this model" in first and f"DiGiTerra {version} or later" in first
    assert ", ".join(pd.read_csv(DIABETES).columns[:-1]) in first
    assert code and code in first and "by phone or in person" in first
    # The Model ZIP and the card on the results page are for the person who trained the model.
    plain = zipfile.ZipFile(io.BytesIO(client.get("/export-bundle").data)).read("model_card.html").decode("utf-8")
    assert "How to open this model" not in plain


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
    run = read_manifest(io.BytesIO(client.get("/export-bundle").data))["run_id"]
    assert client.get("/loaded-model").get_json() == {"has_model": True, "loaded": False, "run": run}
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
    # model_card.json is a copy of the record, so a person who edits one edits both.
    def change(name, payload):
        if name not in ("manifest.json", "model_card.json"):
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


# --- audit of 2026-12-24 -----------------------------------------------------------------


def _tree_with(tree, n_features=None, feature=None):
    from sklearn.tree._tree import Tree

    state = dict(tree.__getstate__())
    new = Tree(n_features or tree.n_features, np.asarray(tree.n_classes, dtype=np.intp), tree.n_outputs)
    nodes = state["nodes"].copy()
    if feature is not None:
        nodes["feature"][nodes["left_child"] != -1] = feature
    state["nodes"] = nodes
    new.__setstate__(state)
    return new


def _wider_tree():
    from sklearn.tree import DecisionTreeRegressor

    X, y = _small_data()
    model = DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, y)
    model.tree_ = _tree_with(model.tree_, 2**40, 2**39)
    return model


def _wider_boosting():
    from sklearn.ensemble import GradientBoostingRegressor

    X, y = _small_data()
    model = GradientBoostingRegressor(n_estimators=3, random_state=0).fit(X, y)
    for member in model.estimators_.ravel():
        member.tree_ = _tree_with(member.tree_, 2**40, 2**39)
    return model


def _wider_isolation_forest():
    from sklearn.ensemble import IsolationForest

    X, _ = _small_data()
    model = IsolationForest(n_estimators=3, random_state=0).fit(X)
    for member in model.estimators_:
        member.tree_ = _tree_with(member.tree_, 2**40, 2**39)
    return model


def _forest_member_wider_than_the_forest():
    """Each tree agrees with its own estimator, and the estimator has more features than the forest."""
    from sklearn.ensemble import RandomForestRegressor

    X, y = _small_data()
    model = RandomForestRegressor(n_estimators=3, max_depth=3, random_state=0).fit(X, y)
    member = model.estimators_[1]
    member.tree_ = _tree_with(member.tree_, 2**40, 2**39)
    member.n_features_in_ = 2**40
    return model


def _hist_category_split():
    from sklearn.ensemble import HistGradientBoostingRegressor

    X, y = _small_data()
    model = HistGradientBoostingRegressor(max_iter=3, random_state=0).fit(X, y)
    for stage in model._predictors:
        for predictor in stage:
            nodes = predictor.nodes.copy()
            inner = nodes["is_leaf"] == 0
            nodes["is_categorical"][inner] = 1
            nodes["bitset_idx"][inner] = 2**31
            predictor.nodes = nodes
    return model


def _hist_feature_beyond_the_model():
    from sklearn.ensemble import HistGradientBoostingRegressor

    X, y = _small_data()
    model = HistGradientBoostingRegressor(max_iter=3, random_state=0).fit(X, y)
    nodes = model._predictors[0][0].nodes.copy()
    nodes["feature_idx"][nodes["is_leaf"] == 0] = 4
    model._predictors[0][0].nodes = nodes
    return model


def _neighbor_tree_without_leaves():
    from sklearn.neighbors import KDTree, KNeighborsRegressor

    X, y = _small_data()
    model = KNeighborsRegressor(algorithm="kd_tree", leaf_size=10).fit(X, y)
    state = list(model._tree.__getstate__())
    for i, value in enumerate(state):
        value = np.asarray(value)
        if value.dtype.names and "is_leaf" in value.dtype.names:
            value = value.copy()
            value["is_leaf"] = 0
            state[i] = value
    tree = KDTree.__new__(KDTree)
    tree.__setstate__(tuple(state))
    model._tree = tree
    return model


def _neighbor_rows_of_another_width():
    from sklearn.neighbors import KNeighborsRegressor

    X, y = _small_data()
    model = KNeighborsRegressor(algorithm="brute").fit(X, y)
    model._fit_X = model._fit_X[:, :2].copy()
    return model


def _svc(change):
    from sklearn.svm import SVC

    X, y = _small_data()
    model = SVC().fit(X, np.digitize(y, [0.33, 0.66]))
    change(model)
    return model


def _svc_short_coefficients():
    def change(model):
        model._dual_coef_ = model._dual_coef_[:1].copy()
        model.dual_coef_ = model._dual_coef_

    return _svc(change)


def _svc_short_intercepts():
    def change(model):
        model._intercept_ = model._intercept_[:1].copy()
        model.intercept_ = model._intercept_

    return _svc(change)


def _svc_negative_count():
    def change(model):
        model._n_support = np.array([-(10**6), 10**6, len(model.support_vectors_)], dtype=np.int32)

    return _svc(change)


@pytest.mark.parametrize(
    "build, words",
    [
        (_wider_tree, "feature count differs"),
        (_wider_boosting, "feature count differs"),
        (_wider_isolation_forest, "feature count differs"),
        (_forest_member_wider_than_the_forest, "more features than its ensemble"),
        (_hist_category_split, "category split"),
        (_hist_feature_beyond_the_model, "feature the model does not have"),
        (_neighbor_tree_without_leaves, "children are outside the node array"),
        (_neighbor_rows_of_another_width, "stored rows"),
        (_svc_short_coefficients, "vector counts"),
        (_svc_short_intercepts, "intercepts"),
        (_svc_negative_count, "vector counts"),
    ],
)
def test_a_file_set_feature_count_or_table_does_not_pass_the_structure_check(build, words):
    """Each object here passed the check of 2026-12-23. Five of them ended the process at predict."""
    back = artifact.loads(artifact.dumps({"model": build()}))
    problem = artifact.structure_problem(back)
    assert problem and words in problem, problem
    with pytest.raises(artifact.ArtifactError, match="did not load"):
        artifact.check_structure(back)


def test_fitted_models_with_category_splits_feature_subsets_and_sparse_arrays_pass():
    from scipy import sparse
    from sklearn.ensemble import (
        AdaBoostRegressor,
        BaggingRegressor,
        ExtraTreesRegressor,
        GradientBoostingClassifier,
        HistGradientBoostingRegressor,
        IsolationForest,
    )
    from sklearn.neighbors import KNeighborsClassifier, RadiusNeighborsRegressor
    from sklearn.svm import SVC, OneClassSVM

    X, y = _small_data()
    codes = np.column_stack([X, np.arange(len(X)) % 5])
    three = np.digitize(y, [0.33, 0.66])
    models = [
        HistGradientBoostingRegressor(max_iter=5, categorical_features=[4]).fit(codes, y + codes[:, 4]),
        IsolationForest(n_estimators=5, max_features=0.5, random_state=0).fit(X),
        BaggingRegressor(n_estimators=4, max_features=0.5, random_state=0).fit(X, y),
        ExtraTreesRegressor(n_estimators=3, random_state=0).fit(X, y),
        AdaBoostRegressor(n_estimators=3, random_state=0).fit(X, y),
        GradientBoostingClassifier(n_estimators=3, random_state=0).fit(X, three),
        KNeighborsClassifier(algorithm="ball_tree").fit(X, three),
        RadiusNeighborsRegressor(radius=2.0).fit(X, y),
        SVC(decision_function_shape="ovo").fit(X, three),
        OneClassSVM().fit(X),
    ]
    # Not each of these types is on the list of types that a file may name, so the
    # fitted objects are checked as they are.
    for model in models:
        assert artifact.structure_problem({"model": model}) is None, type(model).__name__
    assert artifact.structure_problem({"m": sparse.random(6, 5, density=0.4, format="csr", random_state=0)}) is None
    bad = sparse.random(6, 5, density=0.4, format="csr", random_state=0)
    bad.indices[0] = 5_000
    assert "sparse matrix" in artifact.structure_problem({"m": bad})


def test_a_file_of_this_copy_with_a_changed_record_is_not_called_unchanged(client, monkeypatch):
    """The audit changed a score and removed the sender block. The summary said the file was unchanged."""
    data, _ = _shared_file(client, monkeypatch)

    def edit(manifest):
        manifest.pop("sender", None)
        manifest["metrics"]["valscore"] = "0.999"

    changed = _edit_manifest(data, edit)
    summary = _post(client, "/inspect-bundle", changed).get_json()["summary"]
    assert summary["origin"] == "this_altered"
    assert _post(client, "/import-bundle", changed, accept_other="1").status_code == 400
    assert _post(client, "/inspect-bundle", data).get_json()["summary"]["origin"] == "this"

    text = Path("static/js/inference.js").read_text(encoding="utf-8")
    assert "and the file is unchanged" not in text and "this_altered" in text


def test_each_file_of_the_zip_is_in_the_signed_record(client, monkeypatch, tmp_path):
    from python_scripts.reporting.bundle import sha256_bytes

    data, _ = _signed_file(client, monkeypatch, tmp_path, "share=1&plots=1")
    z = zipfile.ZipFile(io.BytesIO(data))
    manifest = json.loads(z.read("manifest.json"))
    listed = manifest["members"]
    assert set(listed) == set(z.namelist()) - {"manifest.json", "model_card.json"}
    assert all(sha256_bytes(z.read(name)) == value for name, value in listed.items())
    assert json.loads(z.read("model_card.json")) == manifest
    summary = _post(client, "/inspect-bundle", data).get_json()["summary"]
    assert summary["members"] == {"listed": True, "problem": None} and summary["sender"]["state"] == "unknown"
    assert _post(client, "/import-bundle", data, accept_other="1").status_code == 200


@pytest.mark.parametrize(
    "change, words",
    [
        (lambda n, p: b"<h1>R2 = 1.0</h1>" if n == "model_card.html" else p, "model_card.html does not match"),
        (lambda n, p: None if n == "model_card.html" else p, "not in the zip"),
        (lambda n, p: b"{}" if n == "model_card.json" else p, "model_card.json differs"),
    ],
)
def test_a_replaced_or_removed_file_of_a_signed_zip_is_reported_and_not_opened(
    client, monkeypatch, tmp_path, change, words
):
    data, _ = _signed_file(client, monkeypatch, tmp_path)
    changed = _rezip(data, change)
    summary = _post(client, "/inspect-bundle", changed).get_json()["summary"]
    assert words in summary["members"]["problem"]
    r = _post(client, "/import-bundle", changed, accept_other="1")
    assert r.status_code == 400 and "changed after the file was written" in r.get_json()["error"]
    r = _post(client, "/trust-sender", changed)
    assert r.status_code == 400 and "No sender was added" in r.get_json()["error"]


def test_an_added_file_of_a_signed_zip_is_reported_and_not_opened(client, monkeypatch, tmp_path):
    """The audit added visualizations.pdf to a signed file, and the sender signature stayed valid."""
    data, _ = _signed_file(client, monkeypatch, tmp_path)
    out = io.BytesIO(data)
    with zipfile.ZipFile(out, "a") as z:
        z.writestr("visualizations.pdf", b"%PDF forged")
    summary = _post(client, "/inspect-bundle", out.getvalue()).get_json()["summary"]
    assert "visualizations.pdf is not in the list" in summary["members"]["problem"]
    assert _post(client, "/import-bundle", out.getvalue(), accept_other="1").status_code == 400


def test_a_file_without_the_list_of_hashes_opens_and_the_summary_states_the_limit(client, monkeypatch, tmp_path):
    """A file of the version before the list. Its record has the hash of the model alone."""
    data, _ = _shared_file(client, monkeypatch)
    _as_recipient(client, monkeypatch)

    def edit(manifest):
        manifest.pop("members")
        manifest.pop("sender", None)

    older = _edit_manifest(data, edit)
    summary = _post(client, "/inspect-bundle", older).get_json()["summary"]
    assert summary["members"] == {"listed": False, "problem": None}
    assert _post(client, "/import-bundle", older, accept_other="1").status_code == 200
    text = Path("static/js/inference.js").read_text(encoding="utf-8")
    assert "does not cover the model card page or an added file" in text


def test_the_share_list_names_the_second_file_and_the_columns_of_the_settings():
    from python_scripts.reporting.bundle import SHARE_REVEALS, share_reveals

    plain = share_reveals({"data": {"filename": "a.csv"}, "request": {"scoreByColumn": ""}})
    assert plain == SHARE_REVEALS
    record = {
        "data": {
            "joins": [
                {
                    "first_columns": ["id"],
                    "second_columns": ["site_id"],
                    "added_columns": ["w"],
                    "second_file": {"filename": "sites_of_the_owner.csv", "sha256": "ab", "bytes": 10},
                }
            ]
        },
        "request": {"splitColumn": "date", "scoreByColumn": "site", "splitMethod": "time"},
        "preprocessing": {
            "inference_config": {
                "past_values": {"spec": {"time_column": "date", "site_column": "site", "columns": ["x"]}}
            },
            "detection_limits": {"columns": {"x": 0.1}},
            "impute_fill_values": {"x": 1.0},
        },
    }
    text = " ".join(share_reveals(record)[len(SHARE_REVEALS) :])
    for words in (
        "sites_of_the_owner.csv",
        "SHA-256",
        "'id', 'site_id'",
        "'w'",
        "time column ('date')",
        "site column ('site')",
        "'date', 'site'",
        "detection limit",
        "fill value",
    ):
        assert words in text, words


def test_the_share_dialog_of_a_joined_run_names_the_second_file(client):
    rng = np.random.default_rng(2)
    first = pd.DataFrame({"id": np.arange(100), "x": rng.normal(size=100)})
    first["y"] = first.x * 2 + rng.normal(size=100) * 0.3
    second = pd.DataFrame({"id": rng.permutation(100)[:80], "w": rng.normal(size=80)})
    from tests.unit.test_past_values import _train, _upload

    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    _upload(client, first, "first.csv")
    r = client.post(
        "/join/apply",
        data={
            "file": (io.BytesIO(second.to_csv(index=False).encode()), "sites_of_the_owner.csv"),
            "firstColumns": '["id"]',
            "secondColumns": '["id"]',
            "keep": "matching",
        },
    )
    assert r.status_code == 200, r.get_json()
    _train(client, r.get_json()["columns"], ["x", "w"], "y")
    info = client.get("/share-info").get_json()
    text = " ".join(info["reveals"])
    assert "sites_of_the_owner.csv" in text and "Matching columns of the join ('id')" in text


def test_the_documentation_does_not_state_that_no_training_data_is_in_the_file():
    page = Path("templates/index.html").read_text(encoding="utf-8")
    assert "is not in the file" not in page
    assert "does not contain those rows" not in page
    assert "Affinity Propagation do keep some inside the model" in page


# --- second audit of 2026-12-24 -----------------------------------------------------------


def _boosting_with_more_columns():
    from sklearn.ensemble import GradientBoostingRegressor

    X, y = _small_data()
    model = GradientBoostingRegressor(n_estimators=1, max_depth=1).fit(X, y)
    model.estimators_ = np.repeat(model.estimators_, 3000, axis=1)
    return model


def _boosting_classifier_with_more_columns():
    from sklearn.ensemble import GradientBoostingClassifier

    X, y = _small_data()
    model = GradientBoostingClassifier(n_estimators=1, max_depth=1).fit(X, np.digitize(y, [0.33, 0.66]))
    model.estimators_ = np.repeat(model.estimators_, 1000, axis=1)
    return model


def _boosting_with_more_classes_than_its_first_estimate():
    from sklearn.ensemble import GradientBoostingClassifier

    X, y = _small_data()
    model = GradientBoostingClassifier(n_estimators=1, max_depth=1).fit(X, np.digitize(y, [0.33, 0.66]))
    model.classes_ = np.arange(9)
    model.n_classes_ = 9
    model.n_trees_per_iteration_ = 9
    model.estimators_ = np.repeat(model.estimators_, 3, axis=1)
    return model


def _many_counts(model):
    counts = np.zeros(20000, dtype=np.int32)
    counts[0] = len(model.support_vectors_)
    model._n_support = counts
    return model


def _regressor_with_many_vector_counts():
    from sklearn.svm import SVR

    X, y = _small_data()
    return _many_counts(SVR().fit(X, y))


def _one_class_with_many_vector_counts():
    from sklearn.svm import OneClassSVM

    X, _ = _small_data()
    return _many_counts(OneClassSVM().fit(X))


def _classifier_that_states_the_kind_of_a_regressor():
    from sklearn.svm import SVC

    X, y = _small_data()
    model = SVC().fit(X, (y > 0.5).astype(int))
    model._impl = "epsilon_svr"
    return _many_counts(model)


def _hist_with_no_node():
    from sklearn.ensemble import HistGradientBoostingRegressor

    X, y = _small_data()
    model = HistGradientBoostingRegressor(max_iter=3, random_state=0).fit(X, y)
    model._predictors[0][0].nodes = model._predictors[0][0].nodes[:0].copy()
    return model


@pytest.mark.parametrize(
    "build, words",
    [
        (_boosting_with_more_columns, "trees per round"),
        (_boosting_classifier_with_more_columns, "trees per round"),
        (_boosting_with_more_classes_than_its_first_estimate, "first estimate"),
        (_regressor_with_many_vector_counts, "vector counts"),
        (_one_class_with_many_vector_counts, "vector counts"),
        (_classifier_that_states_the_kind_of_a_regressor, "kind of its class"),
        (_hist_with_no_node, "no node"),
    ],
)
def test_the_files_of_the_second_audit_do_not_pass_the_structure_check(build, words):
    """Each object passed the check of the first audit and ended the process at predict."""
    back = artifact.loads(artifact.dumps({"model": build()}))
    problem = artifact.structure_problem(back)
    assert problem and words in problem, problem


def test_a_tree_estimator_with_a_false_output_count_is_refused():
    """A count of 1,048,576 outputs kept a prediction busy for more than 40 seconds."""
    from sklearn.ensemble import GradientBoostingClassifier

    X, y = _small_data()
    model = GradientBoostingClassifier(n_estimators=2).fit(X, np.digitize(y, [0.33, 0.66]))
    model.estimators_[0, 0].n_outputs_ = 2**20
    assert "output count" in artifact.structure_problem({"model": model})


@pytest.mark.parametrize("threads", [-5, 2**30])
def test_the_thread_count_of_a_k_means_file_is_replaced_by_the_count_of_this_computer(threads):
    from sklearn.cluster import KMeans, MiniBatchKMeans
    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    X, _ = _small_data()
    for kind in (KMeans(n_clusters=3, n_init=1, random_state=0), MiniBatchKMeans(n_clusters=3, n_init=1)):
        model = kind.fit(X)
        expected = model.predict(X)
        model._n_threads = threads
        back = artifact.loads(artifact.dumps({"model": model}))
        artifact.check_structure(back)
        assert back["model"]._n_threads == _openmp_effective_n_threads()
        assert np.array_equal(back["model"].predict(X), expected)


def test_fitted_boosting_and_support_vector_models_of_each_kind_pass():
    from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.svm import SVC, SVR, NuSVC, NuSVR, OneClassSVM

    X, y = _small_data()
    two, three = (y > 0.5).astype(int), np.digitize(y, [0.33, 0.66])
    models = [
        GradientBoostingRegressor(n_estimators=3).fit(X, y),
        GradientBoostingRegressor(n_estimators=3, init="zero").fit(X, y),
        GradientBoostingClassifier(n_estimators=3).fit(X, two),
        GradientBoostingClassifier(n_estimators=3).fit(X, three),
        GradientBoostingClassifier(n_estimators=3, init="zero").fit(X, three),
        SVR().fit(X, y),
        NuSVR().fit(X, y),
        OneClassSVM().fit(X),
        SVC().fit(X, three),
        NuSVC().fit(X, two),
    ]
    for model in models:
        assert artifact.structure_problem({"model": model}) is None, type(model).__name__


@pytest.mark.parametrize(
    "settings",
    [
        {"algorithm": "ball_tree"},
        {"metric": "manhattan"},
        {"p": 1},
        {"metric": "chebyshev"},
        {"p": 3},
    ],
)
def test_a_neighbor_model_with_a_ball_tree_or_another_distance_is_written_and_read(settings):
    """These models were written as files that each copy refused, the copy of the writer too."""
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, RadiusNeighborsRegressor

    X, y = _small_data()
    for model in (
        KNeighborsRegressor(**settings).fit(X, y),
        KNeighborsClassifier(**settings).fit(X, (y > 0.5).astype(int)),
        RadiusNeighborsRegressor(radius=2.0, **settings).fit(X, y),
    ):
        data = artifact.dumps({"model": model})
        assert artifact.untrusted_types(data) == []
        back = artifact.loads(data)
        artifact.check_structure(back)
        assert np.array_equal(back["model"].predict(X), model.predict(X))


def test_a_model_with_a_type_outside_the_list_is_not_written_as_a_file(client, monkeypatch):
    _shared_file(client, monkeypatch)
    monkeypatch.setattr(artifact, "untrusted_types", lambda data: ["some.module.Type"])
    r = client.get("/export-bundle?share=1")
    assert r.status_code == 404, r.status_code
    assert "no copy of DiGiTerra opens such a file" in r.get_json()["error"]


def _fault(_model_bytes):
    """Stands for compiled code that ends its process."""
    import os

    os.abort()


def test_a_fault_at_the_trial_prediction_ends_the_child_and_the_file_is_refused(monkeypatch):
    from python_scripts.reporting import trial

    X, y = _small_data()
    from sklearn.ensemble import RandomForestRegressor

    data = artifact.dumps({"model": RandomForestRegressor(n_estimators=3).fit(X, y)})
    assert trial.trial_problem(data) is None
    result = trial.trial_prediction(data)
    assert result["problem"] is None and result["calls"] >= 1
    refused = trial.trial_prediction(artifact.dumps({"model": _boosting_with_more_columns()}))
    assert "trees per round" in refused["problem"]
    monkeypatch.setattr(trial, "trial_prediction", _fault)
    assert trial.trial_problem(data) == "A trial prediction with the model ended the test process."
    monkeypatch.setenv("DIGITERRA_TRIAL_PREDICTION", "0")
    assert trial.trial_problem(data) is None


def test_the_trial_runs_for_a_file_of_another_installation_and_not_for_a_file_of_this_one(client, monkeypatch):
    from python_scripts.reporting import trial

    data, _ = _shared_file(client, monkeypatch)
    calls = []

    def problem(model_bytes):
        calls.append(len(model_bytes))
        return "A trial prediction with the model ended the test process."

    monkeypatch.setattr(trial, "trial_problem", problem)
    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    assert _post(client, "/import-bundle", data).status_code == 200
    assert calls == []
    _as_recipient(client, monkeypatch)
    r = _post(client, "/import-bundle", data, accept_other="1")
    assert r.status_code == 400 and len(calls) == 1
    assert "trial prediction" in r.get_json()["error"] and "did not load" in r.get_json()["error"]
    assert client.get("/share-info").status_code == 404


# --- tests on the three computers, 2026-12-24 -------------------------------------------


def _with_another_model(data: bytes, model) -> bytes:
    """The zip with another model in model.skops, and each hash of the record made to agree."""
    from python_scripts.reporting.bundle import sha256_bytes

    src = zipfile.ZipFile(io.BytesIO(data))
    objects = artifact.loads(src.read("model.skops"))
    objects["model"] = model
    model_bytes = artifact.dumps(objects)
    digest = sha256_bytes(model_bytes)

    def change(name, payload):
        if name == "model.skops":
            return model_bytes
        if name in ("manifest.json", "model_card.json"):
            record = json.loads(payload)
            record.pop("sender", None)
            record["artifact"].update(sha256=digest, bytes=len(model_bytes), signature=None, record_signature=None)
            record["artifact"]["key_id"] = None
            record["members"]["model.skops"] = digest
            return json.dumps(record).encode()
        return payload

    return _rezip(data, change)


def test_a_file_whose_model_is_of_another_kind_than_its_record_states_is_refused(client, monkeypatch):
    """A file of a Linear run with a random forest inside opened, and the summary named the Linear model."""
    from sklearn.ensemble import RandomForestRegressor

    data, _ = _shared_file(client, monkeypatch)
    manifest = json.loads(zipfile.ZipFile(io.BytesIO(data)).read("manifest.json"))
    assert manifest["artifact"]["estimator"] == manifest["model"]["estimator"] == "LinearRegression"
    width = len(manifest["model"]["features"])
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, width))
    changed = _with_another_model(data, RandomForestRegressor(n_estimators=3, random_state=0).fit(X, X[:, 0]))
    _as_recipient(client, monkeypatch)
    r = _post(client, "/import-bundle", changed, accept_other="1")
    assert r.status_code == 400, r.get_json()
    assert "states a LinearRegression model" in r.get_json()["error"]
    assert "is a RandomForestRegressor" in r.get_json()["error"]

    def older(name, payload):
        if name in ("manifest.json", "model_card.json"):
            record = json.loads(payload)
            record["artifact"].pop("estimator")
            return json.dumps(record).encode()
        return payload

    r = _post(client, "/import-bundle", _rezip(changed, older), accept_other="1")
    assert r.status_code == 400 and "does not state the class of the model" in r.get_json()["error"]

    # The recheck on Windows: with model.estimator removed, null or a list, no comparison ran.
    for value in ("absent", None, ["RandomForestRegressor"], ""):

        def unnamed(name, payload, value=value):
            if name in ("manifest.json", "model_card.json"):
                record = json.loads(payload)
                record["artifact"].pop("estimator")
                record["model"].pop("estimator") if value == "absent" else record["model"].update(estimator=value)
                return json.dumps(record).encode()
            return payload

        r = _post(client, "/import-bundle", _rezip(changed, unnamed), accept_other="1")
        assert r.status_code == 400, (value, r.get_json())
        assert "does not state the class of the model" in r.get_json()["error"]

    def two_names(name, payload):
        if name in ("manifest.json", "model_card.json"):
            record = json.loads(payload)
            record["artifact"]["estimator"] = "RandomForestRegressor"
            return json.dumps(record).encode()
        return payload

    r = _post(client, "/import-bundle", _rezip(changed, two_names), accept_other="1")
    assert r.status_code == 400 and "LinearRegression and a RandomForestRegressor" in r.get_json()["error"]


def test_the_record_names_the_class_in_the_file_for_a_search_and_for_an_earlier_record():
    from python_scripts.reporting.bundle import recorded_estimator

    assert recorded_estimator({"artifact": {"estimator": "Ridge"}, "model": {"estimator": "GridSearchCV"}}) == "Ridge"
    assert recorded_estimator({"artifact": {}, "model": {"estimator": "GridSearchCV"}}) is None
    assert recorded_estimator({"artifact": {}, "model": {"estimator": "Birch"}}) is None
    assert recorded_estimator({"model": {"estimator": "SVR"}}) == "SVR"


def test_the_page_states_that_scores_of_an_unverified_sender_are_a_claim():
    text = Path("static/js/inference.js").read_text(encoding="utf-8")
    assert "These scores are only what the file claims, because the sender is not verified." in text


def test_reading_a_model_file_does_not_import_the_plotting_library(client, monkeypatch):
    """The trial process of the Mac app spent seconds on the font list of matplotlib."""
    import subprocess
    import sys

    data, _ = _shared_file(client, monkeypatch)
    model_bytes = zipfile.ZipFile(io.BytesIO(data)).read("model.skops")
    code = (
        "import sys; from python_scripts.reporting import trial; "
        "r = trial.trial_prediction(sys.stdin.buffer.read()); "
        "assert r['problem'] is None and r['calls'] >= 1, r; "
        "print([m for m in ('matplotlib', 'shap', 'flask') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], input=model_bytes, capture_output=True, timeout=120, check=False)
    assert out.stdout.decode().strip() == "[]", out.stdout.decode() + out.stderr.decode()[-500:]


# --- tests on the Ubuntu computer, 2026-12-24 -------------------------------------------


def _forest_with_many_outputs():
    from sklearn.ensemble import RandomForestRegressor

    X, y = _small_data()
    model = RandomForestRegressor(n_estimators=3, random_state=0).fit(X, y)
    model.n_outputs_ = 2**27
    return model


def test_a_forest_that_states_more_outputs_than_its_trees_is_refused():
    """One prediction row of such a forest took more than 6 GB in the app."""
    problem = artifact.structure_problem({"model": _forest_with_many_outputs()})
    assert problem and "output count differs from the count of its ensemble" in problem


def test_a_memory_error_in_the_trial_is_a_refusal(monkeypatch):
    from sklearn.linear_model import LinearRegression

    from python_scripts.reporting import trial

    X, y = _small_data()
    model_bytes = artifact.dumps({"model": LinearRegression().fit(X, y)})

    def no_memory(self, rows):
        raise MemoryError

    monkeypatch.setattr(LinearRegression, "predict", no_memory)
    result = trial.trial_prediction(model_bytes)
    assert result["problem"] and "more memory than the computer has" in result["problem"]


def test_a_model_file_whose_arrays_state_more_than_the_limit_is_not_read(monkeypatch):
    """A file of 2.7 MB with one compressed array of 2.4 GB of zeros took the server to 5.1 GB."""
    from sklearn.linear_model import LinearRegression

    X, y = _small_data()
    model_bytes = artifact.dumps({"model": LinearRegression().fit(X, y)})
    assert artifact.unpacked_problem(model_bytes) is None
    src = zipfile.ZipFile(io.BytesIO(model_bytes))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in src.namelist():
            z.writestr(name, src.read(name))
        z.writestr("padding.npy", bytes(3 * 1024 * 1024))
    monkeypatch.setattr(artifact, "MAX_UNPACKED_MB", 2)
    assert len(out.getvalue()) < 100_000
    with pytest.raises(artifact.ArtifactError, match="state more than 2 MB"):
        artifact.loads(out.getvalue())


def _schema_edit(model_bytes: bytes, edit, member=None) -> bytes:
    src = zipfile.ZipFile(io.BytesIO(model_bytes))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in src.namelist():
            payload = src.read(name)
            if name == "schema.json":
                payload = json.dumps(edit(json.loads(payload))).encode()
            elif member:
                payload = member(name, payload)
            z.writestr(name, payload)
    return out.getvalue()


def test_an_array_that_the_description_names_in_many_places_counts_once_for_each_place(monkeypatch):
    """One array of 400 MB named in 8 places opened from a file of 0.76 MB, and the app took 6.6 GB."""
    from sklearn.linear_model import LinearRegression

    X, y = _small_data()
    model = LinearRegression().fit(X, y)
    model.extra_ = np.zeros(200_000)  # 1.6 MB
    model_bytes = artifact.dumps({"model": model})
    monkeypatch.setattr(artifact, "MAX_UNPACKED_MB", 4)
    assert artifact.unpacked_problem(model_bytes) is None

    def many_places(schema):
        found = []
        stack = [schema]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                if str(node.get("file", "")).endswith(".npy"):
                    found.append(node)
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
        largest = max(found, key=lambda n: zipfile.ZipFile(io.BytesIO(model_bytes)).getinfo(n["file"]).file_size)
        for node in found:
            node["file"] = largest["file"]
        assert len(found) >= 3
        return schema

    changed = _schema_edit(model_bytes, many_places)
    assert len(changed) < 100_000
    with pytest.raises(artifact.ArtifactError, match="state more than 4 MB"):
        artifact.loads(changed)


def test_the_arrays_inside_a_sparse_matrix_are_in_the_size_sum(monkeypatch):
    """A sparse matrix is a zip in the zip. 2.4 GB of zeros in it came from a file of 0.38 MB."""
    import scipy.sparse as sp
    from sklearn.linear_model import LinearRegression

    X, y = _small_data()
    model = LinearRegression().fit(X, y)
    model.extra_ = sp.csr_matrix(np.eye(3))
    model_bytes = artifact.dumps({"model": model})
    monkeypatch.setattr(artifact, "MAX_UNPACKED_MB", 2)
    assert artifact.unpacked_problem(model_bytes) is None

    def padded(name, payload):
        if not name.endswith(".npz"):
            return payload
        out = io.BytesIO()
        src = zipfile.ZipFile(io.BytesIO(payload))
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for inner in src.namelist():
                z.writestr(inner, src.read(inner))
            z.writestr("more.npy", bytes(3 * 1024 * 1024))
        return out.getvalue()

    changed = _schema_edit(model_bytes, lambda schema: schema, padded)
    assert len(changed) < 100_000
    with pytest.raises(artifact.ArtifactError, match="state more than 2 MB"):
        artifact.loads(changed)


def test_the_refusal_of_a_file_of_an_earlier_build_says_to_share_the_file_again(client, monkeypatch):
    data, _ = _shared_file(client, monkeypatch)
    older = _edit_manifest(data, lambda m: m["artifact"].pop("estimator") and m.pop("sender", None))
    _as_recipient(client, monkeypatch)
    r = _post(client, "/import-bundle", older, accept_other="1")
    assert r.status_code == 400 and "share the file again" in r.get_json()["error"]


def test_cluster_centers_and_linear_coefficients_that_are_not_numbers_are_refused():
    from sklearn.cluster import KMeans
    from sklearn.linear_model import LinearRegression

    X, y = _small_data()
    nan_centers = KMeans(n_clusters=2, n_init=1, random_state=0).fit(X)
    nan_centers.cluster_centers_ = nan_centers.cluster_centers_ * np.nan
    no_centers = KMeans(n_clusters=2, n_init=1, random_state=0).fit(X)
    no_centers.cluster_centers_ = no_centers.cluster_centers_[:0]
    nan_line = LinearRegression().fit(X, y)
    nan_line.coef_ = nan_line.coef_ * np.nan
    assert "centers are not numbers" in artifact.structure_problem({"model": nan_centers})
    assert "no centers" in artifact.structure_problem({"model": no_centers})
    assert "coefficients are not numbers" in artifact.structure_problem({"model": nan_line})
    assert artifact.structure_problem({"model": LinearRegression().fit(X, y)}) is None


@pytest.mark.parametrize(
    ("part", "value"),
    [
        ("model", None),
        ("inputs", [{"name": "a", "kind": "number", "min": "x", "max": None}]),
        ("metrics", 5),
        ("request", "x"),
        ("score_ranges", [1]),
        ("data", 3),
        ("preprocessing", 3),
        ("interval", "x"),
        ("applicability", 5),
    ],
)
def test_a_file_with_a_wrong_kind_in_its_record_leaves_the_session_as_it_was(client, monkeypatch, part, value):
    """Such a file answered 500, and the session then had its model and no result files of the run before."""
    monkeypatch.setenv("DIGITERRA_TRIAL_PREDICTION", "0")
    data, _ = _shared_file(client, monkeypatch)
    changed = _edit_manifest(data, lambda m: m.__setitem__(part, value) or m.pop("sender", None))
    monkeypatch.setenv("DIGITERRA_BUNDLE_KEY", RECIPIENT_KEY)
    sid = uuid.uuid4().hex
    _train_in_session(sid, {"models": "Ridge"})
    client.set_cookie("digiterra_session", sid)
    store = get_session_storage(sid)
    model_before, name_before = store["model"], store.get("model_name")
    share_before = client.get("/share-info").get_json()
    r = _post(client, "/import-bundle", changed, accept_other="1")
    assert r.status_code == 400, (r.status_code, r.get_json())
    assert "did not load the model" in r.get_json()["error"]
    store = get_session_storage(sid)
    assert store["model"] is model_before and store.get("model_name") == name_before
    assert store.get("imported_manifest") is None
    assert client.get("/share-info").get_json() == share_before
    assert client.get("/export-bundle?share=1").status_code == 200


def test_not_a_number_in_a_record_reaches_no_answer(client, monkeypatch):
    """Python wrote NaN in the answers, and a browser does not read that as JSON."""
    data, _ = _shared_file(client, monkeypatch)

    def nan(name, payload):
        if name in ("manifest.json", "model_card.json"):
            text = json.dumps({**json.loads(payload), "sender": None})
            record = json.loads(text)
            record.pop("sender")
            record["metrics"]["valscore"] = float("nan")
            record["inputs"][0]["min"] = float("inf")
            return json.dumps(record).encode()
        return payload

    changed = _rezip(data, nan)
    _as_recipient(client, monkeypatch)
    for url in ("/inspect-bundle", "/import-bundle"):
        r = _post(client, url, changed, accept_other="1")
        assert r.status_code == 200, r.get_json()
        assert "NaN" not in r.get_data(as_text=True) and "Infinity" not in r.get_data(as_text=True)
    assert "NaN" not in client.get("/share-info").get_data(as_text=True)


def test_a_model_file_does_not_open_during_a_run(client, monkeypatch):
    """A file opened in a second tab during a run left the page with the run and What If with the file."""
    from core import jobs

    data, _ = _shared_file(client, monkeypatch)
    sid = _as_recipient(client, monkeypatch)
    jobs.acquire(sid, "run-in-flight")
    try:
        r = _post(client, "/import-bundle", data, accept_other="1")
        assert r.status_code == 409, r.get_json()
        assert r.get_json()["error"] == jobs.RUN_IN_PROGRESS_MESSAGE
        assert get_session_storage(sid).get("model") is None
    finally:
        jobs.release(sid, "run-in-flight")
    assert _post(client, "/import-bundle", data, accept_other="1").status_code == 200


# --- graphics of a prediction with a model from a file, 2026-12-30 ----------------------


def test_a_model_from_a_file_draws_graphics_without_training_rows(client, monkeypatch):
    """The page stated "No graphic", since each graphic of a run needs the training rows."""
    data, _ = _shared_file(client, monkeypatch)
    assert all(
        "rows" not in name and name.endswith((".json", ".html", ".skops"))
        for name in zipfile.ZipFile(io.BytesIO(data)).namelist()
    )
    _as_recipient(client, monkeypatch)
    assert _post(client, "/import-bundle", data, accept_other="1").status_code == 200
    table = pd.read_csv(DIABETES).iloc[:30].copy()
    target = table.columns[-1]
    table.iloc[0, 0] = table.iloc[:, 0].max() * 50
    plain = table.drop(columns=[target])
    r = client.post("/predict", data={"predictFile": (io.BytesIO(plain.to_csv(index=False).encode()), "new.csv")})
    assert r.status_code == 200, r.get_json()
    graphics = r.get_json()["file_model_graphics"]
    assert [g["key"] for g in graphics] == ["ranges", "predictions"]
    assert "1 new row has a value outside a training range" in graphics[0]["alt"]
    r = client.post("/predict", data={"predictFile": (io.BytesIO(table.to_csv(index=False).encode()), "new.csv")})
    graphics = r.get_json()["file_model_graphics"]
    assert [g["key"] for g in graphics] == ["ranges", "predictions", "measured"]
    for g in graphics:
        assert g["alt"] and g["note"] and g["version"]
        picture = client.get(f"/user-visualizations/{g['file']}")
        assert picture.status_code == 200 and picture.data[:4] == b"\x89PNG"
    assert "90% intervals" in graphics[2]["note"]


def test_a_run_of_this_session_has_no_graphics_of_a_model_file(client, monkeypatch):
    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    r = client.post("/predict", data={"predictFile": (io.BytesIO(_new_rows()), "new.csv")})
    assert r.status_code == 200 and r.get_json()["file_model_graphics"] == []


def test_the_graphics_of_a_model_file_for_classes_and_clusters(tmp_path):
    from python_scripts.plotting.plot_file_model import draw_file_model_graphics

    rng = np.random.default_rng(0)
    record = {
        "inputs": [
            {"name": "a", "kind": "number", "min": 0.0, "max": 1.0},
            {"name": "b", "kind": "number", "min": 5.0, "max": 5.0},
            {"name": "site", "kind": "category", "levels": ["x", "y"]},
            {"name": "c", "kind": "number", "min": "x", "max": None},
        ]
    }
    rows = pd.DataFrame({"a": rng.random(40), "b": 5.0, "site": "x", "c": 1.0})
    rows.loc[:2, "a"] = [4.0, -3.0, 1.2]
    classes = rows.assign(Predicted_rock=rng.choice(["basalt", "shale"], 40))
    check = {"found": True, "kind": "classification", "labels": ["basalt", "shale"], "confusion": [[12, 3], [5, 20]]}
    drawn = draw_file_model_graphics(tmp_path, record, classes, "classification", check)
    assert [g["key"] for g in drawn] == ["ranges", "predictions", "measured"]
    assert "2 features" in drawn[0]["alt"] and "3 new rows have a value outside" in drawn[0]["alt"]
    assert drawn[2]["label"] == "Predicted and measured classes" and "40 new rows" in drawn[2]["alt"]
    clusters = rows.assign(Predicted_Cluster=rng.integers(0, 3, 40))
    drawn = draw_file_model_graphics(tmp_path, record, clusters, "cluster", None)
    assert [g["key"] for g in drawn] == ["ranges", "predictions"]
    assert "Predicted cluster" in drawn[1]["alt"]
    assert not (tmp_path / "file_model_measured.png").exists()
    assert draw_file_model_graphics(tmp_path, {"inputs": 5}, pd.DataFrame({"z": [1]}), "regression", None) == []


def test_the_page_draws_the_graphics_of_a_model_file_and_states_what_is_missing():
    text = Path("static/js/inference.js").read_text(encoding="utf-8")
    assert "data.file_model_graphics" in text
    assert "No graphic shows training rows because the model file has none." in text

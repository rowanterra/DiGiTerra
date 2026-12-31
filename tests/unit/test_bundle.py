"""Run manifest, model card, bundle export, gated import, and the two scripts.

Training runs through run_model_training with a dict-backed store, as the app
does, so the manifest is the one the app would write. Export and import go
through the Flask test client.
"""

import io
import json
import re
import subprocess
import sys
import uuid
import warnings
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from core.state import get_session_storage
from python_scripts import config
from python_scripts.preprocessing.progress_tracker import get_result, remove_tracker
from python_scripts.reporting.bundle import (
    BUNDLE_FORMAT,
    BundleError,
    load_bundle,
    read_manifest,
    render_model_card,
    sha256_file,
)
from tests.traced_memory import traced
from tests.unit.test_pipelines import BASE

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
DIABETES = ROOT / "examples" / "diabetes.csv"


@pytest.fixture
def client():
    from app import app

    app.config["TESTING"] = True
    return app.test_client()


def _train_in_session(sid: str, extra=None) -> dict:
    """Upload-equivalent store, then a Linear run scoped to the session directory."""
    from python_scripts.app_model_training import run_model_training

    store = get_session_storage(sid)
    store.clear()
    df = pd.read_csv(DIABETES)
    store["data"] = df
    store["data_fingerprint"] = {
        "filename": "diabetes.csv",
        "sha256": sha256_file(DIABETES),
        "bytes": DIABETES.stat().st_size,
        "rows": len(df),
        "columns": len(df.columns),
        "uploaded_at": "2026-09-04T00:00:00+00:00",
    }
    n = len(df.columns)
    payload = dict(BASE, indicators=list(range(n - 1)), predictors=[n - 1], models="Linear", seedValue=7)
    payload.update(extra or {})
    token = config.set_session_scope(sid)
    try:
        run_model_training(sid, payload, sid, lambda s: get_session_storage(s))
        result = get_result(sid)
    finally:
        config.reset_session_scope(token)
    remove_tracker(sid)
    assert result is not None and "error" not in result, result
    return result


def test_manifest_and_model_card_are_written_with_the_run():
    sid = uuid.uuid4().hex
    result = _train_in_session(sid)
    assert result["model_card_url"].endswith("model_card.html")
    token = config.set_session_scope(sid)
    try:
        vis_dir = config.VIS_DIR.current()
    finally:
        config.reset_session_scope(token)
    manifest = json.loads((vis_dir / "manifest.json").read_text())
    assert manifest["format"] == BUNDLE_FORMAT
    assert manifest["data"]["sha256"] == sha256_file(DIABETES)
    assert manifest["model"]["name"] == "Linear" and manifest["model"]["seed"] == 7
    assert manifest["metrics"]["valscore"] == result["valscore"]
    assert manifest["environment"]["packages"]["scikit-learn"]
    assert manifest["baseline"]["kind"] == "regression"
    assert manifest["request"]["testSize"] == BASE["testSize"]
    card = (vis_dir / "model_card.html").read_text(encoding="utf-8")
    assert "<script" not in card
    assert manifest["data"]["sha256"] in card
    assert "R² (test)" in card and "(validation)" not in card


def test_export_then_import_round_trip_and_predict(client, monkeypatch):
    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)

    r = client.get("/export-bundle")
    assert r.status_code == 200, r.get_json()
    assert r.headers["Content-Disposition"].endswith("digiterra_Linear_bundle.zip")
    names = set(zipfile.ZipFile(io.BytesIO(r.data)).namelist())
    assert {"manifest.json", "model_card.html", "model_card.json", "model.skops"} <= names
    manifest = read_manifest(io.BytesIO(r.data))
    assert manifest["artifact"]["sha256"]

    # A fresh session with import disabled: refused before the file is read.
    other = uuid.uuid4().hex
    client.set_cookie("digiterra_session", other)
    monkeypatch.delenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", raising=False)
    r2 = client.post("/import-bundle", data={"bundle": (io.BytesIO(r.data), "b.zip")})
    assert r2.status_code == 403

    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    r3 = client.post("/import-bundle", data={"bundle": (io.BytesIO(r.data), "b.zip")})
    assert r3.status_code == 200, r3.get_json()
    assert r3.get_json()["model"]["name"] == "Linear"
    store = get_session_storage(other)
    assert store["model"] is not None and store["model_type"] == "regression"

    rows = pd.read_csv(DIABETES).iloc[:5, :-1]
    buf = io.BytesIO(rows.to_csv(index=False).encode())
    r4 = client.post("/predict", data={"predictFile": (buf, "new.csv")})
    assert r4.status_code == 200, r4.get_json()
    assert r4.get_json()["summary"][0]["n"] == 5


def test_altered_artifact_is_refused(client):
    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    data = client.get("/export-bundle").data
    src = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name in src.namelist():
            payload = src.read(name)
            if name == "model.skops":
                payload = payload + b"\x00"
            z.writestr(name, payload)
    out.seek(0)
    with pytest.raises(BundleError, match="does not match"):
        load_bundle(out, force=True)


def test_the_hash_refusal_names_the_file_in_the_bundle(client):
    """The message hardcoded model.joblib while the code had already picked the member."""
    from python_scripts.reporting.bundle import MODEL_NAME

    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    data = client.get("/export-bundle").data
    src = zipfile.ZipFile(io.BytesIO(data))
    assert MODEL_NAME in src.namelist(), "this bundle is not in the current format"
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name in src.namelist():
            payload = src.read(name)
            if name == MODEL_NAME:
                payload = payload + b"\x00"
            z.writestr(name, payload)
    out.seek(0)
    with pytest.raises(BundleError) as caught:
        load_bundle(out, force=True)
    message = str(caught.value)
    assert MODEL_NAME in message, message
    assert "model.joblib" not in message, message


def test_bundle_from_another_installation_is_refused(client, monkeypatch, tmp_path):
    """A valid hash is not authenticity: a foreign key, or no signature, is refused before unpickling."""
    import python_scripts.reporting.bundle as bundle_mod

    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    monkeypatch.setenv("DIGITERRA_BUNDLE_KEY", "attacker-key")
    data = client.get("/export-bundle").data  # signed under the attacker's key with a matching hash
    monkeypatch.setenv("DIGITERRA_BUNDLE_KEY", "victim-key")
    with pytest.raises(BundleError, match="signature does not verify"):
        load_bundle(io.BytesIO(data), force=True)
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    r = client.post("/import-bundle", data={"bundle": (io.BytesIO(data), "b.zip")})
    assert r.status_code == 400 and "signature" in r.get_json()["error"]

    # An unsigned bundle (signature stripped from the manifest) is refused as well.
    src = zipfile.ZipFile(io.BytesIO(data))
    manifest = json.loads(src.read("manifest.json"))
    manifest["artifact"].pop("signature")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name in src.namelist():
            z.writestr(name, json.dumps(manifest).encode() if name == "manifest.json" else src.read(name))
    out.seek(0)
    with pytest.raises(BundleError, match="signature does not verify"):
        load_bundle(out, force=True)
    # The explicit command-line escape loads it.
    out.seek(0)
    manifest2, objects = load_bundle(out, force=True, trust_unsigned=True)
    assert objects["model"] is not None
    assert bundle_mod.key_id(b"victim-key") != manifest2["artifact"]["key_id"]


def test_signing_key_file_is_created_once(monkeypatch, tmp_path):
    import python_scripts.reporting.bundle as bundle_mod

    monkeypatch.delenv("DIGITERRA_BUNDLE_KEY", raising=False)
    monkeypatch.setattr(bundle_mod, "_key_file", lambda: tmp_path / "bundle_signing.key")
    k1 = bundle_mod.signing_key()
    k2 = bundle_mod.signing_key()
    assert k1 == k2 and len(k1) == 64
    assert bundle_mod.signing_key(create=False) == k1
    assert bundle_mod.signature_valid(b"abc", bundle_mod.sign_bytes(b"abc", k1), k1)
    assert not bundle_mod.signature_valid(b"abc", bundle_mod.sign_bytes(b"abc", k1), b"other")


def test_import_rejects_a_zip_without_a_manifest(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("readme.txt", "not a bundle")
    out.seek(0)
    r = client.post("/import-bundle", data={"bundle": (out, "x.zip")})
    assert r.status_code == 400
    # The directory check names the stray file before any member is read.
    assert "unexpected parts" in r.get_json()["error"]

    # A zip holding only allowed names but no manifest is refused on the manifest.
    only_card = io.BytesIO()
    with zipfile.ZipFile(only_card, "w") as z:
        z.writestr("model_card.html", "<p>no manifest</p>")
    only_card.seek(0)
    r = client.post("/import-bundle", data={"bundle": (only_card, "y.zip")})
    assert r.status_code == 400 and "manifest" in r.get_json()["error"]


def test_model_card_escapes_markup():
    manifest = {
        "format": BUNDLE_FORMAT,
        "model": {"name": "<img src=x onerror=alert(1)>", "features": ["a"], "targets": ["b"]},
        "data": {"filename": "x.csv"},
        "metrics": {},
        "environment": {"packages": {}},
    }
    card = render_model_card(manifest)
    assert "<img" not in card and "&lt;img" in card


def test_score_and_rerun_scripts(client, tmp_path):
    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    bundle = tmp_path / "bundle.zip"
    bundle.write_bytes(client.get("/export-bundle").data)
    rows = tmp_path / "rows.csv"
    pd.read_csv(DIABETES).iloc[:8, :-1].to_csv(rows, index=False)

    out = tmp_path / "pred.csv"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "score_bundle.py"), str(bundle), str(rows), "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    pred = pd.read_csv(out)
    assert len(pred) == 8 and any(c.startswith("Predicted_") for c in pred.columns)

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "rerun_bundle.py"), str(bundle), str(DIABETES)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "all recorded metrics reproduced" in proc.stdout

    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "rerun_bundle.py"), str(bundle), str(rows)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=60,
    )
    assert proc.returncode == 2 and "hash mismatch" in proc.stderr


def _zip_bomb_bundle(good_bundle: bytes, member: str, inflated_mb: int) -> io.BytesIO:
    """The manifest of a real bundle with one member replaced by a compressible run."""
    src = zipfile.ZipFile(io.BytesIO(good_bundle))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in src.namelist():
            payload = b"\x00" * (inflated_mb << 20) if name == member else src.read(name)
            z.writestr(name, payload)
    out.seek(0)
    return out


def test_compressed_bundle_is_refused_before_the_payload_is_inflated(client, monkeypatch, tmp_path):
    """The signature can only be checked after model.skops is read, so the zip is bounded first."""
    import python_scripts.reporting.bundle as bundle_mod

    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    good = client.get("/export-bundle").data
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")

    bomb = _zip_bomb_bundle(good, "model.skops", inflated_mb=64)
    assert len(bomb.getvalue()) < 1 << 20  # a small file that declares 64 MB
    path = tmp_path / "bomb.zip"
    path.write_bytes(bomb.getvalue())
    peak, error = traced(
        "from python_scripts.reporting.bundle import load_bundle",
        "load_bundle(open(path, 'rb'), force=True)",
        path,
    )
    assert error.startswith("BundleError") and re.search("is 64 MB|inflates|larger than", error)
    assert peak < 8 << 20, f"peak {peak / 2**20:.1f} MB"

    # The same refusal reaches the route, and the manifest read is bounded too.
    bomb.seek(0)
    r = client.post("/import-bundle", data={"bundle": (bomb, "b.zip")})
    assert r.status_code == 400
    assert "model.skops" in r.get_json()["error"]

    manifest_bomb = _zip_bomb_bundle(good, "manifest.json", inflated_mb=64)
    with pytest.raises(BundleError, match="inflates|is 64 MB|larger than"):
        bundle_mod.read_manifest(manifest_bomb)


def test_bundle_with_an_unexpected_member_is_refused(client):
    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    good = client.get("/export-bundle").data
    src = zipfile.ZipFile(io.BytesIO(good))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name in src.namelist():
            z.writestr(name, src.read(name))
        z.writestr("../../etc/passwd", b"root:x:0:0:")
    out.seek(0)
    with pytest.raises(BundleError, match="unexpected parts"):
        load_bundle(out, force=True)


def test_a_declared_size_that_lies_is_still_bounded_while_streaming(client, monkeypatch):
    """The directory is data from the file; the streaming read enforces the cap again."""
    import python_scripts.reporting.bundle as bundle_mod

    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    good = client.get("/export-bundle").data
    bomb = _zip_bomb_bundle(good, "model.skops", inflated_mb=32)
    # Preflight passes at a generous member cap; the byte cap still stops the read.
    monkeypatch.setattr(bundle_mod, "MAX_BUNDLE_MEMBER_MB", 4)
    monkeypatch.setattr(bundle_mod, "MAX_BUNDLE_TOTAL_MB", 4096)
    with pytest.raises(BundleError, match="4 MB"):
        load_bundle(bomb, force=True)


def test_the_artifact_is_not_a_pickle_and_names_what_it_builds(client):
    """Format v2 stores the objects as data; loading refuses any type outside the allowlist."""
    from python_scripts.reporting import artifact
    from python_scripts.reporting.bundle import BUNDLE_FORMAT, MODEL_NAME

    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    data = client.get("/export-bundle").data
    names = set(zipfile.ZipFile(io.BytesIO(data)).namelist())
    assert MODEL_NAME == "model.skops" and MODEL_NAME in names
    assert "model.joblib" not in names
    manifest = read_manifest(io.BytesIO(data))
    assert manifest["format"] == BUNDLE_FORMAT
    assert manifest["artifact"]["serializer"].startswith("skops")

    payload = zipfile.ZipFile(io.BytesIO(data)).read(MODEL_NAME)
    # Nothing in a DiGiTerra artifact falls outside the allowlist.
    assert artifact.untrusted_types(payload) == []
    # And it is not a pickle: joblib cannot read it.
    # And it is not a pickle: the bytes are a zip of named parts, not a pickle
    # stream, so nothing in them can be an instruction to run.
    assert payload[:2] == b"PK"
    assert b"\x80\x04" not in payload[:16]
    inner = set(zipfile.ZipFile(io.BytesIO(payload)).namelist())
    assert "schema.json" in inner


def test_an_artifact_naming_an_unlisted_type_is_refused(monkeypatch):
    """The allowlist is what stops a foreign file, before any object is built."""
    import skops.io as sio

    from python_scripts.reporting import artifact

    class Sneaky:
        def __init__(self):
            self.x = 1

    payload = sio.dumps({"model": Sneaky()})
    refused = artifact.untrusted_types(payload)
    assert refused and any("Sneaky" in name for name in refused)
    with pytest.raises(artifact.ArtifactError, match="does not load"):
        artifact.loads(payload)


def test_an_artifact_that_calls_a_builtin_is_refused(tmp_path):
    """The review of 2026-09-24 built a skops file whose root is a reduce node naming
    builtins.eval; the prefix allowlist admitted it and the loader ran it. The exact
    allowlist refuses it before anything is built."""
    import json
    import zipfile

    from python_scripts.reporting import artifact

    marker = tmp_path / "ran"
    code = f"__import__('pathlib').Path({str(marker)!r}).write_text('x')"

    def jsonnode(value, i):
        return {
            "__class__": "str",
            "__module__": "builtins",
            "__loader__": "JsonNode",
            "content": json.dumps(value),
            "is_json": True,
            "__id__": i,
        }

    eval_node = {
        "__class__": "eval",
        "__module__": "builtins",
        "__loader__": "ConstructorFromReduceNode",
        "content": {
            "__class__": "tuple",
            "__module__": "builtins",
            "__loader__": "TupleNode",
            "content": [jsonnode(code, 101)],
            "__id__": 102,
        },
        "__id__": 103,
    }
    schema = {
        "__class__": "dict",
        "__module__": "builtins",
        "__loader__": "DictNode",
        "content": {"model": eval_node},
        "key_types": {
            "__class__": "list",
            "__module__": "builtins",
            "__loader__": "ListNode",
            "content": [{"__class__": "str", "__module__": "builtins", "__loader__": "TypeNode", "__id__": 9}],
            "__id__": 10,
        },
        "__id__": 11,
        "protocol": 2,
        "_skops_version": "0.14.0",
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("schema.json", json.dumps(schema))
    payload = buf.getvalue()
    refused = artifact.untrusted_types(payload)
    assert "builtins.eval" in refused
    with pytest.raises(artifact.ArtifactError):
        artifact.loads(payload)
    assert not marker.exists(), "the artifact ran code on load"
    assert "builtins.eval" not in artifact.TRUSTED_TYPES
    assert not any(name.endswith(".") for name in artifact.TRUSTED_TYPES), "the allowlist is exact, not prefixes"


def test_a_legacy_pickle_bundle_needs_the_flag(monkeypatch, tmp_path):
    """A v1 bundle still opens, but only where the operator says pickles are allowed."""
    import joblib

    from python_scripts.reporting import artifact
    from python_scripts.reporting.bundle import LEGACY_BUNDLE_FORMAT, sha256_bytes, sign_bytes, signing_key

    monkeypatch.setenv("DIGITERRA_BUNDLE_KEY", "legacy-key")
    import numpy as np
    from sklearn.linear_model import LinearRegression

    model = LinearRegression().fit(np.arange(20).reshape(10, 2), np.arange(10))
    payload = joblib.dumps({"model": model}) if hasattr(joblib, "dumps") else None
    if payload is None:
        buf = io.BytesIO()
        joblib.dump({"model": model}, buf)
        payload = buf.getvalue()
    key = signing_key(create=True)
    manifest = {
        "format": LEGACY_BUNDLE_FORMAT,
        "artifact": {
            "file": "model.joblib",
            "sha256": sha256_bytes(payload),
            "signature": sign_bytes(payload, key),
            "key_id": None,
        },
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("manifest.json", json.dumps(manifest))
        z.writestr("model.joblib", payload)
    out.seek(0)

    monkeypatch.delenv("DIGITERRA_ALLOW_LEGACY_PICKLE", raising=False)
    with pytest.raises(BundleError, match="older format"):
        load_bundle(out, force=True)
    out.seek(0)
    monkeypatch.setenv("DIGITERRA_ALLOW_LEGACY_PICKLE", "1")
    _, objects = load_bundle(out, force=True)
    assert objects["model"] is not None
    assert artifact.legacy_pickle_allowed()


def test_the_radius_neighbors_fallback_estimator_is_on_the_allowlist():
    """The sweep caught this name being wrong, which would have refused its artifact."""
    from python_scripts.models.regression_models.train_radius_neighbors_regressor import (
        RadiusNeighborsWithFallback,
    )
    from python_scripts.reporting import artifact

    dotted = f"{RadiusNeighborsWithFallback.__module__}.{RadiusNeighborsWithFallback.__name__}"
    assert dotted in artifact.OWN_TRUSTED_TYPES


def test_a_birch_model_is_written_as_its_prediction_state():
    """skops refuses the Birch type; the artifact holds BirchCentroids, which predicts the same labels.

    Until 2026-09-25 a Birch run could not be exported as a bundle at all.
    """
    import numpy as np
    from sklearn.cluster import Birch

    from python_scripts.reporting import artifact

    X = np.random.default_rng(0).normal(size=(30, 3))
    model = Birch(n_clusters=2).fit(X)
    data = artifact.dumps({"model": model})
    assert artifact.untrusted_types(data) == []
    loaded = artifact.loads(data)["model"]
    assert type(loaded).__name__ == "BirchCentroids"
    assert (loaded.predict(X) == model.predict(X)).all() and (loaded.labels_ == model.labels_).all()


def test_a_bundle_loaded_after_another_run_takes_its_record_and_plots_with_it(client, monkeypatch):
    """Ridge on 3 columns is exported, Lasso on 9 columns is trained, the Ridge bundle is loaded.

    The page showed Lasso's plots beside Ridge's predictions, and an export wrote a
    signed bundle with the Ridge model inside Lasso's record.
    """
    import pandas as pd

    from tests.unit.test_applicability_uncertainty import _predict, _train

    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    frame = pd.read_csv("examples/diabetes.csv")
    _train(client, "examples/diabetes.csv", [0, 1, 2], [10], "Ridge", "Numeric", 0)
    ridge_predictions, _ = _predict(client, frame.iloc[:20, :3])
    ridge_bundle = client.get("/export-bundle").data
    ridge_record = json.loads(zipfile.ZipFile(io.BytesIO(ridge_bundle)).read("manifest.json"))

    _train(client, "examples/diabetes.csv", list(range(9)), [9], "Lasso", "Numeric", 0)
    _, lasso_answer = _predict(client, frame.iloc[:20, :9])
    assert lasso_answer["training_visualization"]

    r = client.post(
        "/import-bundle",
        data={"bundle": (io.BytesIO(ridge_bundle), "bundle.zip")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, r.get_json()
    for name in ("model_performance.xlsx", "visualizations.pdf", "training_feature_map.json"):
        assert client.get(f"/download/{name}").status_code != 200, name

    predictions, answer = _predict(client, frame.iloc[:20, :3])
    predicted = [c for c in predictions.columns if c.startswith("Predicted_")]
    pd.testing.assert_frame_equal(predictions[predicted], ridge_predictions[predicted])
    assert answer["training_visualization"] is None
    assert answer.get("map_visualization") is None

    exported = client.get("/export-bundle").data
    record = json.loads(zipfile.ZipFile(io.BytesIO(exported)).read("manifest.json"))
    assert record["model"]["name"] == ridge_record["model"]["name"]
    assert record["model"]["features"] == ridge_record["model"]["features"]
    assert record["data"] == ridge_record["data"]
    assert record["metrics"] == ridge_record["metrics"]

    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    again = client.post(
        "/import-bundle",
        data={"bundle": (io.BytesIO(exported), "bundle.zip")},
        content_type="multipart/form-data",
    )
    assert again.status_code == 200, again.get_json()
    assert again.get_json()["model"]["name"] == ridge_record["model"]["name"]


def test_the_scorer_reads_a_missing_value_code_as_a_blank_like_the_app(client, tmp_path):
    """The app predicted a row with "--" from the training fill. The scorer raised ValueError."""
    import io

    sid = uuid.uuid4().hex
    _train_in_session(sid, {"dropMissing": "indicator", "imputeStrategy": "mean"})
    client.set_cookie("digiterra_session", sid)
    bundle = tmp_path / "bundle.zip"
    bundle.write_bytes(client.get("/export-bundle").data)
    frame = pd.read_csv(DIABETES).iloc[:6, :-1].astype(object)
    frame.iloc[1, 2] = "--"
    frame.iloc[4, 5] = "#DIV/0!"
    rows = tmp_path / "rows.csv"
    frame.to_csv(rows, index=False)

    answer = client.post("/predict", data={"predictFile": (io.BytesIO(rows.read_bytes()), "rows.csv")})
    assert answer.status_code == 200, answer.get_json()
    from_app = pd.read_csv(io.BytesIO(client.get("/download/" + answer.get_json()["results_file"]).data))

    out = tmp_path / "pred.csv"
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "score_bundle.py"), str(bundle), str(rows), "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    from_scorer = pd.read_csv(out)
    column = next(c for c in from_app.columns if c.startswith("Predicted_"))
    assert len(from_scorer) == len(from_app) == 6
    assert from_scorer[column].tolist() == pytest.approx(from_app[column].tolist())


def test_an_export_refuses_a_session_whose_files_are_from_a_run_it_did_not_keep(client):
    """The server stopped after a run moved its files and before the session was saved.

    The saved session then had the earlier model, and the folder had the workbook and
    plots of the later run. The export zipped the two together.
    """
    from python_scripts.reporting.bundle import MIXED_RUN_MESSAGE

    sid = uuid.uuid4().hex
    _train_in_session(sid)
    store = get_session_storage(sid)
    folder = config.VIS_DIR.base / sid
    run_id = store["run_id"]
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == run_id == config.read_run_id(folder)
    client.set_cookie("digiterra_session", sid)
    assert client.get("/export-bundle").status_code == 200

    # The files of a later run are in the folder. The session and the record are of the first run.
    config.write_run_id(folder, uuid.uuid4().hex)
    refused = client.get("/export-bundle")
    assert refused.status_code == 404
    assert refused.get_json()["error"] == MIXED_RUN_MESSAGE

    # The record of the later run was written too. The session still has the first model.
    later = config.read_run_id(folder)
    manifest["run_id"] = later
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert client.get("/export-bundle").get_json()["error"] == MIXED_RUN_MESSAGE

    # A complete run puts the three names in step again.
    _train_in_session(sid)
    assert client.get("/export-bundle").status_code == 200


def test_a_record_that_was_not_written_leaves_a_session_that_the_export_refuses(client, monkeypatch):
    """A second run kept its model while the record of the first run stayed in the folder."""
    from python_scripts import app_model_training
    from python_scripts.reporting.bundle import MIXED_RUN_MESSAGE

    sid = uuid.uuid4().hex
    _train_in_session(sid)

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(app_model_training, "write_run_record", fail)
    _train_in_session(sid, {"seedValue": 8})
    client.set_cookie("digiterra_session", sid)
    refused = client.get("/export-bundle")
    assert refused.status_code == 404
    assert refused.get_json()["error"] == MIXED_RUN_MESSAGE


def test_a_loaded_bundle_exports_again_with_the_run_name_of_its_record(client, monkeypatch):
    sid = uuid.uuid4().hex
    _train_in_session(sid)
    client.set_cookie("digiterra_session", sid)
    bundle = client.get("/export-bundle").data
    other = uuid.uuid4().hex
    _train_in_session(other, {"seedValue": 9})
    client.set_cookie("digiterra_session", other)
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    assert client.post("/import-bundle", data={"bundle": (io.BytesIO(bundle), "b.zip")}).status_code == 200
    again = client.get("/export-bundle")
    assert again.status_code == 200, again.get_json()
    assert read_manifest(io.BytesIO(again.data))["run_id"] == get_session_storage(sid)["run_id"]


def _cluster_bundle(client, tmp_path, model):
    from python_scripts.app_model_training import run_model_training

    sid = uuid.uuid4().hex
    store = get_session_storage(sid)
    store.clear()
    frame = pd.read_csv(ROOT / "examples" / "iris_clustering.csv").select_dtypes("number")
    store["data"] = frame
    payload = dict(BASE, indicators=list(range(frame.shape[1])), predictors=[], models=model)
    token = config.set_session_scope(sid)
    try:
        run_model_training(sid, payload, sid, lambda s: get_session_storage(s))
        result = get_result(sid)
    finally:
        config.reset_session_scope(token)
    remove_tracker(sid)
    assert result is not None and "error" not in result, result
    client.set_cookie("digiterra_session", sid)
    bundle = tmp_path / f"{model}.zip"
    bundle.write_bytes(client.get("/export-bundle").data)
    rows = tmp_path / "rows.csv"
    frame.iloc[:7].to_csv(rows, index=False)
    return bundle, rows


def _run_scorer(bundle, rows, out):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "score_bundle.py"), str(bundle), str(rows), "--out", str(out)],
        capture_output=True,
        text=True,
        cwd=ROOT,
        timeout=300,
    )


@pytest.mark.parametrize("model", ["agglo", "dbscan", "hdbscan", "optics", "spectral"])
def test_the_scorer_refuses_a_cluster_model_without_a_prediction_step_by_name(client, tmp_path, model):
    """The scorer ended with a traceback, and the app named Spectral, DBSCAN, or OPTICS for each model."""
    bundle, rows = _cluster_bundle(client, tmp_path, model)
    proc = _run_scorer(bundle, rows, tmp_path / "pred.csv")
    assert proc.returncode != 0
    assert "Traceback" not in proc.stderr
    assert "has no prediction step" in proc.stderr
    answer = client.post("/predict", data={"predictFile": (io.BytesIO(rows.read_bytes()), "rows.csv")})
    assert answer.status_code == 400
    message = answer.get_json()["error"]
    assert message in proc.stderr
    named = {"agglo": "Agglomerative", "dbscan": "DBSCAN", "hdbscan": "HDBSCAN", "optics": "OPTICS"}
    assert named.get(model, "Spectral") in message
    if model == "agglo":
        assert "OPTICS" not in message and "DBSCAN" not in message


@pytest.mark.parametrize("model", ["birch", "kmeans"])
def test_the_scorer_names_the_cluster_column_as_the_app_does(client, tmp_path, model):
    bundle, rows = _cluster_bundle(client, tmp_path, model)
    out = tmp_path / "pred.csv"
    proc = _run_scorer(bundle, rows, out)
    assert proc.returncode == 0, proc.stderr
    from_scorer = pd.read_csv(out)
    answer = client.post("/predict", data={"predictFile": (io.BytesIO(rows.read_bytes()), "rows.csv")})
    assert answer.status_code == 200, answer.get_json()
    from_app = pd.read_csv(io.BytesIO(client.get("/download/" + answer.get_json()["results_file"]).data))
    assert "Predicted_Cluster" in from_scorer.columns
    assert "Predicted_Target" not in from_scorer.columns
    assert from_scorer["Predicted_Cluster"].tolist() == from_app["Predicted_Cluster"].tolist()

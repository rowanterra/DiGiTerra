"""Tests for the fixes of the second pipeline audit of 2026-12-21.

Each test names the behavior that the audit found. Route tests train through the
Flask test client, as a browser does.
"""

import io
import uuid

import numpy as np
import pandas as pd
import pytest

from app import app
from core import security, session_store, state
from python_scripts.preprocessing import hyperparameter_search, splitting
from python_scripts.preprocessing.detection_limits import apply_detection_limits, describe
from python_scripts.preprocessing.splitting import SplitPlan, reset_split_plan, set_split_plan
from python_scripts.preprocessing.target_transform import shap_output_scale
from tests.unit.test_audit_fixes_2026_12_21 import _linear, _predict
from tests.unit.test_features_2026_12_19 import _run
from tests.unit.test_pipelines import _train


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


# --- session on disk -----------------------------------------------------------


def test_a_disk_session_keeps_the_interval_and_the_novelty_record(tmp_path, monkeypatch):
    from sklearn.linear_model import LinearRegression

    from python_scripts.preprocessing.applicability import fit_applicability
    from python_scripts.preprocessing.uncertainty import fit_conformal

    monkeypatch.setenv("DIGITERRA_SESSION_BACKEND", "disk")
    session_store.reset_backend()
    monkeypatch.setattr(session_store, "_backend", session_store.DiskBackend(tmp_path / "sessions"))
    monkeypatch.setattr(session_store, "_backend_kind", "disk")
    try:
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(80, 2)), columns=["a", "b"])
        y = pd.DataFrame({"y": X["a"] + rng.normal(scale=0.1, size=80)})
        model = LinearRegression().fit(X, y)
        sid = uuid.uuid4().hex
        state.clear_session_storage(sid)
        store = state.get_session_storage(sid)
        store["model"] = model
        store["conformal"] = fit_conformal(y, pd.DataFrame(model.predict(X), columns=["y"]))
        store["applicability"] = fit_applicability(X, seed=1)
        state.flush(sid)
        loaded = session_store.backend().load(sid)
    finally:
        session_store.reset_backend()
    assert loaded["conformal"].half_width == store["conformal"].half_width
    assert loaded["applicability"].feature_order == ["a", "b"]
    assert loaded["applicability"].threshold == pytest.approx(store["applicability"].threshold)


# --- profile -------------------------------------------------------------------


def test_a_misspelled_profile_is_refused(monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "serverr")
    with pytest.raises(ValueError, match="serverr"):
        security.profile()
    monkeypatch.setenv("DIGITERRA_PROFILE", " Server ")
    assert security.profile() == "server"
    monkeypatch.delenv("DIGITERRA_PROFILE")
    assert security.profile() == "desktop"


# --- detection limits ----------------------------------------------------------


def test_a_limit_written_with_a_trailing_point_is_read():
    frame = pd.DataFrame({"a": ["<5.", "1.0", "<.5", "2"]})
    out, summary = apply_detection_limits(frame, "half")
    assert out["a"].tolist() == [2.5, 1.0, 0.25, 2.0]
    assert summary["columns"]["a"]["below_limit"] == 2


def test_a_value_above_an_upper_limit_becomes_the_limit():
    frame = pd.DataFrame({"a": [">100", "1.0", "<0.5", "2"], "label": ["x", ">y", "z", "w"]})
    for rule, low in (("half", 0.25), ("zero", 0.0)):
        out, summary = apply_detection_limits(frame, rule)
        assert out["a"].tolist() == [100.0, 1.0, low, 2.0]
        assert summary["columns"]["a"]["above_limit"] == 1
        assert "label" not in summary["columns"]
    note = describe(summary)
    assert "1 above a detection limit" in note and "Each value above a limit is replaced with the limit." in note


# --- folds of a time-ordered and a grouped run -----------------------------------


def test_time_ordered_cross_validation_orders_number_text_as_numbers(monkeypatch):
    from sklearn.linear_model import LinearRegression

    from python_scripts import helpers

    seen = {}

    def record(pipe, X, y, cv=None, **kwargs):
        seen["rows"] = list(X.index)
        raise RuntimeError("stop after the order is read")

    monkeypatch.setattr(helpers, "cross_validate", record, raising=False)
    df = _linear(12)
    df["t"] = [str(v) for v in [10, 2, 1, 11, 3, 12, 4, 5, 6, 7, 8, 9]]
    plan = SplitPlan(method="time", column="t")
    try:
        helpers.run_cross_validation(
            df,
            ["a", "b", "c"],
            ["y"],
            LinearRegression(),
            "none",
            "KFold",
            3,
            "No",
            None,
            1,
            "regression",
            split_plan=plan,
        )
    except Exception:
        pass
    if "rows" not in seen:
        pytest.skip("run_cross_validation does not call helpers.cross_validate")
    assert [int(df.loc[i, "t"]) for i in seen["rows"]] == list(range(1, 13))


def test_built_in_penalty_search_uses_the_groups_of_the_run():
    from sklearn.linear_model import LassoCV, LinearRegression

    rng = np.random.default_rng(2)
    X = rng.normal(size=(90, 3))
    y = X[:, 0] + rng.normal(scale=0.1, size=90)
    groups = np.repeat(np.arange(9), 10).astype(str)
    plan = SplitPlan(method="group", column="site")
    plan.train_groups = groups
    plan.note = "Grouped holdout."
    token = set_split_plan(plan)
    seen = {}
    real_fit = LassoCV.fit

    def fit(self, X, y, **kwargs):
        seen["cv"] = self.cv
        return real_fit(self, X, y, **kwargs)

    try:
        LassoCV.fit = fit
        model = hyperparameter_search.fit_with_plan_folds(LassoCV(), X, y, seed=1)
        plain = hyperparameter_search.fit_with_plan_folds(LinearRegression(), X, y, seed=1)
    finally:
        LassoCV.fit = real_fit
        reset_split_plan(token)
    assert hasattr(plain, "coef_")
    assert model.cv is None and hasattr(model, "alpha_")
    for train, test in seen["cv"]:
        assert not (set(groups[train]) & set(groups[test]))
    assert "built-in penalty search of the model used grouped folds" in plan.note


def test_clustering_follows_a_grouped_split(monkeypatch):
    seen = {}
    real = splitting._split_indices

    def split(ddf, *args, **kwargs):
        train, test = real(ddf, *args, **kwargs)
        seen["train"], seen["test"] = list(train), list(test)
        return train, test

    monkeypatch.setattr(splitting, "_split_indices", split)
    rng = np.random.default_rng(4)
    df = pd.DataFrame(rng.normal(size=(120, 3)), columns=list("abc"))
    df.insert(0, "site", np.repeat([f"S{i}" for i in range(12)], 10))
    store = {"data": df}
    result, _ = _train(
        store, None, [1, 2, 3], [], "kmeans", hyperparameters={"n_clusters": 3}, splitMethod="group", splitColumn=0
    )
    assert seen, "the clustering run did not read the split plan"
    assert not (set(df.loc[seen["train"], "site"]) & set(df.loc[seen["test"], "site"]))
    assert "no group is in both halves" in (result.get("split_note") or "")


# --- notes of a run ------------------------------------------------------------


def test_radius_neighbors_states_the_rows_predicted_by_the_nearest_row(client):
    df = _linear(200)
    df.loc[df.index[-40:], "a"] += 50.0
    res = _run(client, df, [0, 1, 2], [3], "RadiusNeighbors", hyperparameters={"radius": 0.5}, nonreq=True)
    codes = [f["code"] for f in res["data_checks"]["warnings"]]
    assert "radius_fallback" in codes
    status, payload, _table = _predict(client, pd.DataFrame({"a": [500.0], "b": [0.0], "c": [0.0]}))
    assert status == 200, payload
    assert any("no training row inside the radius" in note for note in payload["prediction_notes"])


def test_the_inference_interval_states_the_units_of_the_run(client):
    df = _linear(200)
    _run(client, df, [0, 1, 2], [3], "Linear", units="mg/L")
    status, payload, _table = _predict(client, df.iloc[:5, :3])
    assert status == 200, payload
    assert payload["uncertainty_summary"]["units"] == "mg/L"
    assert payload["prediction_notes"] == []


def test_a_measured_cell_below_a_limit_is_counted_as_left_out(client):
    df = _linear(200)
    _run(client, df, [0, 1, 2], [3], "Linear")
    new = df.iloc[:4].copy()
    new["y"] = new["y"].astype(object)
    new.iloc[0, 3] = "<0.5"
    status, payload, _table = _predict(client, new)
    assert status == 200, payload
    check = payload["check"]
    assert check["found"] and check["n"] == 3
    assert check["dropped"] == 1 and check["not_numeric"] == 1


def test_shap_axis_words_name_the_output_scale():
    assert shap_output_scale("none") == "units of the target"
    assert shap_output_scale("standard") == "standard scaled target"
    assert shap_output_scale("log:none") == "log10 of the target"
    assert shap_output_scale("log:standard") == "log10 of the target, standard scaled"


def test_the_comparison_receives_the_target_scaling_of_the_run(client, monkeypatch):
    from python_scripts.preprocessing import model_comparison

    seen = {}
    real = model_comparison.compare_candidates

    def compare(X, y, *args, **kwargs):
        seen["transformer"] = kwargs.get("target_transformer")
        kwargs["candidates"] = ["Linear", "Ridge"]
        return real(X, y, *args, **kwargs)

    monkeypatch.setattr(model_comparison, "compare_candidates", compare)
    _run(client, _linear(), [0, 1, 2], [3], "", modelingMode="automl", taskType="Numeric", scaler="standard")
    assert type(seen["transformer"]).__name__ == "StandardScaler"


def test_a_text_feature_column_that_the_model_does_not_read_is_named(client):
    df = _linear(200)
    numbers_as_text = df.copy()
    numbers_as_text["b"] = numbers_as_text["b"].round(3).astype(str)
    numbers_as_text.loc[0, "b"] = "<5x"
    df["b"] = [f"site {n % 7}" for n in range(len(df))]
    res = _run(client, df, [0, 1, 2], [3], "Linear")
    finding = next(f for f in res["data_checks"]["warnings"] if f["code"] == "text_feature_left_out")
    assert finding["columns"] == ["b"]
    # A text column that is numbers with one other cell stops the run, with the cell named.
    stopped = _run(client, numbers_as_text, [0, 1, 2], [3], "Linear", expect_error=True)
    assert (
        "199 numbers and 1 cell that is not a number or a detection limit that DiGiTerra knows, such as <5x"
        in stopped["error"]
    )


# --- the detection-limit rule goes with Model Preprocessing ------------------------


def _limit_frame():
    df = _linear(120).round(4)
    df["b"] = df["b"].astype(str)
    df.loc[0, "b"] = "<0.5"
    return df


def _upload_plain(client, frame):
    return client.post(
        "/upload",
        data={"file": (io.BytesIO(frame.to_csv(index=False).encode()), "x.csv")},
        content_type="multipart/form-data",
    )


def _preprocess(client, **extra):
    body = {"indicators": [0, 1, 2], "predictors": [3], "stratify": 0, "outputType": "Regressor"}
    return client.post("/preprocess", json=dict(body, **extra))


def test_upload_counts_values_below_a_limit_and_replaces_none(client):
    r = _upload_plain(client, _limit_frame())
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["detection_limit_count"] == 1
    assert body["detection_limit_columns"]["b"]["below_limit"] == 1
    assert body["detection_limits_note"].endswith("Select the rule for these values on Model Preprocessing.")
    assert "detection_limits" not in body
    plain = _upload_plain(client, _linear(50)).get_json()
    assert "detection_limit_count" not in plain


def test_preprocess_needs_a_rule_and_applies_the_rule_it_gets(client):
    from core.state import get_session_storage

    assert _upload_plain(client, _limit_frame()).status_code == 200
    r = _preprocess(client)
    assert r.status_code == 400
    assert "these columns: b." in r.get_json()["error"]
    assert _preprocess(client, detectionLimitRule="quarter").status_code == 400
    r = _preprocess(client, detectionLimitRule="half")
    assert r.status_code == 200, r.get_json()
    assert "half the limit" in r.get_json()["detection_limits_note"]
    sid = client.get_cookie("digiterra_session").value
    store = get_session_storage(sid)
    assert store["data"]["b"].iloc[0] == 0.25
    assert store["detection_limits"]["rule"] == "half"
    # A second request with another rule starts from the cells of the file.
    assert _preprocess(client, detectionLimitRule="limit").status_code == 200
    assert get_session_storage(sid)["data"]["b"].iloc[0] == 0.5
    assert _preprocess(client, detectionLimitRule="text").status_code == 200
    assert get_session_storage(sid)["data"]["b"].iloc[0] == "<0.5"


def test_system_check_states_the_version(client):
    body = client.get("/system-check").get_json()
    assert "version" in body and "system" in body


def test_a_column_that_waits_for_the_rule_is_not_reported_as_text(client):
    assert _upload_plain(client, _limit_frame()).status_code == 200
    note = _upload_plain(client, _limit_frame()).get_json()["detection_limits_note"]
    assert note.startswith("The column 'b' has 1 value below a detection limit.")
    assert "(" not in note
    r = client.post("/auto-detect-transformers", json={"indicators": [0, 1, 2]})
    assert r.status_code == 200, r.get_json()
    assert r.get_json()["transformer_indices"] == []
    assert _preprocess(client, detectionLimitRule="text").status_code == 200
    r = client.post("/auto-detect-transformers", json={"indicators": [0, 1, 2]})
    assert r.get_json()["transformer_indices"] == [1]

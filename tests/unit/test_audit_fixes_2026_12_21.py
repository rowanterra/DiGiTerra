"""Tests for the fixes of the pipeline audit of 2026-12-21.

Each test checks a number, a row set, or a fold, not the wording of a note alone.
"""

import io
import time
import uuid

import numpy as np
import pandas as pd
import pytest

from core.flask_app import app
from python_scripts import helpers
from python_scripts.preprocessing import model_comparison, splitting
from python_scripts.preprocessing.detection_limits import apply_detection_limits
from python_scripts.preprocessing.hyperparameter_search import apply_hyperparameter_search
from python_scripts.preprocessing.outlier_handling import apply_cap_bounds, apply_outlier_handling, get_cap_bounds
from python_scripts.preprocessing.splitting import SplitPlan, reset_split_plan, set_split_plan, split_indices
from python_scripts.preprocessing.target_transform import LogTarget, limited_count, reset_limited_count
from python_scripts.preprocessing.uncertainty import fit_conformal, get_conformal_shortfall, min_validation_rows
from tests.unit.test_features_2026_12_19 import _run, _skewed


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _linear(n=300, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 3)), columns=list("abc"))
    df["y"] = 3 * df["a"] + df["b"] + rng.normal(scale=0.2, size=n)
    return df


def _predict(client, frame):
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(frame.to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    table = None
    if r.status_code == 200:
        table = pd.read_csv(io.BytesIO(client.get("/download/predictions.csv").data))
    return r.status_code, r.get_json(), table


# --- AutoML comparison -------------------------------------------------------


def test_automl_compares_the_candidates_on_training_rows_only(client, monkeypatch):
    seen = {}
    real_compare = model_comparison.compare_candidates
    real_split = splitting._split_indices

    def compare(X, y, *args, **kwargs):
        seen["compared"] = set(X.index)
        kwargs["candidates"] = ["Linear", "Ridge"]
        return real_compare(X, y, *args, **kwargs)

    def split(*args, **kwargs):
        train, test = real_split(*args, **kwargs)
        seen["train"], seen["test"] = set(train), set(test)
        return train, test

    monkeypatch.setattr(model_comparison, "compare_candidates", compare)
    monkeypatch.setattr(splitting, "_split_indices", split)
    res = _run(client, _linear(), [0, 1, 2], [3], "", modelingMode="automl", taskType="Numeric")

    assert seen["compared"] == seen["train"]
    assert not (seen["compared"] & seen["test"])
    assert len(seen["test"]) == 60
    assert res["model_comparison"]["rows"] == 240
    assert "60 test rows were not used" in res["model_comparison"]["note"]


def test_the_comparison_encodes_a_category_column_of_the_run():
    rng = np.random.default_rng(0)
    kind = rng.choice(["p", "q", "r"], size=240)
    X = pd.DataFrame({"noise": rng.normal(size=240), "kind": kind})
    y = pd.Series(pd.Series(kind).map({"p": 0.0, "q": 5.0, "r": 10.0}).to_numpy() + rng.normal(scale=0.1, size=240))
    without = model_comparison.compare_candidates(X, y, "regression", None, candidates=["Linear"], seeds=1)
    with_kind = model_comparison.compare_candidates(
        X, y, "regression", None, candidates=["Linear"], seeds=1, categorical_cols=["kind"]
    )
    assert without["summary"][0]["mean"] < 0.2
    assert with_kind["summary"][0]["mean"] > 0.95


def test_a_time_ordered_comparison_scores_later_rows_only(monkeypatch):
    folds = []
    real = model_comparison.cross_val_score

    def record(pipe, X, y, cv=None, **kwargs):
        # The time value of each row, not its position, so a wrong sort fails the test.
        folds.extend((list(order.loc[X.index[tr]]), list(order.loc[X.index[te]])) for tr, te in cv.split(X, y))
        return real(pipe, X, y, cv=cv, **kwargs)

    monkeypatch.setattr(model_comparison, "cross_val_score", record)
    df = _linear(120)
    # Number text: "10" sorts before "2" as text, and after it as a number.
    order = pd.Series(np.random.default_rng(3).permutation(120), index=df.index, name="t").astype(str)
    model_comparison.compare_candidates(
        df[list("abc")], df["y"], "regression", None, candidates=["Linear"], time_order=order
    )
    assert folds
    for train, test in folds:
        assert max(int(v) for v in train) < min(int(v) for v in test)


# --- outlier capping ---------------------------------------------------------


def test_capping_bounds_are_stored_and_applied_to_new_rows(client):
    df = _linear()
    _run(client, df, [0, 1, 2], [3], "Linear", modelingMode="advanced", outlierMethod="IQR", outlierAction="cap")
    new = df.iloc[:3, :3].copy()
    new.iloc[1] = new.iloc[0]
    new.iloc[2] = new.iloc[0]
    new.iloc[0, 0], new.iloc[1, 0] = 10.0, 1000.0
    status, payload, table = _predict(client, new)
    assert status == 200, payload
    column = next(c for c in table.columns if c.startswith("Predicted"))
    # Both values are above the upper bound, so both rows get the bound and one prediction.
    assert table[column].iloc[0] == pytest.approx(table[column].iloc[1])
    assert table[column].iloc[0] < 3 * 4 + abs(new.iloc[0, 1]) + 1
    assert table[column].iloc[0] != pytest.approx(table[column].iloc[2])
    assert "2 feature values" in payload["outlier_capping_note"]
    assert table["capped_columns"].fillna("").tolist() == [first := df.columns[0], first, ""]
    # The applicability columns describe the uploaded values, not the capped ones.
    flagged = table["out_of_range_columns"].fillna("").astype(str)
    assert first in flagged.iloc[1].split(", ")
    assert flagged.iloc[2] == ""


def test_cap_bounds_function_counts_changed_cells():
    train = pd.DataFrame({"a": np.arange(100.0), "flag": [0, 1] * 50})
    test = pd.DataFrame({"a": [500.0, 50.0], "flag": [1, 0]})
    _train, capped_test, _mask = apply_outlier_handling(train, test, None, "IQR", "cap")
    bounds = get_cap_bounds()
    assert set(bounds["lower"]) == {"a"}
    out, changed = apply_cap_bounds(test, bounds)
    assert changed == 1
    assert out["a"].tolist() == capped_test["a"].tolist()
    apply_outlier_handling(train, test, None, "IQR", "remove")
    assert get_cap_bounds() is None


# --- folds of the search -----------------------------------------------------


def _search_folds(monkeypatch, plan, X, y):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV

    captured = {}
    real_fit = GridSearchCV.fit

    def fit(self, X, y=None, **params):
        captured["folds"] = [(list(tr), list(te)) for tr, te in self.cv.split(X, y, params.get("groups"))]
        return real_fit(self, X, y, **params)

    monkeypatch.setattr(GridSearchCV, "fit", fit)
    token = set_split_plan(plan)
    try:
        apply_hyperparameter_search(Ridge(), X, y, "grid", param_grid={"alpha": [0.1, 1.0]}, cv_folds=4, seed=3)
    finally:
        reset_split_plan(token)
    return captured["folds"]


def test_a_time_ordered_run_tunes_on_earlier_rows(monkeypatch):
    df = _linear(100)
    plan = SplitPlan(method="time", column="t")
    folds = _search_folds(monkeypatch, plan, df[list("abc")], df["y"].to_numpy())
    assert len(folds) == 4
    for train, test in folds:
        assert max(int(v) for v in train) < min(int(v) for v in test)
    assert "time-ordered folds" in plan.note


def test_group_labels_follow_outlier_removal(monkeypatch):
    df = _linear(100)
    labels = np.repeat([f"g{i}" for i in range(10)], 10)
    plan = SplitPlan(method="group", column="g")
    plan.train_groups = labels
    token = set_split_plan(plan)
    keep = np.ones(100, dtype=bool)
    keep[[3, 40, 77]] = False
    try:
        splitting.keep_train_groups(keep)
    finally:
        reset_split_plan(token)
    assert len(plan.train_groups) == 97
    folds = _search_folds(monkeypatch, plan, df[list("abc")][keep], df["y"].to_numpy()[keep])
    for train, test in folds:
        assert not (set(plan.train_groups[train]) & set(plan.train_groups[test]))
    assert "grouped folds" in plan.note and "random folds" not in plan.note


def test_a_grouped_split_is_near_the_requested_share_of_rows():
    sizes = [200, 5, 5, 5, 5, 20, 20, 20, 10, 10, 30, 30, 15, 15, 10]
    groups = np.concatenate([[f"g{i}"] * n for i, n in enumerate(sizes)])
    df = pd.DataFrame({"g": groups, "x": np.arange(len(groups), dtype=float)})
    from sklearn.model_selection import GroupShuffleSplit

    _tr, first = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=5).split(df, groups=groups))
    plan = SplitPlan(method="group", column="g")
    train, test = split_indices(df, 0.2, 5, plan=plan)
    assert not (set(groups[train]) & set(groups[test]))
    assert abs(len(test) / len(df) - 0.2) <= abs(len(first) / len(df) - 0.2)
    assert abs(len(test) / len(df) - 0.2) < 0.05
    # Groups of equal size: the first draw is the split, as before.
    equal = pd.DataFrame({"g": np.repeat([f"s{i}" for i in range(20)], 5)})
    _tr, first_equal = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=5).split(equal, groups=equal["g"])
    )
    _train, test_equal = split_indices(equal, 0.2, 5, plan=SplitPlan(method="group", column="g"))
    assert sorted(test_equal) == sorted(first_equal)


# --- zeros -------------------------------------------------------------------


def test_all_columns_zero_removal_drops_a_row_with_any_zero():
    df = pd.DataFrame({"a": [0, 1, 2, 0], "b": [5, 0, 3, 0], "t": [1, 2, 3, 0], "site": list("wxyz")})
    out = helpers.preprocess_data(
        df,
        target_cols=["t"],
        indicator_cols=["a", "b"],
        drop_missing="none",
        impute_strategy="none",
        drop_zero="all",
        zero_handle="drop",
    )
    assert out["site"].tolist() == ["y"]


def test_a_log_model_refuses_replaced_target_zeros(client):
    df = _skewed()
    df.loc[:4, "y"] = 0.0
    res = _run(
        client,
        df,
        [0, 1, 2, 3],
        [4],
        "Linear",
        expect_error=True,
        targetTransform="log",
        dropZero="target",
        zeroHandle="0.01",
    )
    assert "5 values of 0" in res["error"]


def test_replaced_target_zeros_are_reported(client):
    df = _linear()
    df.loc[:6, "y"] = 0.0
    res = _run(client, df, [0, 1, 2], [3], "Linear", dropZero="indicatorAndTarget", zeroHandle="mean")
    codes = {f["code"]: f for f in res["data_checks"]["warnings"]}
    assert "replaced 7 target values" in codes["target_zeros_replaced"]["message"]
    res = _run(client, df, [0, 1, 2], [3], "Linear", dropZero="indicator", zeroHandle="mean")
    assert "target_zeros_replaced" not in {f["code"] for f in res["data_checks"]["warnings"]}


# --- detection limits at inference -------------------------------------------


def test_new_rows_follow_the_rule_in_a_column_with_no_such_cell_in_training(client):
    df = _linear()
    df["a"], df["b"] = df["a"].abs() + 1, (df["b"].abs() + 1).round(3).astype(str)
    df.loc[0, "b"] = "<0.5"
    _run(client, df, [0, 1, 2], [3], "Linear", upload_form={"detectionLimitRule": "limit"})
    new = df.iloc[1:4, :3].copy()
    new["a"] = new["a"].astype(object)
    new.iloc[0, 0] = "<0.5"
    twin = new.copy()
    twin.iloc[0, 0] = 0.5
    status, payload, table = _predict(client, new)
    assert status == 200, payload
    assert "The column 'a' has 1 value below a detection limit." in payload["detection_limits_note"]
    _status, _payload, table_twin = _predict(client, twin)
    column = next(c for c in table.columns if c.startswith("Predicted"))
    assert table[column].iloc[0] == pytest.approx(table_twin[column].iloc[0])


def test_the_run_settings_record_the_rule_for_the_bundle_scorer(client):
    from core.state import get_session_storage

    df = _linear()
    _run(client, df, [0, 1, 2], [3], "Linear", upload_form={"detectionLimitRule": "zero"})
    cfg = get_session_storage(client.get_cookie("digiterra_session").value)["inference_config"]
    assert cfg["detection_limit_rule"] == "zero"
    frame, summary = apply_detection_limits(pd.DataFrame({"a": ["<2", "3"]}), cfg["detection_limit_rule"], {"a"})
    assert frame["a"].tolist() == [0.0, 3.0] and summary["columns"]["a"]["below_limit"] == 1


# --- interval, export, back-transform ----------------------------------------


def test_no_interval_from_fewer_than_nine_rows():
    assert min_validation_rows() == 9
    rng = np.random.default_rng(0)
    y = rng.normal(size=8)
    assert fit_conformal(pd.DataFrame({"t": y}), pd.DataFrame({"t": np.zeros(8)})) is None
    assert get_conformal_shortfall() == 8
    y = rng.normal(size=9)
    fitted = fit_conformal(pd.DataFrame({"t": y}), pd.DataFrame({"t": np.zeros(9)}))
    assert fitted.half_width["t"] == pytest.approx(np.abs(y).max())
    assert get_conformal_shortfall() is None


def test_a_small_test_set_gives_a_finding_and_no_interval(client):
    res = _run(client, _linear(30), [0, 1, 2], [3], "Linear", testSize="0.20")
    codes = {f["code"]: f["message"] for f in res["data_checks"]["warnings"]}
    assert "6 rows" in codes["interval_not_measured"]
    status, payload, table = _predict(client, _linear(30).iloc[:4, :3])
    assert status == 200
    assert "lower_90" not in table.columns


def test_prediction_export_keeps_formula_text_as_text():
    frame = pd.DataFrame({"id": ["=1+1", "@x", "-2+3", "-5", "plain"], "=col": [1.0, -2.0, 3.0, 4.0, 5.0]})
    out = helpers.text_cells_as_text(frame)
    assert out["'=col"].tolist() == [1.0, -2.0, 3.0, 4.0, 5.0]
    assert out["id"].tolist() == ["'=1+1", "'@x", "'-2+3", "-5", "plain"]
    assert frame["id"].tolist()[0] == "=1+1"
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        out.to_excel(writer, index=False)
    import openpyxl

    sheet = openpyxl.load_workbook(io.BytesIO(buffer.getvalue())).active
    assert all(cell.data_type != "f" for row in sheet.iter_rows() for cell in row)


def test_the_back_transform_counts_limited_values():
    reset_limited_count()
    transform = LogTarget().fit(np.array([[1.0], [10.0]]))
    out = transform.inverse_transform(np.array([[400.0], [2.0], [-400.0]]))
    assert out.ravel().tolist() == [1e300, 100.0, 1e-300]
    assert limited_count() == 2


# --- cross-validation --------------------------------------------------------


def test_cross_validation_states_the_steps_it_leaves_out(client):
    res = _run(
        client,
        _linear(),
        [0, 1, 2],
        [3],
        "Linear",
        modelingMode="advanced",
        outlierMethod="IQR",
        outlierAction="cap",
        crossValidationType="KFold",
        crossValidationFolds=3,
    )
    codes = {f["code"]: f["message"] for f in res["data_checks"]["warnings"]}
    assert "outlier handling" in codes["cross_validation_scope"]
    res = _run(client, _linear(), [0, 1, 2], [3], "Linear", crossValidationType="KFold", crossValidationFolds=3)
    assert "cross_validation_scope" not in {f["code"] for f in res["data_checks"]["warnings"]}


def test_an_imported_bundle_applies_the_detection_limit_rule(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")
    df = _linear()
    df["a"] = df["a"].abs() + 1
    _run(client, df, [0, 1, 2], [3], "Linear", upload_form={"detectionLimitRule": "limit"})
    bundle = client.get("/export-bundle").data
    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    r = client.post("/import-bundle", data={"bundle": (io.BytesIO(bundle), "bundle.zip")})
    assert r.status_code == 200, r.get_json()
    new = df.iloc[1:3, :3].copy().astype(object)
    new.iloc[0, 0] = "<0.5"
    twin = new.copy()
    twin.iloc[0, 0] = 0.5
    status, payload, table = _predict(client, new)
    assert status == 200, payload
    _status, _payload, table_twin = _predict(client, twin)
    column = next(c for c in table.columns if c.startswith("Predicted"))
    assert table[column].iloc[0] == pytest.approx(table_twin[column].iloc[0])


def test_cross_validation_of_two_targets_uses_the_log_transform(client, monkeypatch):
    built = []
    real = helpers.TransformedTargetRegressor

    def record(*args, **kwargs):
        built.append(type(kwargs.get("transformer")).__name__)
        return real(*args, **kwargs)

    monkeypatch.setattr(helpers, "TransformedTargetRegressor", record)
    df = _skewed()
    df["y2"] = df["y"] * 2 + 1
    res = _run(
        client,
        df,
        [0, 1, 2, 3],
        [4, 5],
        "Linear",
        targetTransform="log",
        crossValidationType="KFold",
        crossValidationFolds=3,
    )
    assert res.get("cross_validation_summary")
    assert "LogTarget" in built


# --- every upload format, from upload to prediction --------------------------


def _as_format(frame, ext):
    buffer = io.BytesIO()
    if ext == "csv":
        buffer.write(frame.to_csv(index=False).encode())
    elif ext in ("tsv", "txt"):
        buffer.write(frame.to_csv(index=False, sep="\t").encode())
    elif ext == "parquet":
        frame.to_parquet(buffer, index=False, engine="pyarrow")
    else:
        frame.to_excel(buffer, index=False, engine="openpyxl")
    buffer.seek(0)
    return buffer


def _format_run(client, ext, frame, new):
    from tests.unit.test_features_2026_12_19 import _request, get_result

    client.set_cookie("digiterra_session", uuid.uuid4().hex)
    r = client.post(
        "/upload",
        data={"file": (_as_format(frame, ext), f"x.{ext}"), "detectionLimitRule": "half"},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, r.get_json()
    upload = r.get_json()
    r = client.post(
        "/preprocess", json={"indicators": [0, 1, 2], "predictors": [3], "stratify": 0, "outputType": "Regressor"}
    )
    assert r.status_code == 200, r.get_json()
    r = client.post("/process", json=_request([0, 1, 2], [3], "Linear", filename=f"x.{ext}"))
    assert r.status_code in (200, 202), r.get_json()
    sid, res = r.get_json()["session_id"], None
    for _ in range(2400):
        res = get_result(sid)
        if res is not None:
            break
        time.sleep(0.25)
    assert res is not None and "error" not in res, res
    r = client.post(
        "/predict", data={"predictFile": (_as_format(new, ext), f"new.{ext}")}, content_type="multipart/form-data"
    )
    assert r.status_code == 200, r.get_json()
    table = pd.read_csv(io.BytesIO(client.get("/download/predictions.csv").data))
    return upload, res, table[next(c for c in table.columns if c.startswith("Predicted"))].tolist()


@pytest.mark.parametrize("ext", ["tsv", "txt", "xlsx", "xlsm", "parquet"])
def test_each_upload_format_trains_and_predicts_like_csv(client, ext):
    """Upload, training and prediction of new rows in one format give the numbers of the CSV run.

    Column b has one cell "<0.5" in both files, so the column is text in every format
    and the detection-limit rule applies.
    """
    df = _linear(120).round(6)
    df["a"], df["b"] = df["a"].abs() + 1, (df["b"].abs() + 1).astype(str)
    df.loc[0, "b"] = "<0.5"
    new = df.iloc[:5, :3].copy()
    upload_csv, res_csv, pred_csv = _format_run(client, "csv", df, new)
    upload, res, pred = _format_run(client, ext, df, new)
    assert upload["rows"] == upload_csv["rows"] == 120
    assert "The column 'b' has 1 value below a detection limit." in upload["detection_limits_note"]
    for key in ("trainscore", "valscore"):
        assert float(res[key]) == pytest.approx(float(res_csv[key]), rel=1e-9)
    assert pred == pytest.approx(pred_csv, rel=1e-9)

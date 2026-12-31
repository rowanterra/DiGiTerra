"""Tests for the features added on 2026-12-19.

Log target transform, detection-limit handling, the Group Column outside the
Advanced mode, and column widths in the performance workbook.
"""

import io
import time
import uuid
import warnings

import numpy as np
import pandas as pd
import pytest

from core.flask_app import app
from python_scripts.app_model_training import validate_training_request
from python_scripts.helpers import fit_xlsx_column_widths
from python_scripts.preprocessing.detection_limits import apply_detection_limits, describe, parse_rule
from python_scripts.preprocessing.guardrails import run_guardrails
from python_scripts.preprocessing.progress_tracker import get_result
from python_scripts.preprocessing.target_transform import (
    LogTarget,
    check_positive_target,
    parse_target_transform,
    target_scaler_kind,
)
from python_scripts.preprocessing.utilities import _get_scaler

warnings.filterwarnings("ignore")


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _skewed(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    df["y"] = np.exp(2 * df["a"] + rng.normal(scale=0.3, size=n))
    return df


def _upload(client, frame, name="x.csv", **form):
    data = {"file": (io.BytesIO(frame.to_csv(index=False).encode()), name)}
    data.update(form)
    return client.post("/upload", data=data, content_type="multipart/form-data")


def _request(indicators, predictors, model, **kw):
    payload = dict(
        hyperparameters={},
        nonreq=False,
        scaler="standard",
        units="",
        sigfig=3,
        seedValue=33,
        testSize="0.20",
        stratifyBool=False,
        dropMissing="none",
        imputeStrategy="none",
        dropZero="none",
        quantileBinDict={"quantile": 0, "bin": 0, "binsLabel": ""},
        useTransformer="No",
        transformerCols=[],
        filename="x.csv",
        crossValidationType="None",
        modelingMode="simple",
        indicators=indicators,
        predictors=predictors,
        models=model,
    )
    payload.update(kw)
    return payload


def _run(client, frame, indicators, predictors, model, upload_form=None, expect_error=False, **kw):
    assert _upload(client, frame, **(upload_form or {})).status_code == 200
    # The rule for values below a detection limit goes with the preprocessing request.
    # A test that sends the rule with the upload gets the replacement there.
    r = client.post(
        "/preprocess",
        json={
            "indicators": indicators,
            "predictors": predictors,
            "stratify": 0,
            "outputType": "Regressor",
            "detectionLimitRule": kw.pop("preprocessRule", "half"),
        },
    )
    assert r.status_code == 200, r.get_json()
    r = client.post("/process", json=_request(indicators, predictors, model, **kw))
    if expect_error and r.status_code == 400:
        return r.get_json()
    assert r.status_code in (200, 202), r.get_json()
    sid = r.get_json()["session_id"]
    for _ in range(2400):
        res = get_result(sid)
        if res is not None:
            if not expect_error:
                assert "error" not in res, res
            return res
        time.sleep(0.25)
    raise AssertionError("the run did not finish")


# --- log target transform -----------------------------------------------------


def test_log_target_round_trip_with_and_without_a_scaler():
    y = np.array([[0.01], [1.0], [250.0], [4e5]])
    for kind in ("standard", "none"):
        t = _get_scaler(target_scaler_kind(kind, "log"))
        assert isinstance(t, LogTarget)
        t.fit(y)
        np.testing.assert_allclose(t.inverse_transform(t.transform(y)), y, rtol=1e-9)
    assert target_scaler_kind("standard", "none") == "standard"


def test_log_target_is_stored_and_loaded_in_the_model_artifact(tmp_path):
    from python_scripts.reporting import artifact

    t = _get_scaler("log:standard").fit(np.array([[1.0], [10.0], [100.0]]))
    assert "python_scripts.preprocessing.target_transform.LogTarget" in artifact.OWN_TRUSTED_TYPES
    import skops.io as sio

    path = tmp_path / "t.skops"
    sio.dump(t, path)
    unknown = set(sio.get_untrusted_types(file=path)) - set(artifact.OWN_TRUSTED_TYPES)
    loaded = sio.load(path, trusted=sio.get_untrusted_types(file=path))
    np.testing.assert_allclose(loaded.inverse_transform([[0.0]]), t.inverse_transform([[0.0]]))
    assert not any("target_transform" in name for name in unknown)


@pytest.mark.parametrize("bad", ["ln", "Log10", 5, True])
def test_unknown_target_transform_is_refused(bad):
    with pytest.raises(ValueError, match="targetTransform"):
        parse_target_transform(bad)
    with pytest.raises(ValueError, match="targetTransform"):
        validate_training_request(_request([0], [1], "Linear", targetTransform=bad))


def test_missing_target_transform_means_none():
    assert parse_target_transform(None) == "none"
    assert parse_target_transform("") == "none"
    assert parse_target_transform("log") == "log"


def test_log_transform_refuses_a_target_at_or_below_zero():
    y = pd.DataFrame({"y": [1.0, 0.0, 3.0, -2.0]})
    with pytest.raises(ValueError, match=r"above 0 in every row.*2 row"):
        check_positive_target(y, ["y"])


def test_skew_warning_names_the_log_setting_and_is_absent_after_it_is_set():
    df = _skewed()
    plain = run_guardrails(df, list("abcd"), ["y"], "regression")
    skew = [f for f in plain.findings if f.code == "skewed_target"]
    assert skew and "Target transform" in skew[0].message
    logged = run_guardrails(df, list("abcd"), ["y"], "regression", target_transform="log")
    assert "skewed_target" not in {f.code for f in logged.findings}


def test_log_run_reports_metrics_in_target_units_and_fits_better(client):
    df = _skewed()
    plain = _run(client, df, [0, 1, 2, 3], [4], "Linear")
    logged = _run(client, df, [0, 1, 2, 3], [4], "Linear", targetTransform="log")
    assert plain["target_transform"] == "none"
    assert logged["target_transform"] == "log10"
    assert "skewed_target" in repr(plain["data_checks"])
    assert "skewed_target" not in repr(logged["data_checks"])
    # Both scores are R2 on the test set in target units. The log fit is the better one.
    assert float(logged["valscore"]) > float(plain["valscore"]) + 0.1
    # Predictions for new rows come back in target units, near the measured values.
    new = df.iloc[:20]
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(new[list("abcd")].to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, r.get_json()
    predicted = np.array(r.get_json()["predictions_preview"]["Predicted_y"])
    assert (predicted > 0).all()
    ratio = predicted / new["y"].to_numpy()[: len(predicted)]
    assert np.median(ratio) == pytest.approx(1.0, abs=0.5)


def test_log_run_with_a_zero_target_stops_with_the_setting_named(client):
    df = _skewed()
    df.loc[3, "y"] = 0.0
    res = _run(client, df, [0, 1, 2, 3], [4], "Linear", expect_error=True, targetTransform="log")
    assert "above 0 in every row" in res["error"]
    assert "Target transform" in res["error"]


# --- detection limits ---------------------------------------------------------


def _censored():
    return pd.DataFrame(
        {
            "Fe": ["1.2", "<0.5", "3", "ND", "", "<= 0.05"],
            "site": ["A", "B", "C", "D", "E", "F"],
            "flag": ["ND", "ND", "ND", "ND", "ND", "ND"],
            "mixed": ["1", "<0.5", "trace", "2", "3", "4"],
            "Mn": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )


@pytest.mark.parametrize("rule,expected", [("half", [0.25, 0.025]), ("limit", [0.5, 0.05]), ("zero", [0.0, 0.0])])
def test_values_below_a_limit_follow_the_rule(rule, expected):
    out, summary = apply_detection_limits(_censored(), rule)
    fe = out["Fe"]
    assert pd.api.types.is_float_dtype(fe)
    assert [fe[1], fe[5]] == pytest.approx(expected)
    assert fe[0] == 1.2 and np.isnan(fe[3]) and np.isnan(fe[4])
    assert summary["columns"] == {"Fe": {"below_limit": 2, "no_limit": 1, "limits": [0.05, 0.5]}}
    # Label columns, token-only columns and columns with other text stay as text.
    for name in ("site", "flag", "mixed"):
        assert out[name].tolist() == _censored()[name].tolist()


def test_text_rule_changes_nothing_and_unknown_rule_is_refused():
    df = _censored()
    out, summary = apply_detection_limits(df, "text")
    assert out is df and summary["columns"] == {}
    assert describe(summary) is None
    with pytest.raises(ValueError):
        parse_rule("quarter")


def test_description_states_counts_and_the_rule():
    _, summary = apply_detection_limits(_censored(), "half")
    message = describe(summary)
    assert "The column 'Fe' has 2 values below a detection limit and 1 with no limit stated." in message
    assert "half the limit" in message


def test_upload_reports_detection_limits_and_the_column_becomes_numeric(client):
    r = _upload(client, _censored(), detectionLimitRule="half")
    assert r.status_code == 200, r.get_json()
    body = r.get_json()
    assert body["detection_limits"]["columns"]["Fe"]["below_limit"] == 2
    assert any("below a detection limit" in w for w in body.get("warnings", []))
    r = _upload(client, _censored(), detectionLimitRule="text")
    assert r.get_json().get("detection_limits", {}).get("columns", {}) == {}
    assert _upload(client, _censored(), detectionLimitRule="quarter").status_code == 400


def test_training_and_new_rows_use_the_same_detection_limit_rule(client):
    rng = np.random.default_rng(1)
    n = 200
    fe = np.exp(rng.normal(size=n))
    df = pd.DataFrame({"Fe": fe, "b": rng.normal(size=n)})
    df["y"] = 3 * np.minimum(fe, 5) + df["b"] + rng.normal(scale=0.1, size=n)
    text = df.copy()
    text["Fe"] = [("<0.5" if v < 0.5 else f"{v:.4f}") for v in fe]
    res = _run(client, text, [0, 1], [2], "Linear", upload_form={"detectionLimitRule": "limit"})
    assert "below a detection limit" in (res.get("detection_limits_note") or "")
    new = pd.DataFrame({"Fe": ["<0.5", "0.5"], "b": [0.0, 0.0]})
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(new.to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200, r.get_json()
    below, at_limit = r.get_json()["predictions_preview"]["Predicted_y"]
    assert below == pytest.approx(at_limit)


# --- group column outside Advanced --------------------------------------------


def _sites(n_sites=40, per=6, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_sites):
        base = rng.normal(size=3)
        level = rng.normal()
        for _ in range(per):
            x = base + rng.normal(scale=0.05, size=3)
            rows.append([f"S{s:02d}", *x, level + rng.normal(scale=0.05)])
    return pd.DataFrame(rows, columns=["site", "a", "b", "c", "y"])


def test_simple_mode_group_column_keeps_each_site_on_one_side(client):
    df = _sites()
    res = _run(client, df, [1, 2, 3], [4], "Linear", splitMethod="group", splitColumn=0)
    note = res.get("split_note") or ""
    assert "'site'" in note and "no group is in both sets" in note
    assert res["train_n"] + res["test_n"] == len(df)
    assert res["test_n"] % 6 == 0


def test_model_comparison_uses_grouped_folds_when_groups_are_given():
    from sklearn.preprocessing import StandardScaler

    from python_scripts.preprocessing.model_comparison import CANDIDATES, compare_candidates

    df = _sites()
    name = CANDIDATES["regression"][-1]
    kwargs = dict(candidates=CANDIDATES["regression"], seeds=1, folds=5, seed=33)
    plain = compare_candidates(df[list("abc")], df["y"], "regression", StandardScaler(), **kwargs)
    grouped = compare_candidates(df[list("abc")], df["y"], "regression", StandardScaler(), groups=df["site"], **kwargs)
    best_plain = max(np.mean(v) for v in plain["scores"].values())
    best_grouped = max(np.mean(v) for v in grouped["scores"].values())
    # Rows of one site are near copies. Random folds score the copies. Grouped folds do not.
    assert best_plain > 0.9, (name, plain["summary"])
    assert best_grouped < best_plain - 0.3, grouped["summary"]


def test_model_comparison_ranks_on_the_log_target_when_a_transformer_is_given():
    from sklearn.preprocessing import StandardScaler

    from python_scripts.preprocessing.model_comparison import compare_candidates

    df = _skewed()
    kwargs = dict(candidates=["Linear"], seeds=1, folds=5, seed=33)
    plain = compare_candidates(df[list("abcd")], df["y"], "regression", StandardScaler(), **kwargs)
    logged = compare_candidates(
        df[list("abcd")], df["y"], "regression", StandardScaler(), target_transformer=_get_scaler("log:none"), **kwargs
    )
    assert np.mean(logged["scores"]["Linear"]) > np.mean(plain["scores"]["Linear"])


# --- workbook column widths ---------------------------------------------------


def test_workbook_columns_are_wide_enough_for_their_labels(tmp_path):
    from openpyxl import load_workbook

    path = tmp_path / "p.xlsx"
    frame = pd.DataFrame({"Metric": ["Precision (macro)", "Recall (macro)"], "Value": [0.91, 0.9]})
    with pd.ExcelWriter(path) as writer:
        frame.to_excel(writer, sheet_name="Additional Metrics", index=False)
        pd.DataFrame({"x" * 200: [1]}).to_excel(writer, sheet_name="Wide", index=False)
    fit_xlsx_column_widths(path)
    book = load_workbook(path)
    assert book["Additional Metrics"].column_dimensions["A"].width >= len("Precision (macro)")
    assert book["Wide"].column_dimensions["A"].width <= 60


def test_width_fit_on_a_missing_file_does_not_raise(tmp_path):
    fit_xlsx_column_widths(tmp_path / "absent.xlsx")


def test_hyperparameter_search_of_a_grouped_run_uses_grouped_folds(client):
    df = _sites()
    res = _run(
        client,
        df,
        [1, 2, 3],
        [4],
        "RF",
        splitMethod="group",
        splitColumn=0,
        modelingMode="advanced",
        hyperparameterSearch="randomized",
        searchNIter=3,
        searchCVFolds=3,
        crossValidationType="KFold",
        crossValidationFolds=3,
    )
    assert "hyperparameter search used grouped folds" in res["split_note"]
    # Cross-validation fits the tuned model again on each grouped fold and finishes.
    assert res.get("cross_validation_summary")


def test_workbook_states_the_transform_the_split_and_the_detection_limit_rule(client):
    from openpyxl import load_workbook

    df = _skewed()
    df["a"] = [("<0.5" if v < -1 else f"{v + 2:.4f}") for v in df["a"]]
    _run(client, df, [0, 1, 2, 3], [4], "Linear", targetTransform="log")
    r = client.get("/download/model_performance.xlsx")
    assert r.status_code == 200
    sheet = load_workbook(io.BytesIO(r.data))["Preprocessing"]
    rows = {row[0]: row[1] for row in sheet.iter_rows(values_only=True) if row[0]}
    assert rows["Target transform"] == "Log (base 10)"
    assert rows["Train/test split"] == "Random split."
    assert "half the limit" in rows["Values below a detection limit"]


# --- defects from the retest of 2026-12-20 --------------------------------------


def test_the_built_app_uses_one_process_for_searches(monkeypatch):
    import sys

    from core import jobs

    monkeypatch.delenv("DIGITERRA_JOB_CORES", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert jobs.job_n_jobs() == 1
    monkeypatch.setenv("DIGITERRA_JOB_CORES", "3")
    assert jobs.job_n_jobs() == 3


def test_desktop_entry_point_calls_freeze_support_before_the_app_import():
    with open("desktop_app.py", encoding="utf-8") as fh:
        source = fh.read()
    assert source.index("multiprocessing.freeze_support()") < source.index("from core.desktop import main")


def test_prediction_response_states_the_replaced_cells_of_the_new_rows(client):
    rng = np.random.default_rng(1)
    fe = np.exp(rng.normal(size=200))
    df = pd.DataFrame({"Fe": [("<0.5" if v < 0.5 else f"{v:.4f}") for v in fe], "b": rng.normal(size=200)})
    df["y"] = 3 * np.minimum(fe, 5) + df["b"] + rng.normal(scale=0.1, size=200)
    assert "below a detection limit" in _upload(client, df).get_json()["detection_limits_note"]
    _run(client, df, [0, 1], [2], "Linear")

    def predict(frame):
        return client.post(
            "/predict",
            data={"predictFile": (io.BytesIO(frame.to_csv(index=False).encode()), "new.csv")},
            content_type="multipart/form-data",
        ).get_json()

    body = predict(pd.DataFrame({"Fe": ["<0.5", "0.5"], "b": [0.0, 0.0]}))
    assert "The column 'Fe' has 1 value below a detection limit." in body["detection_limits_note"]
    assert predict(pd.DataFrame({"Fe": [0.7, 0.5], "b": [0.0, 0.0]}))["detection_limits_note"] is None


def test_workbook_has_no_label_without_a_value_on_the_preprocessing_sheet(client):
    from openpyxl import load_workbook

    _run(client, _skewed(), [0, 1, 2, 3], [4], "Linear")
    sheet = load_workbook(io.BytesIO(client.get("/download/model_performance.xlsx").data))["Preprocessing"]
    rows = [(row[0], row[1]) for row in sheet.iter_rows(values_only=True)]
    assert all(value is not None for label, value in rows if label), rows
    assert ("Stratify Variable", "None") in rows
    assert "train_groups" not in [label for label, _ in rows]


def test_interval_of_a_log_model_is_a_factor_and_stays_above_zero():
    from python_scripts.preprocessing.uncertainty import fit_conformal, interval_bounds

    rng = np.random.default_rng(0)
    truth = np.exp(rng.normal(size=400))
    pred = truth * np.exp(rng.normal(scale=0.3, size=400))
    c = fit_conformal(pd.DataFrame({"y": truth[:200]}), pd.DataFrame({"y": pred[:200]}), scale="log10")
    assert c.scale == "log10"
    lower, upper = interval_bounds(c, pred[200:], c.half_width["y"])
    assert (lower > 0).all()
    covered = np.mean((truth[200:] >= lower) & (truth[200:] <= upper))
    assert 0.82 <= covered <= 0.97
    plain = fit_conformal(pd.DataFrame({"y": truth[:200]}), pd.DataFrame({"y": pred[:200]}))
    assert plain.scale == "linear"
    low, _ = interval_bounds(plain, pred[200:], plain.half_width["y"])
    assert (low < 0).any()


def test_log_run_writes_positive_interval_bounds_for_new_rows(client):
    df = _skewed()
    _run(client, df, [0, 1, 2, 3], [4], "Linear", targetTransform="log")
    new = pd.DataFrame({"a": [-3.0, 0.0, 2.0], "b": 0.0, "c": 0.0, "d": 0.0})
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(new.to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    body = r.get_json()
    assert body["uncertainty_summary"]["kind"] == "interval_factor"
    assert body["uncertainty_summary"]["factor"] > 1
    out = pd.read_csv(io.BytesIO(client.get("/download/predictions.csv").data))
    assert (out["lower_90"] > 0).all()
    ratio_low = out["Predicted_y"] / out["lower_90"]
    ratio_high = out["upper_90"] / out["Predicted_y"]
    np.testing.assert_allclose(ratio_low, ratio_high, rtol=1e-6)
    np.testing.assert_allclose(ratio_low, body["uncertainty_summary"]["factor"], rtol=1e-6)


def test_long_workbook_text_wraps_and_labels_have_no_colon(tmp_path):
    from openpyxl import load_workbook

    path = tmp_path / "p.xlsx"
    pd.DataFrame({"a": ["X_train shape:", "Note"], "b": ["(1, 2)", "word " * 40]}).to_excel(
        path, sheet_name="Preprocessing", index=False, header=False
    )
    fit_xlsx_column_widths(path)
    sheet = load_workbook(path)["Preprocessing"]
    assert sheet["A1"].value == "X_train shape"
    assert sheet["B2"].alignment.wrap_text


def test_log_model_with_a_negative_score_in_data_units_gets_a_warning(client):
    from python_scripts.preprocessing.guardrails import log_back_transform_finding

    assert log_back_transform_finding("0.8", "0.7", "log") is None
    assert log_back_transform_finding("-23.2", "0.7", "none") is None
    finding = log_back_transform_finding("-23.2", "0.7", "log")
    assert finding.code == "log_back_transform" and "-23.200" in finding.message
    # One training row far outside the others: the straight line on the logarithm
    # gives it a converted value far above every measured value.
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120)})
    df["y"] = np.exp(1.5 * df["a"] + rng.normal(scale=0.2, size=120))
    df.loc[0, "a"] = 9.0
    df.loc[0, "y"] = 5.0
    res = _run(client, df, [0, 1], [2], "Linear", targetTransform="log")
    codes = [f["code"] for f in res["data_checks"]["warnings"]]
    assert float(res["trainscore"]) < 0
    assert "log_back_transform" in codes


def test_prediction_column_has_the_name_of_the_target(client):
    df = _skewed().rename(columns={"y": "REE_ug_L"})
    _run(client, df, [0, 1, 2, 3], [4], "Linear")
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(df[list("abcd")].iloc[:5].to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    body = r.get_json()
    assert list(body["predictions_preview"]) == ["Predicted_REE_ug_L"]
    assert body["summary"][0]["column"] == "Predicted_REE_ug_L"
    out = pd.read_csv(io.BytesIO(client.get("/download/predictions.csv").data))
    assert {"Predicted_REE_ug_L", "lower_90", "upper_90"} <= set(out.columns)
    assert "Predicted_Target" not in out.columns

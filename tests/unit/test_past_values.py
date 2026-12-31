"""Tests for past-value columns (forecasting from earlier readings).

The tests of the module check each new column against a row-by-row calculation, and
check that no reading of the row's own time, of a later time or of another site
changes a new column. The route tests train a model, compare it with repeating the
last value, and predict a time the file does not have.
"""

import io
import json
import time
import uuid
import warnings

import numpy as np
import pandas as pd
import pytest

from core.flask_app import app
from python_scripts.preprocessing.past_values import (
    PastValuesSpec,
    add_next_rows,
    add_past_values,
    last_value_score,
    measure_step,
    parse_steps,
    prepare_prediction_table,
    time_keys,
)
from python_scripts.preprocessing.progress_tracker import get_result

warnings.filterwarnings("ignore")


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        c.set_cookie("digiterra_session", uuid.uuid4().hex)
        yield c


def _record(n=80, sites=("A", "B"), seed=0, drop=0.15, freq="D"):
    """Readings of two sites with gaps, in a shuffled row order."""
    rng = np.random.default_rng(seed)
    rows = []
    for site in sites:
        times = pd.date_range("2024-01-01", periods=n, freq=freq)
        keep = rng.random(n) > drop
        for stamp in times[keep]:
            rows.append((site, stamp.isoformat(), rng.normal(), rng.normal()))
    frame = pd.DataFrame(rows, columns=["site", "time", "x", "z"])
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)


def _by_hand(frame, row, column, days_back):
    """The value of column at the same site, days_back days before the row. NaN when absent."""
    times = pd.to_datetime(frame["time"])
    wanted = times[row] - pd.Timedelta(days=days_back)
    match = frame[(frame["site"] == frame["site"][row]) & (times == wanted)]
    return match[column].iloc[0] if len(match) else np.nan


def _same(a, b):
    return (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, abs=1e-12)


# --- the module -----------------------------------------------------------------


def test_each_past_value_matches_a_row_by_row_lookup():
    frame = _record()
    out, summary = add_past_values(frame, PastValuesSpec("time", ["x", "z"], [1, 3], [], "site"))
    assert summary["new_columns"] == [
        "x [1 d before]",
        "x [3 d before]",
        "z [1 d before]",
        "z [3 d before]",
    ]
    assert list(out.index) == list(frame.index) and out[list(frame.columns)].equals(frame)
    for row in range(len(frame)):
        for column in ("x", "z"):
            for lag in (1, 3):
                assert _same(out[f"{column} [{lag} d before]"][row], _by_hand(frame, row, column, lag))


def test_each_mean_matches_a_row_by_row_mean_and_ends_at_the_newest_past_value():
    frame = _record()
    out, _ = add_past_values(frame, PastValuesSpec("time", ["x"], [2], [5], "site"))
    name = "x [mean of 5 d to 2 d before]"
    for row in range(len(frame)):
        readings = [_by_hand(frame, row, "x", back) for back in range(2, 7)]
        present = [v for v in readings if not np.isnan(v)]
        expected = np.mean(present) if len(present) >= 3 else np.nan
        assert _same(out[name][row], expected)


def test_no_reading_of_the_same_or_a_later_time_enters_a_past_value_column():
    frame = _record(seed=3)
    spec = dict(time_column="time", columns=["x"], lags=[1, 2], windows=[4], site_column="site")
    before, summary = add_past_values(frame, PastValuesSpec(**spec))
    times = pd.to_datetime(frame["time"])
    for cut in times.sort_values().iloc[[10, 40, 90]]:
        changed = frame.copy()
        changed.loc[times >= cut, "x"] = 1e6
        after, _ = add_past_values(changed, PastValuesSpec(**spec))
        earlier_or_same = (times <= cut).to_numpy()
        for name in summary["new_columns"]:
            np.testing.assert_array_equal(before[name][earlier_or_same], after[name][earlier_or_same])
            assert not (after[name][earlier_or_same] > 1e5).any()


def test_a_reading_of_one_site_never_enters_a_row_of_another_site():
    frame = _record(seed=4)
    spec = dict(time_column="time", columns=["x"], lags=[1], windows=[3], site_column="site")
    before, summary = add_past_values(frame, PastValuesSpec(**spec))
    changed = frame.copy()
    changed.loc[changed["site"] == "B", "x"] = 1e6
    after, _ = add_past_values(changed, PastValuesSpec(**spec))
    site_a = (frame["site"] == "A").to_numpy()
    for name in summary["new_columns"]:
        np.testing.assert_array_equal(before[name][site_a], after[name][site_a])


def test_without_a_site_column_two_sites_at_one_time_are_refused():
    with pytest.raises(ValueError, match="share a time"):
        add_past_values(_record(drop=0), PastValuesSpec("time", ["x"], [1]))


def test_a_gap_gives_a_blank_and_not_the_reading_of_another_time():
    frame = pd.DataFrame({"t": [1, 2, 3, 6, 7], "x": [10.0, 20.0, 30.0, 60.0, 70.0]})
    out, summary = add_past_values(frame, PastValuesSpec("t", ["x"], [1, 2]))
    assert summary["spec"]["step"] == 1 and summary["gaps"] == 1
    np.testing.assert_array_equal(out["x [1 step before]"], [np.nan, 10, 20, np.nan, 60])
    np.testing.assert_array_equal(out["x [2 steps before]"], [np.nan, np.nan, 10, np.nan, np.nan])
    assert summary["rows_incomplete"] == 4


def test_uneven_times_use_the_reading_within_half_a_step():
    stamps = ["2024-01-01 00:00", "2024-01-01 00:16", "2024-01-01 00:29", "2024-01-01 00:45", "2024-01-01 01:22"]
    frame = pd.DataFrame({"time": stamps, "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out, summary = add_past_values(frame, PastValuesSpec("time", ["x"], [1], step=900))
    assert summary["step_text"] == "15 min"
    # 01:22 minus 15 min is 01:07, and no reading is within 7.5 min of that time.
    np.testing.assert_array_equal(out["x [15 min before]"], [np.nan, 1, 2, 3, np.nan])


def test_the_row_order_of_the_file_does_not_change_the_values():
    frame = _record(seed=5)
    spec = dict(time_column="time", columns=["x"], lags=[1], windows=[3], site_column="site")
    first, summary = add_past_values(frame, PastValuesSpec(**spec))
    shuffled = frame.sample(frac=1, random_state=9)
    second, _ = add_past_values(shuffled, PastValuesSpec(**spec))
    for name in summary["new_columns"]:
        np.testing.assert_array_equal(first[name].sort_index(), second[name].sort_index())


def test_the_step_is_the_most_common_time_between_readings():
    frame = _record(drop=0.3, freq="15min")
    keys, kind = time_keys(frame["time"], "time")
    assert kind == "datetime" and measure_step(keys, frame["site"].to_numpy()) == 900


def test_requests_that_cannot_be_used_are_refused_with_a_reason():
    frame = _record()
    with pytest.raises(ValueError, match="whole numbers"):
        parse_steps("1, 2.5", "Steps back")
    with pytest.raises(ValueError, match="whole numbers of 1 or more"):
        PastValuesSpec("time", ["x"], [0])
    with pytest.raises(ValueError, match="time column cannot also"):
        PastValuesSpec("time", ["time"], [1])
    with pytest.raises(ValueError, match="not numbers"):
        add_past_values(frame.assign(word="high"), PastValuesSpec("time", ["word"], [1], site_column="site"))
    with pytest.raises(ValueError, match="does not read as a date"):
        add_past_values(frame.assign(time="soon"), PastValuesSpec("time", ["x"], [1], site_column="site"))
    with pytest.raises(ValueError, match="blank cells"):
        add_past_values(frame.assign(time=[None, *frame["time"][1:]]), PastValuesSpec("time", ["x"], [1]))
    with pytest.raises(ValueError, match="limit is 200"):
        PastValuesSpec("time", ["x", "z"], list(range(1, 102)))


def test_dates_written_in_two_ways_are_read():
    frame = pd.DataFrame({"time": ["2024-01-01", "2024-01-02T00:00:00", "2024-01-03 00:00"], "x": [1.0, 2, 3]})
    out, _ = add_past_values(frame, PastValuesSpec("time", ["x"], [1]))
    np.testing.assert_array_equal(out["x [1 d before]"], [np.nan, 1, 2])


def test_last_value_score_compares_the_model_with_repeating_the_last_value():
    measured = pd.Series([1.0, 2.0, 3.0, 4.0], index=[10, 11, 12, 13])
    last = pd.Series([0.0, 1.0, 2.0, 3.0, 99.0], index=[10, 11, 12, 13, 14])
    good = last_value_score(measured, measured + 0.1, last)
    assert good["last_value_rmse"] == pytest.approx(1.0) and good["model_rmse"] == pytest.approx(0.1)
    assert good["model_beats_last_value"] and good["rmse_change_percent"] == pytest.approx(90)
    poor = last_value_score(measured, measured + 2.0, last)
    assert not poor["model_beats_last_value"] and "is not smaller than the error of repeating" in poor["sentence"]


def test_next_rows_hold_the_newest_readings_as_past_values():
    frame = _record(n=30, drop=0)
    spec = PastValuesSpec("time", ["x"], [1], [3], "site")
    add_past_values(frame, spec)
    longer, added = add_next_rows(frame, spec)
    assert added == 2
    out, _ = add_past_values(longer, PastValuesSpec.from_dict(spec.to_dict()))
    for site in ("A", "B"):
        own = frame[frame["site"] == site].sort_values("time")
        new_row = out[(out["site"] == site)].iloc[-1]
        assert pd.to_datetime(new_row["time"]) == pd.to_datetime(own["time"].iloc[-1]) + pd.Timedelta(days=1)
        assert new_row["x [1 d before]"] == own["x"].iloc[-1]
        assert new_row["x [mean of 3 d to 1 d before]"] == pytest.approx(own["x"].iloc[-3:].mean())


# --- the routes -------------------------------------------------------------------


def _series(n=400, sites=("A", "B"), seed=0, walk=False):
    """Daily readings. y follows its own value of the day before and x of the day before."""
    rng = np.random.default_rng(seed)
    rows = []
    for site in sites:
        x = rng.normal(size=n)
        y = np.zeros(n)
        for i in range(1, n):
            if walk:
                y[i] = y[i - 1] + rng.normal(scale=1.0)
            else:
                y[i] = 0.5 * y[i - 1] + 2.0 * x[i - 1] + rng.normal(scale=0.2)
        for i, stamp in enumerate(pd.date_range("2023-01-01", periods=n, freq="D")):
            rows.append((site, stamp.strftime("%Y-%m-%d"), x[i], y[i]))
    return pd.DataFrame(rows, columns=["site", "date", "x", "y"])


def _upload(client, frame, name="x.csv"):
    data = {"file": (io.BytesIO(frame.to_csv(index=False).encode()), name)}
    return client.post("/upload", data=data, content_type="multipart/form-data")


def _train(client, columns, features, target, model="Linear", **kw):
    indicators = [columns.index(c) for c in features]
    predictors = [columns.index(target)]
    r = client.post(
        "/preprocess",
        json={"indicators": indicators, "predictors": predictors, "stratify": 0, "outputType": "Regressor"},
    )
    assert r.status_code == 200, r.get_json()
    payload = dict(
        hyperparameters={},
        nonreq=False,
        scaler="standard",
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
        units="",
    )
    payload.update(kw)
    r = client.post("/process", json=payload)
    assert r.status_code in (200, 202), r.get_json()
    sid = r.get_json()["session_id"]
    for _ in range(2400):
        res = get_result(sid)
        if res is not None:
            assert "error" not in res, res
            return res
        time.sleep(0.25)
    raise AssertionError("the run did not finish")


def _codes(res):
    return {f["code"] for f in res["data_checks"]["warnings"]}


PAST = {"timeColumn": "date", "siteColumn": "site", "columns": ["x", "y"], "stepsBack": "1, 2", "meanOver": "7"}
PAST_FEATURES = ["x [1 d before]", "x [2 d before]", "y [1 d before]", "y [2 d before]"]


def test_the_route_adds_the_columns_and_a_second_request_replaces_them(client):
    frame = _series(n=60)
    assert _upload(client, frame).status_code == 200
    body = client.post("/past-values", json=PAST).get_json()
    assert body["numcols"] == 4 + 6 and body["rows"] == len(frame)
    assert "predicts 1 d ahead" in body["past_values_note"] and "2 sites" in body["past_values_note"]
    body = client.post("/past-values", json={**PAST, "stepsBack": "7", "meanOver": ""}).get_json()
    assert body["columns"][4:] == ["x [7 d before]", "y [7 d before]"]
    assert "predicts 7 d ahead" in body["past_values_note"]
    body = client.post("/past-values", json={"remove": True}).get_json()
    assert body["columns"] == list(frame.columns) and body["past_values"] is None


def test_the_route_refuses_a_request_with_a_reason(client):
    assert client.post("/past-values", json=PAST).status_code == 400
    assert _upload(client, _series(n=30)).status_code == 200
    r = client.post("/past-values", json={**PAST, "siteColumn": ""})
    assert r.status_code == 400 and "select the site column" in r.get_json()["error"]
    r = client.post("/past-values", json={**PAST, "stepsBack": "0"})
    assert r.status_code == 400 and "1 or more" in r.get_json()["error"]
    r = client.post("/past-values", json={**PAST, "columns": ["nope"]})
    assert r.status_code == 400 and "no column 'nope'" in r.get_json()["error"]


def test_a_new_upload_starts_without_past_value_columns(client):
    assert _upload(client, _series(n=30)).status_code == 200
    assert client.post("/past-values", json=PAST).status_code == 200
    assert _upload(client, _series(n=30)).status_code == 200
    body = client.post("/past-values", json=PAST).get_json()
    assert body["numcols"] == 10


def test_a_time_split_run_reports_the_score_of_repeating_the_last_value(client):
    frame = _series()
    assert _upload(client, frame).status_code == 200
    columns = client.post("/past-values", json=PAST).get_json()["columns"]
    res = _train(client, columns, PAST_FEATURES, "y", splitMethod="time", splitColumn="date")
    last = res["last_value"]
    assert last["model_beats_last_value"] and last["model_rmse"] < 0.3 < last["last_value_rmse"]
    assert res["baseline"]["last_value"] == last
    assert "past_values_split_not_by_time" not in _codes(res)
    assert "past_values_same_time_features" not in _codes(res)
    # The first 2 days of each site have no reading 2 days before.
    assert "past_values_rows_removed" in _codes(res)
    assert res["train_n"] + res["test_n"] == len(frame) - 4
    assert "predicts 1 d ahead" in res["past_values_note"]


def test_a_random_walk_model_does_not_score_higher_than_repeating_the_last_value(client):
    """Negative control: the best forecast of a random walk is its last value."""
    frame = _series(walk=True, seed=7)
    assert _upload(client, frame).status_code == 200
    columns = client.post("/past-values", json=PAST).get_json()["columns"]
    res = _train(client, columns, PAST_FEATURES, "y", splitMethod="time", splitColumn="date")
    last = res["last_value"]
    # R² is high for both, which is why the report states the error of the last value.
    assert last["model_r2"] > 0.8 and last["last_value_r2"] > 0.8
    assert last["rmse_change_percent"] < 3


def test_a_random_split_and_a_same_time_feature_each_get_a_warning(client):
    assert _upload(client, _series()).status_code == 200
    columns = client.post("/past-values", json=PAST).get_json()["columns"]
    res = _train(client, columns, [*PAST_FEATURES, "x"], "y")
    assert {"past_values_split_not_by_time", "past_values_same_time_features"} <= _codes(res)
    same_time = [f for f in res["data_checks"]["warnings"] if f["code"] == "past_values_same_time_features"][0]
    assert same_time["columns"] == ["x"]


def test_a_run_without_past_value_features_has_no_past_value_output(client):
    assert _upload(client, _series(n=120)).status_code == 200
    columns = client.post("/past-values", json=PAST).get_json()["columns"]
    res = _train(client, columns, ["x"], "y")
    assert res["last_value"] is None and res["past_values_note"] is None
    assert not {c for c in _codes(res) if c.startswith("past_values")}


def test_prediction_makes_the_columns_from_the_file_and_adds_the_next_time(client):
    frame = _series()
    assert _upload(client, frame).status_code == 200
    columns = client.post("/past-values", json=PAST).get_json()["columns"]
    _train(client, columns, PAST_FEATURES, "y", splitMethod="time", splitColumn="date")
    # Ten days of readings of one site, without past-value columns.
    recent = frame[frame["site"] == "A"].tail(10)
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(recent.to_csv(index=False).encode()), "recent.csv")},
        content_type="multipart/form-data",
    )
    body = r.get_json()
    assert r.status_code == 200, body
    note = body["past_values_note"]
    assert "1 row was added for the time 1 d after the last reading" in note
    assert "2 rows have no prediction" in note
    name = body["results"].rsplit("/", 1)[-1].split("?")[0]
    scored = pd.read_csv(io.BytesIO(client.get(f"/download/{name}").data))
    assert len(scored) == 10 - 2 + 1
    forecast = scored.iloc[-1]
    assert pd.to_datetime(forecast["date"]) == pd.to_datetime(recent["date"].iloc[-1]) + pd.Timedelta(days=1)
    assert forecast["y [1 d before]"] == pytest.approx(recent["y"].iloc[-1])
    # y follows 0.5 * y of the day before + 2 * x of the day before.
    expected = 0.5 * recent["y"].iloc[-1] + 2.0 * recent["x"].iloc[-1]
    assert forecast["Predicted_y"] == pytest.approx(expected, abs=0.2)


def test_prediction_names_the_columns_a_file_lacks(client):
    frame = _series(n=120)
    assert _upload(client, frame).status_code == 200
    columns = client.post("/past-values", json=PAST).get_json()["columns"]
    _train(client, columns, PAST_FEATURES, "y", splitMethod="time", splitColumn="date")
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(frame[["site", "x", "y"]].to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400 and "['date']" in r.get_json()["error"]
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(frame.head(1).to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400 and "earlier readings" in r.get_json()["error"]


def test_a_same_time_feature_stops_the_added_row(client):
    frame = _series(n=200)
    config = {
        "spec": PastValuesSpec("date", ["y"], [1], [], "site", step=86400.0, time_kind="datetime").to_dict(),
        "new_columns": ["y [1 d before]"],
    }
    out, note = prepare_prediction_table(frame, config, ["y [1 d before]", "x"])
    assert len(out) == len(frame) - 2 and "added" not in note
    out, note = prepare_prediction_table(frame, config, ["y [1 d before]", "site"])
    assert len(out) == len(frame) - 2 + 2 and "2 rows were added" in note


def _predict(client, frame):
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(frame.to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    body = r.get_json()
    assert r.status_code == 200, body
    name = body["results"].rsplit("/", 1)[-1].split("?")[0]
    return body, pd.read_csv(io.BytesIO(client.get(f"/download/{name}").data))


def test_the_zero_setting_of_the_run_reaches_the_past_value_columns_of_a_prediction(client):
    # Audit of f209ac7, finding 1. Zeros of the feature columns are replaced with the
    # mean in training. A prediction of the same file must give the test rows the
    # predictions of the run, so the same replacement has to reach the made columns.
    rng = np.random.default_rng(1)
    frame = _series()
    frame["x"] = np.where(rng.random(len(frame)) < 0.2, 0.0, frame["x"] + 10)
    assert _upload(client, frame).status_code == 200
    columns = client.post("/past-values", json={**PAST, "meanOver": ""}).get_json()["columns"]
    res = _train(
        client,
        columns,
        PAST_FEATURES,
        "y",
        dropZero="indicator",
        zeroHandle="mean",
        splitMethod="time",
        splitColumn="date",
        sigfig=6,
    )
    test_rows = pd.read_csv(io.BytesIO(client.get("/download/test_row_predictions.csv").data))
    _body, scored = _predict(client, frame)
    where = frame[["site", "date"]].copy()
    where["File row"] = np.arange(len(frame)) + 2
    both = test_rows[["File row", "Measured y", "Predicted y"]].merge(where, on="File row")
    both = both.merge(scored[["site", "date", "Predicted_y"]], on=["site", "date"])
    assert len(both) == len(test_rows) > 100
    assert np.allclose(both["Predicted y"], both["Predicted_y"], atol=1e-6)
    rmse = float(np.sqrt(((both["Measured y"] - both["Predicted_y"]) ** 2).mean()))
    assert rmse == pytest.approx(float(res["valrmse"]), rel=1e-4)


def _table_of(client):
    import routes.past_values as route

    cookie = client.get_cookie("digiterra_session").value
    with app.test_request_context(headers={"Cookie": "digiterra_session=" + cookie}):
        return route.get_session_storage()["data"].copy()


def test_past_value_columns_follow_a_change_of_the_detection_limit_rule(client):
    # Audit of f209ac7, finding 2. x has cells such as "<2.0". The past value of x
    # must be the value that x has under the rule in use.
    frame = _series(n=150)
    frame["x"] = (frame["x"] + 4).round(2).astype(str)
    frame.loc[::9, "x"] = "<2.0"
    assert _upload(client, frame).status_code == 200

    def rule(name):
        body = {"indicators": [2], "predictors": [3], "stratify": 0, "outputType": "Regressor"}
        return client.post("/preprocess", json={**body, "detectionLimitRule": name})

    assert rule("half").status_code == 200
    r = client.post("/past-values", json={**PAST, "meanOver": "", "stepsBack": "1"})
    assert r.status_code == 200, r.get_json()
    columns = r.get_json()["columns"]
    assert rule("zero").status_code == 200
    table = _table_of(client)
    assert list(table.columns) == columns
    for _site, rows in table.groupby("site"):
        rows = rows.sort_values("date")
        assert (rows["x"] == 0).sum() > 5
        assert np.allclose(rows["x [1 d before]"].to_numpy()[1:], rows["x"].to_numpy(dtype=float)[:-1])


def test_a_shared_model_with_past_values_lists_the_columns_of_the_file(client):
    # Audit of f209ac7, finding 9. The file needs the time, site and source columns.
    from python_scripts.preprocessing.past_values import prediction_file_columns
    from python_scripts.reporting.bundle import model_summary

    frame = _series(n=150)
    assert _upload(client, frame).status_code == 200
    columns = client.post("/past-values", json=PAST).get_json()["columns"]
    _train(client, columns, PAST_FEATURES, "y", splitMethod="time", splitColumn="date")
    header = client.get("/model-template.csv").data.decode("utf-8-sig").strip()
    assert header == "site,date,x,y"
    cookie = client.get_cookie("digiterra_session").value
    import routes.past_values as route

    with app.test_request_context(headers={"Cookie": "digiterra_session=" + cookie}):
        config = dict(route.get_session_storage()["inference_config"])
    manifest = {
        "model": {"features": PAST_FEATURES},
        "preprocessing": {"inference_config": config},
    }
    summary = model_summary(manifest)
    assert summary["file_columns"] == ["site", "date", "x", "y"]
    assert [i["name"] for i in summary["inputs"]] == PAST_FEATURES
    # A model without past-value features keeps the list of its features.
    assert prediction_file_columns(None, ["x"]) is None
    assert prediction_file_columns(config["past_values"], ["x"]) is None
    assert prediction_file_columns(config["past_values"], ["x [1 d before]", "w"]) == ["site", "date", "x", "y", "w"]


def test_a_forecast_of_several_steps_leaves_a_gap_before_the_test_rows(client):
    # Audit of f209ac7, finding 15. With 7 d ahead, the first test forecast is made 7 d
    # before the first test row. A training row of the 6 d between was not yet measured.
    frame = _series(n=200)
    assert _upload(client, frame).status_code == 200
    past = {**PAST, "stepsBack": "7, 8", "meanOver": ""}
    columns = client.post("/past-values", json=past).get_json()["columns"]
    features = ["x [7 d before]", "x [8 d before]", "y [7 d before]", "y [8 d before]"]
    far = _train(client, columns, features, "y", splitMethod="time", splitColumn="date")
    # 77 of the 384 rows are test rows, so the first test day has one site in the test
    # rows. The 6 d before that day (12 rows) and the other site of that day are left out.
    assert "13 training rows just before the test rows were left out" in far["split_note"]
    assert "forecasts 7 d ahead" in far["split_note"]
    rows = 2 * (200 - 8)
    assert int(far["train_n"]) == rows - 77 - 13
    # One step ahead with 99 test rows: the other site of the first test day was not yet measured.
    client.post("/past-values", json=PAST)
    columns = client.post("/past-values", json={**PAST, "meanOver": ""}).get_json()["columns"]
    near = _train(client, columns, PAST_FEATURES, "y", splitMethod="time", splitColumn="date", testSize="0.25")
    assert "1 training row just before the test rows was left out" in near["split_note"]
    assert "forecasts 1 d ahead" in near["split_note"]
    # With one site no training row has the time of a test row.
    assert _upload(client, frame[frame["site"] == "A"]).status_code == 200
    columns = client.post("/past-values", json={**PAST, "meanOver": ""}).get_json()["columns"]
    alone = _train(client, columns, PAST_FEATURES, "y", splitMethod="time", splitColumn="date")
    assert "left out" not in alone["split_note"]


def test_the_gap_of_the_time_split_removes_only_rows_inside_the_forecast_distance():
    from python_scripts.preprocessing.splitting import SplitPlan, split_indices

    days = pd.date_range("2024-01-01", periods=100, freq="D")
    table = pd.DataFrame({"date": np.tile(days, 2), "site": np.repeat(["A", "B"], 100), "v": 1.0})
    plan = SplitPlan(method="time", column="date", gap=(7 - 0.5) * 86400.0, gap_text="7 d")
    train, test = split_indices(table, 0.2, 0, plan=plan)
    first_test = table.loc[test, "date"].min()
    assert table.loc[train, "date"].max() == first_test - pd.Timedelta(days=7)
    assert len(train) == 200 - 40 - 12 and len(test) == 40
    plain = SplitPlan(method="time", column="date")
    train, _test = split_indices(table, 0.2, 0, plan=plain)
    assert len(train) == 160


def _zone_table(stamps):
    days = pd.date_range("2024-01-01", periods=30, freq="D")
    rows = [{"time": day.strftime("%Y-%m-%d") + stamps[i % len(stamps)], "v": float(i)} for i, day in enumerate(days)]
    return pd.DataFrame(rows)


def test_times_with_and_without_a_zone_stop_the_request():
    # Windows tests of 8fad678, M3. Daily readings written with Z, +05:00, no zone and -08:00
    # gave a step of 19 h and no message.
    table = _zone_table(["T06:00:00Z", "T06:00:00+05:00", " 06:00:00", "T06:00:00-08:00"])
    with pytest.raises(ValueError) as stop:
        add_past_values(table, PastValuesSpec("time", ["v"], [1], []))
    message = str(stop.value)
    assert "times with a time zone (+05:00, -08:00, Z) and times with no time zone" in message


def test_several_zones_are_named_and_one_zone_is_not():
    from python_scripts.preprocessing.past_values import time_zones

    table = _zone_table(["T06:00:00Z", "T06:00:00+05:00"])
    _out, summary = add_past_values(table, PastValuesSpec("time", ["v"], [1], []))
    assert "state 2 offsets from UTC (+05:00, Z)" in summary["note"]
    for stamps in ([" 06:00:00"], ["T06:00:00-05:00"], [""], ["T06:00Z", "T06:00:00+00:00"]):
        _out, summary = add_past_values(_zone_table(stamps), PastValuesSpec("time", ["v"], [1], []))
        assert summary["time_zone_note"] is None and "offsets from UTC" not in summary["note"], stamps
        assert summary["step_text"] == "1 d"
    # A date that ends in a day number has no zone.
    assert time_zones(pd.Series(["06:00 2024-01-05", "2024-01-05", "1/5/2024 6:00"])) == ["none"]
    assert time_zones(pd.Series([1.0, 2.0])) == []


def test_a_time_step_with_a_unit_is_read(client):
    # Windows tests of 8fad678, L4. "1D" gave "could not convert string to float".
    from python_scripts.preprocessing.past_values import parse_time_step

    assert parse_time_step("1D") == (86400.0, True)
    assert parse_time_step("15 min") == (900.0, True)
    assert parse_time_step("2 hours") == (7200.0, True)
    assert parse_time_step("900") == (900.0, False) and parse_time_step(900) == (900.0, False)
    assert parse_time_step("") == (None, False)
    frame = _series(n=60)
    assert _upload(client, frame).status_code == 200
    body = client.post("/past-values", json={**PAST, "timeStep": "1D"}).get_json()
    assert "predicts 1 d ahead" in body["past_values_note"]
    r = client.post("/past-values", json={**PAST, "timeStep": "one day"})
    assert r.status_code == 400 and "was not understood" in r.get_json()["error"]
    assert "could not convert" not in r.get_json()["error"]
    frame["date"] = np.tile(np.arange(60), 2)
    assert _upload(client, frame).status_code == 200
    r = client.post("/past-values", json={**PAST, "timeStep": "1D"})
    assert r.status_code == 400 and "holds numbers" in r.get_json()["error"]


DAY_FIRST = {
    "31/01/2024": "%d/%m/%Y",
    "31.01.2024": "%d.%m.%Y",
    "31/01/24": "%d/%m/%y",
    "31-01-2024 06:00": "%d-%m-%Y 06:00",
}


@pytest.mark.parametrize("shown", list(DAY_FIRST))
def test_dates_with_the_day_first_are_read_in_one_order(shown):
    # Ubuntu tests of 2e1f31b. Each cell was read alone, so 13/01 was 13 January and
    # 12/01 was 1 December: 205 of 359 past values were right and 22 came from a later day.
    days = pd.date_range("2024-01-01", periods=360, freq="D")
    y = np.cumsum(np.random.default_rng(0).normal(size=360))
    table = pd.DataFrame({"date": days.strftime(DAY_FIRST[shown]), "y": y})
    out, summary = add_past_values(table, PastValuesSpec("date", ["y"], [1]))
    got = out.iloc[:, -1].to_numpy()
    assert np.isnan(got[0]) and np.array_equal(got[1:], y[:-1])
    assert summary["step_text"] == "1 d" and summary["gaps"] == 0
    assert "can be read with the day first" not in summary["note"]
    keys, kind = time_keys(table["date"], "date")
    assert kind == "datetime" and (np.diff(keys) == 86400).all()


def test_dates_that_do_not_settle_the_order_are_read_one_way_and_the_note_says_so():
    from python_scripts.preprocessing.dates import read_dates

    # The first of each month, written 01/02/2024. Nothing shows which number is the day.
    months = pd.Series(["01/01/2024", "01/02/2024", "01/03/2024", "01/04/2024"])
    read, note, _order = read_dates(months, "date")
    assert list(read.dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]
    assert "'01/01/2024', can be read with the day first or with the month first" in note
    assert "read them as month, day, year" in note
    _out, summary = add_past_values(
        pd.DataFrame({"date": months, "y": [1.0, 2, 3, 4]}), PastValuesSpec("date", ["y"], [1])
    )
    assert "read them as month, day, year" in summary["note"]
    # A dot is the day-first way of writing, and the note still states the reading.
    read, note, _order = read_dates(pd.Series(["01.02.2024", "01.03.2024"]), "date")
    assert list(read.dt.strftime("%Y-%m-%d")) == ["2024-02-01", "2024-03-01"] and "day, month, year" in note
    # Year-first dates need no note, and a month-first column is read month first.
    assert read_dates(pd.Series(["2024-02-01", "2024-03-01T06:00:00Z"]), "date")[1] == ""
    read, note, _order = read_dates(pd.Series(["01/31/2024", "02/01/2024"]), "date")
    assert list(read.dt.strftime("%Y-%m-%d")) == ["2024-01-31", "2024-02-01"] and note == ""
    # A year-first cell beside day-first cells keeps its one reading.
    read, _, _order = read_dates(pd.Series(["30/01/2024", "31/01/2024", "2024-02-01"]), "date")
    assert list(read.dt.strftime("%Y-%m-%d")) == ["2024-01-30", "2024-01-31", "2024-02-01"]
    with pytest.raises(ValueError) as stop:
        read_dates(pd.Series(["31/01/2024", "01/31/2024"]), "date")
    assert "the day first, such as '31/01/2024', and dates with the month first, such as '01/31/2024'" in str(
        stop.value
    )


def test_the_time_split_reads_day_first_dates_in_one_order():
    from python_scripts.preprocessing.splitting import SplitPlan, split_indices

    days = pd.date_range("2024-01-01", periods=360, freq="D")
    for fmt in ("%d/%m/%Y", "%d/%m/%y", "%d.%m.%Y"):
        table = pd.DataFrame({"date": days.strftime(fmt), "v": 1.0}).sample(frac=1.0, random_state=1)
        plan = SplitPlan(method="time", column="date")
        train, test = split_indices(table, 0.2, 0, plan=plan)
        assert sorted(test) == list(range(288, 360)) and sorted(train) == list(range(288))
        assert "can be read" not in plan.note
    table = pd.DataFrame({"date": ["01/02/2024", "01/03/2024", "01/04/2024", "01/05/2024", "01/06/2024"], "v": 1.0})
    plan = SplitPlan(method="time", column="date")
    split_indices(table, 0.2, 0, plan=plan)
    assert "read them as month, day, year" in plan.note


def test_the_next_row_of_a_prediction_follows_a_day_first_file():
    days = pd.date_range("2024-01-01", periods=40, freq="D")
    table = pd.DataFrame({"date": days.strftime("%d/%m/%Y"), "y": np.arange(40.0)})
    _out, summary = add_past_values(table, PastValuesSpec("date", ["y"], [1]))
    config = {"spec": summary["spec"], "new_columns": summary["new_columns"]}
    out, note = prepare_prediction_table(table.tail(12), config, ["y [1 d before]"])
    assert "1 row was added" in note
    assert out["date"].iloc[-1] == "2024-02-10" and out["y [1 d before]"].iloc[-1] == 39.0


def test_the_next_row_has_a_time_of_day_only_when_the_file_has_one():
    days = pd.date_range("2024-01-01", periods=40, freq="D")
    for written, expected in (
        (days.strftime("%Y-%m-%d"), "2024-02-10"),
        (days.strftime("%Y-%m-%dT%H:%M:%S"), "2024-02-10T00:00:00"),
    ):
        table = pd.DataFrame({"date": written, "y": np.arange(40.0)})
        _out, summary = add_past_values(table, PastValuesSpec("date", ["y"], [1]))
        config = {"spec": summary["spec"], "new_columns": summary["new_columns"]}
        out, _note = prepare_prediction_table(table.tail(12), config, ["y [1 d before]"])
        assert out["date"].iloc[-1] == expected and out["y [1 d before]"].iloc[-1] == 39.0


def test_dates_written_as_one_number_are_dates():
    # Ubuntu tests. 20240131 was a number, so the step from 31 January to 1 February was 70.
    days = pd.date_range("2024-01-01", periods=90, freq="D")
    table = pd.DataFrame({"date": days.strftime("%Y%m%d").astype(int), "y": np.arange(90.0)})
    out, summary = add_past_values(table, PastValuesSpec("date", ["y"], [1]))
    assert summary["step_text"] == "1 d" and summary["gaps"] == 0 and summary["rows_incomplete"] == 1
    assert np.array_equal(out.iloc[1:, -1].to_numpy(), np.arange(89.0))
    config = {"spec": summary["spec"], "new_columns": summary["new_columns"]}
    more, note = prepare_prediction_table(table.tail(10), config, ["y [1 d before]"])
    assert "1 row was added" in note and more["date"].iloc[-1] == 20240331
    # A count of days or a year is still a number.
    keys, kind = time_keys(pd.Series([1, 2, 3, 5]), "t")
    assert kind == "number"
    keys, kind = time_keys(pd.Series([2019, 2020, 2021]), "t")
    assert kind == "number"


def test_past_value_settings_that_cannot_be_read_give_a_message(client):
    # Ubuntu tests: a model file whose record states nonsense for the past values gave a 500.
    import routes.past_values as route

    frame = _series(n=120)
    assert _upload(client, frame).status_code == 200
    columns = client.post("/past-values", json=PAST).get_json()["columns"]
    _train(client, columns, PAST_FEATURES, "y", splitMethod="time", splitColumn="date")
    cookie = client.get_cookie("digiterra_session").value
    for nonsense in (
        {"spec": "x", "new_columns": 5},
        {"spec": {"time_column": 3}},
        ["a"],
        {"new_columns": ["y [1 d before]"]},
    ):
        with app.test_request_context(headers={"Cookie": "digiterra_session=" + cookie}):
            route.get_session_storage()["inference_config"]["past_values"] = nonsense
        r = client.post(
            "/predict",
            data={"predictFile": (io.BytesIO(frame.to_csv(index=False).encode()), "new.csv")},
            content_type="multipart/form-data",
        )
        assert r.status_code == 400, (nonsense, r.get_json())
        assert "past-value" in r.get_json()["error"] or "past values" in r.get_json()["error"], r.get_json()


def test_offsets_are_counted_once_and_zone_names_stop_the_request():
    # Windows recheck, N4 and N6.
    from python_scripts.preprocessing.past_values import time_zones

    assert time_zones(pd.Series(["2024-01-03 06:00 +05", "2024-01-03 06:00 +0500"])) == ["+05:00"]
    assert time_zones(pd.Series(["2024-01-01T06:00+0530", "2024-01-02T06:00+05:30"])) == ["+05:30"]
    assert time_zones(pd.Series(["1/5/2024 6:00 PM", "1/6/2024 6:00 am"])) == ["none"]
    with pytest.raises(ValueError) as stop:
        add_past_values(_zone_table([" 06:00 EST", " 06:00 UTC", " 06:00 PST"]), PastValuesSpec("time", ["v"], [1], []))
    assert "written as letters (EST, PST)" in str(stop.value) and "no time zone" not in str(stop.value).split(".")[0]
    # A daylight-saving change is two offsets of one zone, and the note allows for it.
    _out, summary = add_past_values(
        _zone_table(["T06:00:00-05:00", "T06:00:00-04:00"]), PastValuesSpec("time", ["v"], [1], [])
    )
    assert "as two time zones or a daylight-saving change give" in summary["note"]


def test_a_request_that_leaves_no_complete_row_stops(client):
    # Windows recheck, N3 and N5. A time step of "1" on a date column is 1 second.
    frame = _series(n=60)
    assert _upload(client, frame).status_code == 200
    r = client.post("/past-values", json={**PAST, "timeStep": "1"})
    assert r.status_code == 400, r.get_json()
    message = r.get_json()["error"]
    assert "No row has an earlier reading for every new column with 1 s between readings" in message
    assert "Leave the time between readings empty" in message
    r = client.post("/past-values", json={**PAST, "timeStep": "1e400"})
    assert r.status_code == 400 and "too large" in r.get_json()["error"]
    r = client.post("/past-values", json={**PAST, "timeStep": "-1"})
    assert r.status_code == 400 and "above 0" in r.get_json()["error"]
    assert client.post("/past-values", json=PAST).status_code == 200


# --- The order of day and month stays with the model; a form that is not known stops ---


def _day_first_series(days=120):
    dates = pd.date_range("2024-01-01", periods=days)
    rng = np.random.default_rng(3)
    y = np.cumsum(rng.normal(size=days))
    return pd.DataFrame({"date": dates.strftime("%d/%m/%Y"), "y": y})


def test_a_prediction_file_is_read_in_the_date_order_of_the_training_table(client):
    frame = _day_first_series()
    assert _upload(client, frame).status_code == 200
    body = client.post(
        "/past-values", json={"timeColumn": "date", "columns": ["y"], "stepsBack": "1", "meanOver": ""}
    ).get_json()
    assert body["past_values"]["spec"]["date_order"] == "day_first"
    columns = body["columns"]
    _train(client, columns, [columns[-1]], "y", splitMethod="time", splitColumn="date")
    # 1 to 10 February 2025, day first. No cell of this file has a day above 12.
    new = pd.DataFrame(
        {"date": pd.date_range("2025-02-01", periods=10).strftime("%d/%m/%Y"), "y": np.arange(10) * 10.0}
    )
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(new.to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    out = r.get_json()
    assert r.status_code == 200, out
    assert "read with the day first, as in the training table" in out["past_values_note"]
    name = out["results"].rsplit("/", 1)[-1].split("?")[0]
    scored = pd.read_csv(io.BytesIO(client.get(f"/download/{name}").data))
    assert len(scored) == 10
    assert str(scored["date"].iloc[-1]).startswith("2025-02-11")
    assert scored[columns[-1]].tolist() == [float(v) for v in range(0, 100, 10)]
    # A file in the other order states so and stops.
    other = new.assign(date=pd.date_range("2025-02-13", periods=10).strftime("%m/%d/%Y"))
    r = client.post(
        "/predict",
        data={"predictFile": (io.BytesIO(other.to_csv(index=False).encode()), "new.csv")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400
    assert "trained on dates with the day first" in r.get_json()["error"]


def test_the_date_order_is_in_the_settings_a_model_file_keeps():
    from python_scripts.preprocessing.past_values import prepare_prediction_table

    frame = _day_first_series()
    spec = PastValuesSpec(time_column="date", columns=["y"], lags=[1])
    _made, summary = add_past_values(frame, spec)
    assert summary["spec"]["date_order"] == "day_first"
    config = {"spec": dict(summary["spec"]), "new_columns": summary["new_columns"]}
    again = PastValuesSpec.from_dict(config["spec"])
    assert again.date_order == "day_first"
    new = pd.DataFrame(
        {"date": pd.date_range("2025-02-01", periods=10).strftime("%d/%m/%Y"), "y": np.arange(10) * 10.0}
    )
    table, note = prepare_prediction_table(new, config, summary["new_columns"])
    assert str(table["date"].iloc[-1]).startswith("2025-02-11")
    assert table[summary["new_columns"][0]].iloc[-1] == 90.0
    assert "day first" in note
    # A model from before this setting reads the file by its own cells and says how it read them.
    config["spec"].pop("date_order")
    _table, note = prepare_prediction_table(new, config, summary["new_columns"])
    assert "can be read with the day first or with the month first" in note


def test_the_time_split_keeps_the_date_order_of_the_whole_table():
    from python_scripts.preprocessing.past_values import date_order
    from python_scripts.preprocessing.splitting import SplitPlan, _split_indices

    frame = _day_first_series(60)
    plan = SplitPlan(method="time", column="date")
    plan.date_order = date_order(frame["date"], "date")[1]
    assert plan.date_order == "day_first"
    # The rows of the run have days 1 to 12 alone, as after rows with blanks are removed.
    kept = frame[pd.to_datetime(frame["date"], format="%d/%m/%Y").dt.day <= 12].reset_index(drop=True)
    _train_index, test_index = _split_indices(kept[["y"]], 0.25, 1, plan=plan, source=kept)
    assert sorted(test_index) == list(range(len(kept) - 6, len(kept)))
    assert "day first or" not in plan.note


@pytest.mark.parametrize(
    "cell",
    [
        "14:00 31/01/2024",
        "Wed 31/01/2024",
        "Wed, 31.01.2024",
        "31 01 2024",
        "31 / 01 / 2024",
        "31/01-2024",
        "31 Jan 2024",
        "January 31, 2024 14:00",
        "31/01/2024 2:00 PM",
        "2024-01-31T14:00:00Z",
    ],
)
def test_each_date_form_is_read_in_one_way(cell):
    from python_scripts.preprocessing.dates import read_dates

    # A second cell that pandas reads month first when it reads one cell at a time.
    other = cell.replace("31", "05").replace("Jan", "Feb").replace("/01", "/02").replace(".01", ".02")
    other = other.replace(" 01 ", " 02 ").replace("-01-", "-02-")
    read = read_dates(pd.Series([cell, other]), "date")[0]
    assert read.iloc[0].strftime("%Y-%m-%d") == "2024-01-31"
    assert read.iloc[1].strftime("%Y-%m-%d") == "2024-02-05"


@pytest.mark.parametrize("cell", ["31|01|2024", "day 31 of 2024", "2024 week 5", "31/01", "Q1 2024", "2024-13-45"])
def test_a_date_form_that_is_not_known_stops(cell):
    from python_scripts.preprocessing.splitting import SplitPlan, _split_indices

    frame = pd.DataFrame({"date": ["2024-01-01", "2024-01-02", cell, "2024-01-04"], "y": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="does not read as a date"):
        time_keys(frame["date"], "date")
    with pytest.raises(ValueError, match="does not read as a date"):
        _split_indices(frame[["y"]], 0.25, 1, plan=SplitPlan(method="time", column="date"), source=frame)


def test_two_digit_years_and_numbers_that_look_like_dates():
    from python_scripts.preprocessing.dates import number_dates, read_dates

    # 31/01/24: the last number is one year, the first changes.
    days = pd.Series(pd.date_range("2024-01-01", periods=60).strftime("%d/%m/%y"))
    read, _note, order = read_dates(days, "date")
    assert order == "day_first" and read.iloc[30].strftime("%Y-%m-%d") == "2024-01-31"
    # 24/01/31: the last number changes each day and the first does not.
    with pytest.raises(ValueError, match="cannot tell which number is the year"):
        read_dates(pd.Series(pd.date_range("2024-01-01", periods=60).strftime("%y/%m/%d")), "date")
    # 31012024 does not follow the order of the dates.
    with pytest.raises(ValueError, match="look like dates with the year last"):
        number_dates(pd.Series(pd.date_range("2024-01-01", periods=60).strftime("%d%m%Y")).astype(int), "date")
    assert "look like dates without separators" in number_dates(pd.Series([240130, 240131, 240201]), "date")
    assert "look like dates without separators" in number_dates(pd.Series([202401, 202402, 202403]), "date")
    assert number_dates(pd.Series([1, 2, 3, 4]), "t") == ""
    assert number_dates(pd.Series([20240130, 20240131, 20240201]), "t") == ""
    assert number_dates(pd.Series([100000, 100500, 101000, 101500]), "t") == ""


def test_a_time_split_run_says_how_dates_without_a_settled_order_were_read(client):
    # The first of 24 months: no cell has a day above 12, so the order is a choice.
    months = pd.date_range("2022-01-01", periods=24, freq="MS")
    rng = np.random.default_rng(5)
    frame = pd.DataFrame({"date": months.strftime("%d/%m/%Y"), "x": rng.normal(size=24)})
    frame["y"] = 2.0 * frame["x"] + rng.normal(scale=0.1, size=24)
    assert _upload(client, frame).status_code == 200
    result = _train(client, list(frame.columns), ["x"], "y", splitMethod="time", splitColumn="date")
    assert "can be read with the day first or with the month first" in json.dumps(result, default=str)
    assert "DiGiTerra read them as month, day, year" in json.dumps(result, default=str)


def test_long_numbers_that_look_like_times_get_a_note_and_an_empty_prediction_names_the_dates():
    from python_scripts.preprocessing.dates import number_dates
    from python_scripts.preprocessing.past_values import prepare_prediction_table

    assert "look like dates without separators" in number_dates(
        pd.Series([202401311400, 202401311500, 202401311600]), "t"
    )
    frame = _day_first_series()
    _made, summary = add_past_values(frame, PastValuesSpec(time_column="date", columns=["y"], lags=[1]))
    config = {"spec": dict(summary["spec"]), "new_columns": summary["new_columns"]}
    # Year, day, month: every row is a month apart, so no row has the reading of the day before.
    new = pd.DataFrame({"date": [f"2025-{d:02d}-02" for d in range(1, 11)], "y": np.arange(10) * 10.0, "x": 1.0})
    with pytest.raises(ValueError, match="dates are written as in the training table"):
        prepare_prediction_table(new, config, [*summary["new_columns"], "x"])


def test_the_note_counts_the_forecast_rows_of_the_file_and_names_a_site_without_one():
    """A site that lacks a reading just before its last one gets no forecast row."""
    days = pd.date_range("2024-01-01", periods=30, freq="D").strftime("%Y-%m-%d")
    frame = pd.DataFrame(
        [(site, day, float(i)) for site in ("north", "south", "west") for i, day in enumerate(days)],
        columns=["site", "date", "y"],
    )
    frame = frame[~((frame["site"] == "west") & (frame["date"] == "2024-01-28"))]
    frame = frame.sample(frac=1, random_state=3).reset_index(drop=True)
    _out, summary = add_past_values(frame, PastValuesSpec("date", ["y"], [1, 2, 3], [7], "site"))
    made = summary["new_columns"]
    config = {"spec": summary["spec"], "new_columns": made}
    out, note = prepare_prediction_table(frame, config, [*made, "site"])
    forecast = out[out["date"] == "2024-01-31"]
    assert sorted(forecast["site"]) == ["north", "south"]
    assert "2 rows were added for the time 1 d after the last reading, one for each site with a forecast" in note
    assert "No forecast for site west, because an earlier reading that the model needs is not in the file." in note
    assert "3 rows were added" not in note

    # With every reading in the file, each site has its row and no site is named.
    whole = pd.DataFrame(
        [(site, day, float(i)) for site in ("north", "south", "west") for i, day in enumerate(days)],
        columns=["site", "date", "y"],
    )
    out, note = prepare_prediction_table(whole, config, [*made, "site"])
    assert "3 rows were added for the time 1 d after the last reading for each site" in note
    assert "No forecast" not in note and (out["date"] == "2024-01-31").sum() == 3

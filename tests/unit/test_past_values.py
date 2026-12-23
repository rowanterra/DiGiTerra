"""Tests for past-value columns (forecasting from earlier readings).

The tests of the module check each new column against a row-by-row calculation, and
check that no reading of the row's own time, of a later time or of another site
changes a new column. The route tests train a model, compare it with repeating the
last value, and predict a time the file does not have.
"""

import io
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
    with pytest.raises(ValueError, match="neither as a date nor as a number"):
        add_past_values(frame.assign(time="soon"), PastValuesSpec("time", ["x"], [1], site_column="site"))
    with pytest.raises(ValueError, match="blank cells"):
        add_past_values(frame.assign(time=[None, *frame["time"][1:]]), PastValuesSpec("time", ["x"], [1]))
    with pytest.raises(ValueError, match="limit is 200"):
        PastValuesSpec("time", ["x", "z"], list(range(1, 102)))


def test_dates_written_in_two_ways_are_read():
    frame = pd.DataFrame({"time": ["2024-01-01", "2024-01-02T00:00:00+00:00", "2024-01-03 00:00"], "x": [1.0, 2, 3]})
    out, _ = add_past_values(frame, PastValuesSpec("time", ["x"], [1]))
    np.testing.assert_array_equal(out["x [1 d before]"], [np.nan, 1, 2])


def test_last_value_score_compares_the_model_with_repeating_the_last_value():
    measured = pd.Series([1.0, 2.0, 3.0, 4.0], index=[10, 11, 12, 13])
    last = pd.Series([0.0, 1.0, 2.0, 3.0, 99.0], index=[10, 11, 12, 13, 14])
    good = last_value_score(measured, measured + 0.1, last)
    assert good["last_value_rmse"] == pytest.approx(1.0) and good["model_rmse"] == pytest.approx(0.1)
    assert good["model_beats_last_value"] and good["rmse_change_percent"] == pytest.approx(90)
    poor = last_value_score(measured, measured + 2.0, last)
    assert not poor["model_beats_last_value"] and "does not forecast better" in poor["sentence"]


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
    for _ in range(480):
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

"""E9: one-at-a-time test of past-value columns (forecast from earlier readings).

Purpose: check that each past-value setting changes the new columns as its help text states,
and that no reading of the same time, a later time or another site reaches them.
Input: a table made here from numpy seed 20261223.
Test: each case changes one item of the base case, and the new columns, the scores and
the forecast row are compared with the expected responses. Output: cases/, design.csv, values.csv,
env.json, NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e7_past_values.py --out <folder>
"""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app import app  # noqa: E402
from python_scripts.preprocessing.progress_tracker import get_result  # noqa: E402
from tests.unit.test_features_2026_12_19 import _request, _upload  # noqa: E402

SEED = 20261223
DAYS = 300
TRAIN_DAYS = 240  # the first 80% of the days; the time-ordered split tests on the rest


def now():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def base_frame():
    rng = np.random.default_rng(SEED)
    rows = []
    for site in ("A", "B"):
        x = rng.normal(size=DAYS)
        e = rng.normal(size=DAYS)
        y = np.zeros(DAYS)
        for i in range(1, DAYS):
            y[i] = 0.5 * y[i - 1] + 2.0 * x[i - 1] + 0.2 * e[i]
        for i, stamp in enumerate(pd.date_range("2024-01-01", periods=DAYS, freq="D")):
            rows.append((site, stamp.strftime("%Y-%m-%d"), i, round(x[i], 6), round(y[i], 6)))
    return pd.DataFrame(rows, columns=["site", "date", "day", "x", "y"])


def table_hash(frame, columns, mask):
    """A hash of the given columns in the rows of mask, in site and day order."""
    part = frame.loc[mask].sort_values(["site", "day"])
    text = part[columns].round(9).to_csv(index=False, header=False, na_rep="blank")
    return hashlib.md5(text.encode()).hexdigest()


def run_case(case, folder):
    """Send one case through the routes. Returns the recorded values."""
    frame = case["frame"]
    file_frame = frame.drop(columns=case.get("hide", ["day"]))
    past = case["past"]
    v = {"error": "", "new_columns": [], "codes": []}
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        assert _upload(client, file_frame).status_code == 200
        (folder / "past_values_request.json").write_text(json.dumps(past, indent=1))
        r = client.post("/past-values", json=past)
        body = r.get_json()
        (folder / "past_values_response.json").write_text(json.dumps(body, indent=1, default=str))
        if r.status_code != 200:
            v["error"] = body.get("error", "")
            return v
        summary = body["past_values"]
        new = summary["new_columns"]
        v["new_columns"] = new
        v["rows_incomplete"] = summary["rows_incomplete"]
        v["gaps"] = summary["gaps"]
        v["horizon"] = summary["horizon_text"]
        # The table of the session, read through the module that the route calls.
        from python_scripts.preprocessing.past_values import PastValuesSpec, add_past_values

        made, _ = add_past_values(file_frame, PastValuesSpec.from_dict(summary["spec"]))
        made["day"] = frame["day"].to_numpy()
        made[["site", "day", *new]].to_csv(folder / "table_new_columns.csv", index=False)
        v["train_period_hash"] = table_hash(made, new, made["day"] < TRAIN_DAYS)
        v["site_a_train_hash"] = table_hash(made, new, (made["day"] < TRAIN_DAYS) & (made["site"] == "A"))
        after_gap = made[(made["site"] == "A") & (made["day"] == 170)]
        v["site_a_day_170"] = None if after_gap.empty else [None if pd.isna(x) else x for x in after_gap[new].iloc[0]]

        columns = body["columns"]
        features = case["features"](new)
        indicators = [columns.index(c) for c in features]
        predictors = [columns.index("y")]
        r = client.post(
            "/preprocess",
            json={"indicators": indicators, "predictors": predictors, "stratify": 0, "outputType": "Regressor"},
        )
        assert r.status_code == 200, r.get_json()
        request = _request(indicators, predictors, "Linear", seedValue=33, units="", **{"sigfig": 6, **case["kw"]})
        (folder / "request.json").write_text(json.dumps(request, indent=1, default=str))
        r = client.post("/process", json=request)
        assert r.status_code in (200, 202), r.get_json()
        run_id = r.get_json()["session_id"]
        result = None
        for _ in range(2400):
            result = get_result(run_id)
            if result is not None:
                break
            time.sleep(0.25)
        (folder / "result.json").write_text(json.dumps(result, indent=1, default=str))
        if result.get("error"):
            v["error"] = result["error"]
            return v
        last = result.get("last_value") or {}
        checks = result.get("data_checks") or {}
        findings = list(checks.get("blocking") or []) + list(checks.get("warnings") or [])
        v.update(
            features=features,
            train_n=result.get("train_n"),
            test_n=result.get("test_n"),
            train_r2=result.get("trainscore"),
            test_r2=result.get("valscore"),
            model_rmse=last.get("model_rmse"),
            last_value_rmse=last.get("last_value_rmse"),
            beats_last_value=last.get("model_beats_last_value"),
            codes=sorted(f["code"] for f in findings if f["code"].startswith("past_values")),
            same_time_columns=next(
                (f["columns"] for f in findings if f["code"] == "past_values_same_time_features"), []
            ),
            split_note=result.get("split_note"),
        )
        recent = case["predict"]
        recent.to_csv(folder / "predict_input.csv", index=False)
        r = client.post(
            "/predict",
            data={"predictFile": (io.BytesIO(recent.to_csv(index=False).encode()), "recent.csv")},
            content_type="multipart/form-data",
        )
        body = r.get_json()
        (folder / "predict_response.json").write_text(json.dumps(body, indent=1, default=str))
        if r.status_code != 200:
            v["predict_error"] = body.get("error", "")
            return v
        name = body["results"].rsplit("/", 1)[-1].split("?")[0]
        raw = client.get(f"/download/{name}").data
        (folder / "predictions.csv").write_bytes(raw)
        scored = pd.read_csv(io.BytesIO(raw))
        forecast = scored.iloc[-1]
        time_name = "date" if "date" in scored.columns else "day"
        v["forecast_time"] = str(forecast[time_name])
        v["forecast_value"] = float(forecast["Predicted_y"])
        last_name = next((c for c in new if c.startswith("y [") and "mean" not in c), None)
        v["forecast_last_y"] = float(forecast[last_name]) if last_name in scored.columns else None
        v["predict_note"] = body.get("past_values_note")
    return v


def cases():
    base = base_frame()
    past = {"timeColumn": "date", "siteColumn": "site", "columns": ["x", "y"], "stepsBack": "1", "meanOver": ""}
    split = {"splitMethod": "time", "splitColumn": "date"}
    recent = base[base["site"] == "A"].tail(10).drop(columns="day")

    def singles(new):
        return [c for c in new if "mean" not in c]

    b = dict(frame=base, past=past, features=singles, kw=split, predict=recent, change="none")
    out = {"c000_base_a": b, "c001_base_b": b}
    out["c010_steps_2"] = {**b, "past": {**past, "stepsBack": "2"}, "change": "steps back 2"}
    out["c011_steps_1_2"] = {**b, "past": {**past, "stepsBack": "1, 2"}, "change": "steps back 1, 2"}
    out["c020_mean_7"] = {**b, "past": {**past, "meanOver": "7"}, "change": "mean over 7"}
    out["c021_mean_7_feature"] = {
        **b,
        "past": {**past, "meanOver": "7"},
        "features": lambda new: [c for c in new if "mean" in c],
        "change": "mean over 7, and the mean columns are the features",
    }
    out["c030_no_site"] = {**b, "past": {**past, "siteColumn": ""}, "change": "site column blank"}
    out["c040_time_number"] = {
        **b,
        "hide": ["date"],
        "past": {**past, "timeColumn": "day"},
        "kw": {"splitMethod": "time", "splitColumn": "day"},
        "predict": base[base["site"] == "A"].tail(10).drop(columns="date"),
        "change": "time column is the day number",
    }
    out["c050_rows_shuffled"] = {
        **b,
        "frame": base.sample(frac=1, random_state=SEED).reset_index(drop=True),
        "change": "rows of the file in a random order",
    }
    gap = base[~((base["site"] == "A") & base["day"].between(150, 169))].reset_index(drop=True)
    out["c060_gap"] = {**b, "frame": gap, "change": "days 150 to 169 of site A removed"}
    out["c070_random_split"] = {**b, "kw": {}, "change": "random split"}
    out["c080_same_time"] = {**b, "features": lambda new: [*singles(new), "x"], "change": "feature x added"}
    later = base.copy()
    later.loc[later["day"] >= TRAIN_DAYS, ["x", "y"]] *= 1.10
    out["c090_later_changed"] = {**b, "frame": later, "change": "x and y of days 240 to 299 times 1.10"}
    early = base.copy()
    early.loc[(early["site"] == "A") & (early["day"] == 50), "y"] *= 1.10
    out["c091_early_changed"] = {**b, "frame": early, "change": "y of site A on day 50 times 1.10"}
    other = base.copy()
    other.loc[other["site"] == "B", ["x", "y"]] *= 1.10
    out["c100_site_b_changed"] = {**b, "frame": other, "change": "x and y of site B times 1.10"}
    bumped = recent.copy()
    bumped.iloc[-1, bumped.columns.get_loc("y")] *= 1.10
    out["c110_last_reading"] = {**b, "predict": bumped, "change": "last y of the prediction file times 1.10"}
    out["c999_base_c"] = b
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    notebook = out / "NOTEBOOK.txt"

    def note(text):
        with notebook.open("a", encoding="utf-8") as handle:
            handle.write(f"{now()} {text}\n")

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(
        subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    )
    import sklearn

    all_cases = cases()
    base_csv = base_frame().drop(columns="day").to_csv(index=False).encode()
    (out / "E9_base.csv").write_bytes(base_csv)
    (out / "env.json").write_text(
        json.dumps(
            {
                "commit": commit,
                "working_tree_changed": dirty,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "scikit_learn": sklearn.__version__,
                "pandas": pd.__version__,
                "base_md5": hashlib.md5(base_csv).hexdigest(),
            },
            indent=1,
        )
    )
    note(f"start, commit {commit}, working tree changed {dirty}")

    table = {}
    for name, case in all_cases.items():
        folder = out / "cases" / name
        if (folder / "done.txt").exists():
            table[name] = json.loads((folder / "values.json").read_text())
            continue
        folder.mkdir(parents=True, exist_ok=True)
        case["frame"].drop(columns=case.get("hide", ["day"])).to_csv(folder / "input.csv", index=False)
        table[name] = run_case(case, folder)
        (folder / "values.json").write_text(json.dumps(table[name], indent=1, default=str))
        (folder / "done.txt").write_text(now())
        note(f"{name} test R2 {table[name].get('test_r2')} error {table[name]['error'][:60]!r}")

    keys = [
        "new_columns",
        "rows_incomplete",
        "gaps",
        "horizon",
        "train_period_hash",
        "site_a_train_hash",
        "train_n",
        "test_n",
        "train_r2",
        "test_r2",
        "model_rmse",
        "last_value_rmse",
        "beats_last_value",
        "codes",
        "same_time_columns",
        "forecast_time",
        "forecast_value",
        "forecast_last_y",
        "error",
    ]
    with (out / "design.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "change"])
        for name, case in all_cases.items():
            writer.writerow([name, case["change"]])
    with (out / "values.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", *keys])
        for name, v in table.items():
            writer.writerow(
                [name, *[" | ".join(map(str, v[k])) if isinstance(v.get(k), list) else v.get(k, "") for k in keys]]
            )

    t = table
    a, b, c = (t[n] for n in ("c000_base_a", "c001_base_b", "c999_base_c"))

    def equal(x, y):
        # Rows in another order are summed in another order, which can change the last digit.
        if isinstance(x, float) and isinstance(y, float):
            return math.isclose(x, y, rel_tol=1e-12)
        return x == y

    def same(name, *fields):
        return all(equal(t[name].get(f), a.get(f)) for f in fields)

    scores = ("train_n", "test_n", "train_r2", "test_r2", "model_rmse", "last_value_rmse")
    forecast_day = (pd.Timestamp("2024-01-01") + pd.Timedelta(days=DAYS)).strftime("%Y-%m-%d")
    checks = [
        ("control: the three base runs are equal", a == b == c, ""),
        (
            "negative control: one changed training reading changes the training score and the hash",
            not same("c091_early_changed", "train_r2") and not same("c091_early_changed", "train_period_hash"),
            "",
        ),
        (
            "base: 2 new columns, 2 rows with a blank, 478 and 120 rows",
            a["new_columns"] == ["x [1 d before]", "y [1 d before]"]
            and a["rows_incomplete"] == 2
            and (a["train_n"], a["test_n"]) == (478, 120),
            str(a),
        ),
        (
            "base: the model has a smaller error than repeating the last value, and no split or same-time warning",
            a["beats_last_value"] is True and a["codes"] == ["past_values_rows_removed"],
            str(a),
        ),
        (
            "base: the forecast row is the day after the last row",
            str(a["forecast_time"])[:10] == forecast_day,
            str(a.get("forecast_time")),
        ),
        (
            "c010: columns of 2 d before, 4 rows with a blank, model error above base",
            t["c010_steps_2"]["new_columns"] == ["x [2 d before]", "y [2 d before]"]
            and t["c010_steps_2"]["rows_incomplete"] == 4
            and t["c010_steps_2"]["model_rmse"] > a["model_rmse"]
            and t["c010_steps_2"]["horizon"] == "2 d",
            str(t["c010_steps_2"]),
        ),
        (
            "c011: 4 new columns and 4 rows with a blank",
            len(t["c011_steps_1_2"]["new_columns"]) == 4 and t["c011_steps_1_2"]["rows_incomplete"] == 4,
            str(t["c011_steps_1_2"]),
        ),
        (
            "c020: 4 new columns, scores and row counts equal to base",
            len(t["c020_mean_7"]["new_columns"]) == 4 and same("c020_mean_7", *scores),
            str(t["c020_mean_7"]),
        ),
        (
            # A mean is given from 4 of its 7 readings, so 4 rows at the start of each site are removed. The
            # 119 test rows start inside a day, so the training row of that day at the other site is left out.
            "c021: scores differ from c020, 8 rows are removed, and 1 training row is left out",
            t["c021_mean_7_feature"]["test_r2"] != t["c020_mean_7"]["test_r2"]
            and t["c021_mean_7_feature"]["train_n"] + t["c021_mean_7_feature"]["test_n"] == 600 - 8 - 1,
            str(t["c021_mean_7_feature"]),
        ),
        (
            "c030: refused, and the message names the site column",
            "site column" in t["c030_no_site"]["error"],
            str(t["c030_no_site"]),
        ),
        (
            "c040: columns of 1 step before, hash, scores and row counts equal to base",
            t["c040_time_number"]["new_columns"] == ["x [1 step before]", "y [1 step before]"]
            and same("c040_time_number", "train_period_hash", *scores),
            str(t["c040_time_number"]),
        ),
        (
            "c050: hash, scores and row counts equal to base",
            same("c050_rows_shuffled", "train_period_hash", *scores),
            str(t["c050_rows_shuffled"]),
        ),
        (
            "c060: 3 rows with a blank, 1 gap, and the day after the gap is blank",
            t["c060_gap"]["rows_incomplete"] == 3
            and t["c060_gap"]["gaps"] == 1
            and t["c060_gap"]["site_a_day_170"] == [None, None],
            str(t["c060_gap"]),
        ),
        (
            "c070: warning past_values_split_not_by_time",
            "past_values_split_not_by_time" in t["c070_random_split"]["codes"]
            and not t["c070_random_split"]["split_note"],
            str(t["c070_random_split"]),
        ),
        (
            "c080: warning past_values_same_time_features names x",
            t["c080_same_time"]["same_time_columns"] == ["x"],
            str(t["c080_same_time"]),
        ),
        (
            "c090: later readings changed, and the training hash, R2 and row count are equal to base",
            same("c090_later_changed", "train_period_hash", "train_r2", "train_n")
            and not same("c090_later_changed", "test_r2"),
            str(t["c090_later_changed"]),
        ),
        (
            "c100: site B changed, the past values of site A are equal to base, and the forecast differs",
            same("c100_site_b_changed", "site_a_train_hash")
            and not same("c100_site_b_changed", "train_period_hash")
            and not same("c100_site_b_changed", "forecast_value"),
            str(t["c100_site_b_changed"]),
        ),
        (
            "c110: the last reading times 1.10 is the past value of the forecast row, and the forecast differs",
            abs(t["c110_last_reading"]["forecast_last_y"] - 1.10 * a["forecast_last_y"]) < 1e-6
            and not same("c110_last_reading", "forecast_value")
            and same("c110_last_reading", *scores),
            str(t["c110_last_reading"]),
        ),
    ]
    void = not (checks[0][1] and checks[1][1])
    lines = [f"E9 result, {now()}, commit {commit}, working tree changed {dirty}", ""]
    lines += ["Controls" + (" FAILED: THE RUN IS VOID" if void else " passed"), ""]
    lines += [f"{'PASS' if ok else 'FAIL'}  {n}" + (f"  [{d}]" if d and not ok else "") for n, ok, d in checks]
    lines += ["", "case, train R2, test R2, model RMSE, last-value RMSE, forecast"]
    for name, v in table.items():
        lines.append(
            f"{name}, {v.get('train_r2')}, {v.get('test_r2')}, {v.get('model_rmse')}, "
            f"{v.get('last_value_rmse')}, {v.get('forecast_value')}"
        )
    passed = sum(ok for _n, ok, _d in checks)
    lines += ["", f"{passed} of {len(checks)} checks passed. Values: values.csv. Cases: cases/."]
    result_path = out / f"RESULT_{datetime.now(UTC).strftime('%Y-%m-%d')}.txt"
    result_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    note(f"end, {passed} of {len(checks)} checks passed" + (", VOID" if void else ""))
    print("\n".join(lines))
    return 0 if passed == len(checks) and not void else 1


if __name__ == "__main__":
    sys.exit(main())

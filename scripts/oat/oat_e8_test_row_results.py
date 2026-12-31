"""E8: one-at-a-time test of the results from the test rows, the list of runs, the learning curve, Elastic Net.

Purpose: check that each optional result (score ranges, largest errors, file of test rows,
scores by group, list of runs, learning curve) follows the one input that it reads and
leaves the model and the test scores unchanged.
Input: a table made here from numpy seed 20261223 and
two example files. Test: each case changes one item of the base case, and the results are
compared with the expected responses. Output: cases/, design.csv, values.csv, rate.csv, rate_summary.csv,
env.json, NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e8_test_row_results.py --out <folder>
"""

import argparse
import csv
import hashlib
import io
import json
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
FILES = ("test_row_predictions.csv", "model_performance.xlsx", "run_history.csv", "learning_curve.png")
GAIN = "and the curve still rises at the largest size, so more samples of the same kind would probably raise the score."


def now():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def base_frame(noise=0.8):
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame(rng.normal(size=(240, 3)), columns=list("abc"))
    e = rng.normal(size=240)
    frame.insert(0, "site", np.array([f"S{i:02d}" for i in np.repeat(np.arange(12), 20)]))
    frame["y"] = 2 * frame.a + frame.b + noise * e
    return frame


def wait(run_id):
    for _ in range(4800):
        result = get_result(run_id)
        if result is not None:
            return result
        time.sleep(0.25)
    raise RuntimeError("the run did not finish")


def start(client, frame, features, target, model, kind, **kw):
    indicators = [frame.columns.get_loc(c) for c in features]
    predictors = [frame.columns.get_loc(target)]
    assert _upload(client, frame).status_code == 200
    r = client.post(
        "/preprocess",
        json={
            "indicators": indicators,
            "predictors": predictors,
            "stratify": 0,
            "outputType": kind,
            "detectionLimitRule": "half",
        },
    )
    assert r.status_code == 200, r.get_json()
    request = _request(indicators, predictors, model, **kw)
    r = client.post("/process", json=request)
    assert r.status_code in (200, 202), r.get_json()
    return request, wait(r.get_json()["session_id"])


def run(frame, features, target, model, kind="Regressor", **kw):
    """One session: the request, the result, and the files of the run by name."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        request, result = start(client, frame, features, target, model, kind, **kw)
        files = {}
        for name in FILES:
            answer = client.get(f"/download/{name}")
            if answer.status_code == 200:
                files[name] = answer.data
    return request, result, files


def values(result, files, kind):
    ranges = result.get("score_ranges") or {}
    errors = result.get("largest_errors") or {}
    by_group = result.get("scores_by_group") or {}
    curve = result.get("learning_curve")
    rows = files.get("test_row_predictions.csv")
    return {
        "error": result.get("error", ""),
        "test_score": result.get("valscore") if kind == "Regressor" else result.get("accuracy"),
        "range_rows": ranges.get("rows"),
        "range_unit": ranges.get("unit"),
        "ranges": {s["key"]: [s["value"], s["low"], s["high"]] for s in ranges.get("scores") or []},
        "largest_errors": [[i.get("file_row"), i.get("error", i.get("predicted"))] for i in errors.get("items") or []],
        "wrong": errors.get("wrong"),
        "groups": {str(g["group"]): g["rows"] for g in by_group.get("groups") or []},
        "group_column": by_group.get("column"),
        "rows_md5": hashlib.md5(rows).hexdigest() if rows else "",
        "curve_rows": [p["rows"] for p in (curve or {}).get("points") or []],
        "curve_validation": [p["validation"] for p in (curve or {}).get("points") or []],
        "curve_text": (curve or {}).get("text", ""),
        "has_curve": curve is not None,
        "has_figure": "learning_curve.png" in files,
        "history_runs": [e["run"] for e in result.get("run_history") or []],
    }


def cases(test_row):
    """test_row: the label of one test row of the base case, for c060."""
    out = {}
    base = base_frame()
    reg = dict(features=list("abc"), target="y", model="Linear", kind="Regressor", kw={})

    def add(name, change, frame=base, **over):
        merged = {**reg, **{k: v for k, v in over.items() if k != "kw"}, "kw": {**reg["kw"], **over.get("kw", {})}}
        out[name] = dict(frame=frame, change=change, **merged)

    add("c000_base_a", "none")
    add("c001_base_b", "none")
    add("c010_low_noise", "noise 0.8 to 0.08", frame=base_frame(noise=0.08))
    add("c020_test_size", "test size 0.20 to 0.40", kw={"testSize": "0.40"})
    add("c030_seed", "seed 33 to 34", kw={"seedValue": 34})
    add("c040_score_by", "Scores by Group Column site", kw={"scoreByColumn": 0})
    add("c041_group_split", "group split on site", kw={"splitMethod": "group", "splitColumn": 0})
    add("c050_curve", "learning curve requested", kw={"learningCurve": True})
    rng = np.random.default_rng(SEED + 1)
    wide = base[["site", "a", "b", "c"]].copy()
    extra = pd.DataFrame(rng.normal(size=(240, 40)), columns=[f"x{i}" for i in range(1, 41)])
    wide = pd.concat([wide, extra], axis=1)
    wide["y"] = 2 * wide.a + wide.b + extra.sum(axis=1) + 12 * rng.normal(size=240)
    add(
        "c051_curve_features",
        "c050 and 40 more features with a noise of 12",
        frame=wide,
        features=list("abc") + list(extra.columns),
        kw={"learningCurve": True},
    )
    if test_row is not None:
        one = base.copy()
        one.loc[test_row, "y"] += 50
        add("c060_one_error", f"target of file row {test_row + 2} + 50", frame=one)
    cls = base.copy()
    cls["cls"] = np.array(["low", "mid", "high"])[np.digitize(cls.y, cls.y.quantile([1 / 3, 2 / 3]).to_numpy())]
    add(
        "c070_class",
        "target cls, Logistic_classifier",
        frame=cls.drop(columns="y"),
        target="cls",
        model="Logistic_classifier",
        kind="Classifier",
    )
    for name, change, settings in (
        ("c079_elastic", "model ElasticNet, alpha 1, l1_ratio 0.5", {"alpha": 1, "l1_ratio": 0.5}),
        ("c080_elastic_alpha", "c079 with alpha 1.1", {"alpha": 1.1, "l1_ratio": 0.5}),
        ("c081_elastic_l1", "c079 with l1_ratio 0.55", {"alpha": 1, "l1_ratio": 0.55}),
    ):
        add(name, change, model="ElasticNet", kw={"hyperparameters": settings})
    add("c999_base_c", "none")
    return out


def history_case(folder):
    """Three runs in one session, then the clear request."""
    base = base_frame()
    app.config["TESTING"] = True
    record = {}
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        last = None
        for seed in (33, 33, 34):
            _request_sent, last = start(client, base, list("abc"), "y", "Linear", "Regressor", seedValue=seed)
        record["runs"] = [e["run"] for e in last["run_history"]]
        record["scores"] = [e["scores"][0]["value"] for e in last["run_history"]]
        file = client.get("/download/run_history.csv")
        (folder / "run_history.csv").write_bytes(file.data)
        record["file_lines"] = len(pd.read_csv(io.BytesIO(file.data)))
        record["listed"] = len(client.get("/run-history").get_json()["runs"])
        record["cleared"] = client.post("/run-history/clear", json={}).get_json()
        record["after_clear"] = len(client.get("/run-history").get_json()["runs"])
        record["file_after_clear"] = client.get("/download/run_history.csv").status_code
    (folder / "result.json").write_text(json.dumps(last, indent=1, default=str))
    return record


def rate_runs():
    examples = ROOT / "examples"
    diabetes = pd.read_csv(examples / "diabetes.csv")
    shuffled = diabetes.copy()
    target = shuffled.columns[-1]
    shuffled[target] = np.random.default_rng(SEED).permutation(shuffled[target].to_numpy())
    files = {
        "diabetes": (diabetes, "Regressor"),
        "diabetes_target_shuffled": (shuffled, "Regressor"),
        "breast_cancer": (pd.read_csv(examples / "breast_cancer.csv"), "Classifier"),
    }
    models = {"Regressor": ("Linear", "RF"), "Classifier": ("Logistic_classifier", "RF_classifier")}
    for name, (frame, kind) in files.items():
        for model in models[kind]:
            for seed in range(1, 6):
                yield name, frame, kind, model, seed


def independent(rows):
    """Scores, a range of R2 and the largest errors from the file of test rows alone."""
    measured = rows.iloc[:, 1].to_numpy(float)
    predicted = rows.iloc[:, 2].to_numpy(float)

    def r2(m, p):
        return 1 - ((m - p) ** 2).sum() / ((m - m.mean()) ** 2).sum()

    rng = np.random.default_rng(1)
    picks = rng.integers(0, len(rows), size=(20000, len(rows)))
    resampled = np.array([r2(measured[i], predicted[i]) for i in picks])
    order = np.argsort(-np.abs(predicted - measured), kind="stable")[:10]
    return {
        "r2": r2(measured, predicted),
        "rmse": float(np.sqrt(((measured - predicted) ** 2).mean())),
        "mae": float(np.abs(measured - predicted).mean()),
        "low": float(np.percentile(resampled, 2.5)),
        "high": float(np.percentile(resampled, 97.5)),
        "largest": [int(v) for v in rows.iloc[order, 0]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--no-rate", action="store_true")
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

    base_csv = base_frame().to_csv(index=False).encode()
    (out / "E8_base.csv").write_bytes(base_csv)
    (out / "env.json").write_text(
        json.dumps(
            {
                "commit": commit,
                "working_tree_changed": dirty,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "scikit_learn": sklearn.__version__,
                "base_md5": hashlib.md5(base_csv).hexdigest(),
            },
            indent=1,
        )
    )
    note(f"start, commit {commit}, working tree changed {dirty}")

    table = {}

    def do(name, case):
        folder = out / "cases" / name
        if (folder / "done.txt").exists():
            table[name] = json.loads((folder / "values.json").read_text())
            return
        folder.mkdir(parents=True, exist_ok=True)
        case["frame"].to_csv(folder / "input.csv", index=False)
        request, result, files = run(
            case["frame"], case["features"], case["target"], case["model"], case["kind"], **case["kw"]
        )
        (folder / "request.json").write_text(json.dumps(request, indent=1, default=str))
        (folder / "result.json").write_text(json.dumps(result, indent=1, default=str))
        for file_name, content in files.items():
            (folder / file_name).write_bytes(content)
        table[name] = values(result, files, case["kind"])
        (folder / "values.json").write_text(json.dumps(table[name], indent=1))
        (folder / "done.txt").write_text(now())
        note(f"{name} score {table[name]['test_score']} error {table[name]['error']!r}")

    # The base case runs first: c060 changes one of its test rows.
    do("c000_base_a", cases(None)["c000_base_a"])
    base_rows = pd.read_csv(out / "cases" / "c000_base_a" / "test_row_predictions.csv")
    changed_file_row = int(base_rows.iloc[0, 0])
    all_cases = cases(changed_file_row - 2)
    for name, case in all_cases.items():
        do(name, case)

    history_folder = out / "cases" / "h_history"
    if (history_folder / "done.txt").exists():
        history = json.loads((history_folder / "values.json").read_text())
    else:
        history_folder.mkdir(parents=True, exist_ok=True)
        history = history_case(history_folder)
        (history_folder / "values.json").write_text(json.dumps(history, indent=1))
        (history_folder / "done.txt").write_text(now())
        note(f"h_history {history}")

    with (out / "design.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "change", "model", "features", "target", "request_fields"])
        for name, case in all_cases.items():
            writer.writerow(
                [
                    name,
                    case["change"],
                    case["model"],
                    " ".join(case["features"]),
                    case["target"],
                    json.dumps(case["kw"]),
                ]
            )
        writer.writerow(["h_history", "one session: seeds 33, 33, 34, then clear", "Linear", "a b c", "y", ""])
    with (out / "values.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        keys = list(next(iter(table.values())).keys())
        writer.writerow(["case"] + keys)
        for name, v in table.items():
            writer.writerow([name] + [json.dumps(v[k]) if isinstance(v[k], (list, dict)) else v[k] for k in keys])

    def same(a, b, keys=("test_score", "ranges", "largest_errors")):
        return all(table[a][k] == table[b][k] for k in keys)

    def width(name, key="r2"):
        return table[name]["ranges"][key][2] - table[name]["ranges"][key][1]

    def frame_of(name):
        return pd.read_csv(out / "cases" / name / "test_row_predictions.csv")

    base = table["c000_base_a"]
    alone = independent(base_rows)
    b_r2 = base["ranges"]["r2"]
    rows_040 = frame_of("c040_score_by")
    class_rows = frame_of("c070_class")
    curve = table["c050_curve"]
    wide = table["c051_curve_features"]
    one = table["c060_one_error"]
    with_files = ("test_score", "ranges", "largest_errors", "rows_md5")
    checks = [
        ("no case has an error", all(not v["error"] for v in table.values()), ""),
        (
            "control: the three base runs are equal",
            same("c000_base_a", "c001_base_b", with_files) and same("c000_base_a", "c999_base_c", with_files),
            "",
        ),
        (
            "negative control: low noise changes the test score and the range of R2",
            not same("c000_base_a", "c010_low_noise", ("test_score",))
            and not same("c000_base_a", "c010_low_noise", ("ranges",)),
            "",
        ),
        (
            "base: R2, RMSE and MAE of the file equal the values of the ranges",
            abs(alone["r2"] - b_r2[0]) < 1e-9
            and abs(alone["rmse"] - base["ranges"]["rmse"][0]) < 1e-9
            and abs(alone["mae"] - base["ranges"]["mae"][0]) < 1e-9,
            f"{alone} {base['ranges']}",
        ),
        (
            "base: the range of R2 is within 0.02 of 20,000 resamples of the file rows",
            abs(alone["low"] - b_r2[1]) < 0.02 and abs(alone["high"] - b_r2[2]) < 0.02,
            f"file {alone['low']:.4f} to {alone['high']:.4f}, program {b_r2[1]:.4f} to {b_r2[2]:.4f}",
        ),
        (
            "base: the largest errors are the 10 file rows with the largest absolute error",
            [r for r, _e in base["largest_errors"]] == alone["largest"],
            f"{base['largest_errors']} {alone['largest']}",
        ),
        ("base: no curve and no figure", not base["has_curve"] and not base["has_figure"], ""),
        ("c010: the range of R2 is narrower than the base range", width("c010_low_noise") < width("c000_base_a"), ""),
        (
            "c020: 96 test rows in the range and in the file",
            table["c020_test_size"]["range_rows"] == 96 and len(frame_of("c020_test_size")) == 96,
            str(table["c020_test_size"]["range_rows"]),
        ),
        (
            "c030: the file rows of the test set differ from the base case",
            set(frame_of("c030_seed").iloc[:, 0]) != set(base_rows.iloc[:, 0]),
            "",
        ),
        (
            "c040: 12 values of site with 48 test rows in all",
            len(table["c040_score_by"]["groups"]) == 12
            and sum(table["c040_score_by"]["groups"].values()) == 48
            and table["c040_score_by"]["group_column"] == "site",
            str(table["c040_score_by"]["groups"]),
        ),
        (
            "c040: the test score, ranges, largest errors and file values equal the base case",
            same("c000_base_a", "c040_score_by")
            and rows_040[list(base_rows.columns)].equals(base_rows)
            and "site" in rows_040.columns,
            "",
        ),
        (
            "c041: the range resamples groups, and the scores by group list the test sites alone",
            table["c041_group_split"]["range_unit"] == "groups"
            and set(table["c041_group_split"]["groups"]) == set(frame_of("c041_group_split")["site"].astype(str)),
            f"{table['c041_group_split']['range_unit']} {table['c041_group_split']['groups']}",
        ),
        (
            "c050: 5 points, 153 rows at the largest size, and a figure",
            len(curve["curve_rows"]) == 5 and curve["curve_rows"][-1] == 153 and curve["has_figure"],
            str(curve["curve_rows"]),
        ),
        (
            "c050: the test score, ranges, largest errors and file equal the base case",
            same("c000_base_a", "c050_curve", with_files),
            "",
        ),
        (
            "c051: the validation score at the largest size is above the value at the smallest size",
            len(wide["curve_validation"]) >= 2 and wide["curve_validation"][-1] > wide["curve_validation"][0],
            str(wide["curve_validation"]),
        ),
        (
            "c060: the first line of the largest errors is the changed row, error -50 within 1",
            bool(one["largest_errors"])
            and one["largest_errors"][0][0] == changed_file_row
            and abs(one["largest_errors"][0][1] + 50) < 1,
            str(one["largest_errors"][:2]),
        ),
        (
            "c070: ranges for accuracy, weighted F1 and macro F1, and the wrong rows of the file",
            set(table["c070_class"]["ranges"]) == {"accuracy", "f1_weighted", "f1_macro"}
            and table["c070_class"]["wrong"] == int((class_rows.iloc[:, 1] != class_rows.iloc[:, 2]).sum()),
            f"{list(table['c070_class']['ranges'])} wrong {table['c070_class']['wrong']}",
        ),
        ("c080: alpha 1.1 changes the test score", not same("c079_elastic", "c080_elastic_alpha", ("ranges",)), ""),
        ("c081: l1_ratio 0.55 changes the test score", not same("c079_elastic", "c081_elastic_l1", ("ranges",)), ""),
        (
            "h_history: runs 1, 2, 3 in the list and in the file; 1 and 2 equal, 3 differs",
            history["runs"] == [1, 2, 3]
            and history["file_lines"] == 3
            and history["listed"] == 3
            and history["scores"][0] == history["scores"][1] != history["scores"][2],
            str(history),
        ),
        (
            "h_history: the list and the file are empty after the clear request",
            history["after_clear"] == 0 and history["file_after_clear"] == 404,
            str(history),
        ),
    ]

    lines = [f"E8 result, {now()}, commit {commit}", ""]
    lines += [f"{'PASS' if ok else 'FAIL'}  {n}" + (f"  [{d}]" if d and not ok else "") for n, ok, d in checks]
    lines += ["", "Test scores: " + ", ".join(f"{n} {v['test_score']}" for n, v in table.items())]
    lines += [
        f"Range of R2, base: program {b_r2[1]:.4f} to {b_r2[2]:.4f}, 20,000 resamples of the file {alone['low']:.4f} to {alone['high']:.4f}.",
        f"Width of the range of R2: base {width('c000_base_a'):.4f}, c010 {width('c010_low_noise'):.4f}, c020 {width('c020_test_size'):.4f}.",
        f"c050 curve: rows {curve['curve_rows']}, validation {[round(v, 4) for v in curve['curve_validation']]}.",
        f"c050 text: {curve['curve_text']}",
        f"c051 curve: validation {[round(v, 4) for v in wide['curve_validation']]}.",
        f"c051 text: {wide['curve_text']}",
        f"c060 largest errors (file row, error): {one['largest_errors']}",
    ]

    if not args.no_rate:
        rate_path = out / "rate.csv"
        done = set()
        if rate_path.exists():
            with rate_path.open(encoding="utf-8") as handle:
                done = {(r["file"], r["model"], r["seed"]) for r in csv.DictReader(handle)}
        else:
            rate_path.write_text(
                "file,model,seed,test_score,first_size,last_size,states_gain,error\n", encoding="utf-8"
            )
        for name, frame, kind, model, seed in rate_runs():
            if (name, model, str(seed)) in done:
                continue
            _sent, result, files = run(
                frame, list(frame.columns[:-1]), frame.columns[-1], model, kind, seedValue=seed, learningCurve=True
            )
            v = values(result, files, kind)
            first = v["curve_validation"][0] if v["curve_validation"] else ""
            last = v["curve_validation"][-1] if v["curve_validation"] else ""
            with rate_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"{name},{model},{seed},{v['test_score']},{first},{last},{v['curve_text'].endswith(GAIN)},{str(v['error'])[:80]}\n"
                )
        rate = pd.read_csv(rate_path)
        summary = (
            rate.groupby(["file", "model"])
            .agg(runs=("seed", "size"), states_gain=("states_gain", "sum"), mean_last_size=("last_size", "mean"))
            .reset_index()
        )
        summary.to_csv(out / "rate_summary.csv", index=False)
        lines += ["", "Rate: runs whose curve text states a gain from more rows, of runs:"]
        lines += [
            f"  {r.file}, {r.model}: {int(r.states_gain)} of {int(r.runs)}, mean validation score at the largest size {r.mean_last_size:.3f}"
            for r in summary.itertuples()
        ]
        lines += [f"  errors {int(rate.error.notna().sum())} of {len(rate)} runs"]
    lines += ["", "Files: design.csv, values.csv, rate.csv, rate_summary.csv, env.json, NOTEBOOK.txt, cases/<case>/."]
    text = "\n".join(lines)
    (out / f"RESULT_{now()[:10]}.txt").write_text(text + "\n", encoding="utf-8")
    note("finished, " + ("all checks passed" if all(ok for _n, ok, _d in checks) else "a check failed"))
    print(text)
    sys.exit(0 if all(ok for _n, ok, _d in checks) else 1)


if __name__ == "__main__":
    main()

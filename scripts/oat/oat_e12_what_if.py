"""E12: one-at-a-time test of What If, the prediction of one typed row.

Purpose: check that a typed row gets the prediction of a file with the same row, that the
prediction follows each value the model reads, and that a value out of range is marked.
Input: examples/diabetes_example.csv. Test: one Ridge
run; each case changes one item of the /what-if request, and the answer is compared with
the base answer and with the prediction of a file that has the same row (/predict).
Output: cases/, fields.json, run_result.json, design.csv, values.csv, env.json,
NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e12_what_if.py --out <folder>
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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from app import app  # noqa: E402
from python_scripts import config  # noqa: E402
from python_scripts.preprocessing.progress_tracker import get_result  # noqa: E402

DATA = ROOT / "examples" / "diabetes_example.csv"
TOLERANCE = 1e-9
TABLE = pd.read_csv(DATA)
FEATURES = list(TABLE.columns[:-1])
TARGET = TABLE.columns[-1]

RUN = dict(
    hyperparameters={},
    nonreq=False,
    scaler="standard",
    units="",
    sigfig=10,
    seedValue=33,
    testSize="0.20",
    stratifyBool=False,
    dropMissing="none",
    imputeStrategy="none",
    dropZero="none",
    quantileBinDict={"quantile": 0, "bin": 0, "binsLabel": ""},
    useTransformer="No",
    transformerCols=[],
    filename=DATA.name,
    crossValidationType="None",
    modelingMode="simple",
    indicators=list(range(len(FEATURES))),
    predictors=[len(FEATURES)],
    models="Ridge",
)
BASES = ["c000_base_a", "c001_base_b", "c999_base_c"]


def now():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def note(out, text):
    with open(out / "NOTEBOOK.txt", "a", encoding="utf-8") as f:
        f.write(f"{now()} {text}\n")


def ten_digits(value):
    return float(f"{value:.10g}")


def cases(start):
    """case, item, base value, new value, kind, change. The change edits a request dict."""
    out = [("c000_base_a", "", "", "", "base", {}), ("c001_base_b", "", "", "", "base", {})]
    for index, name in enumerate(FEATURES):
        new = ten_digits(start[name] * 1.10)
        out.append((f"c{10 + index:03d}_{name}", name, start[name], new, "value", {"values": {name: new}}))
    high = ten_digits(float(TABLE["bmi"].max()) * 1.10)
    low = ten_digits(float(TABLE["age"].min()) / 1.10)
    top = float(TABLE["bmi"].max())
    far = ten_digits(top * 4)
    out += [
        ("c100_above_range", "bmi", start["bmi"], high, "marked:bmi", {"values": {"bmi": high}}),
        ("c101_below_range", "age", start["age"], low, "marked:age", {"values": {"age": low}}),
        ("c102_at_maximum", "bmi", start["bmi"], top, "value", {"values": {"bmi": top}}),
        ("c103_target_outside", "bmi", start["bmi"], far, "target:bmi", {"values": {"bmi": far}}),
        ("c110_curve_column", "column of the curve", "bmi", "bp", "curve", {"curve": "bp"}),
        ("c120_unread_column", "weight (not a feature)", 70, 77, "unread", {"values": {"weight": 77}}),
        ("c130_text", "bmi", start["bmi"], "high", "refused:bmi", {"values": {"bmi": "high"}}),
        ("c131_blank", "bmi", start["bmi"], "", "refused:bmi", {"values": {"bmi": ""}}),
        ("c140_file_row", "start row (file row)", 5, 5.5, "row_refused", {"row": "5.5"}),
        ("c141_file_row_whole", "start row (file row)", 5, 6, "row", {"row": "6"}),
        ("c999_base_c", "", "", "", "base", {}),
    ]
    return out


def session_files(sid):
    token = config.set_session_scope(sid)
    try:
        folder = Path(config.VIS_DIR.current())
    finally:
        config.reset_session_scope(token)
    return {p.name: p.stat().st_mtime_ns for p in folder.iterdir()}


def train(client):
    with open(DATA, "rb") as handle:
        upload = client.post("/upload", data={"file": (handle, DATA.name)}, content_type="multipart/form-data")
    assert upload.status_code == 200, upload.get_json()
    prepared = client.post(
        "/preprocess",
        json={
            "indicators": RUN["indicators"],
            "predictors": RUN["predictors"],
            "stratify": 0,
            "outputType": "Regressor",
            "detectionLimitRule": "half",
        },
    )
    assert prepared.status_code == 200, prepared.get_json()
    started = client.post("/process", json=RUN)
    body = started.get_json() or {}
    assert started.status_code in (200, 202) and "session_id" in body, body
    result = None
    for _ in range(4800):
        result = get_result(body["session_id"])
        if result is not None:
            break
        time.sleep(0.25)
    assert result is not None and "error" not in result, result
    return result


def file_prediction(client, values):
    """Predict a file with the one row. Return (text of one_row.csv, rows of the predictions file)."""
    text = pd.DataFrame([values]).to_csv(index=False)
    r = client.post("/predict", data={"predictFile": (io.BytesIO(text.encode()), "one_row.csv")})
    assert r.status_code == 200, r.get_json()
    got = client.get(f"/download/{r.get_json()['results_file']}")
    assert got.status_code == 200
    return text, got.get_data(as_text=True)


def differences(answer, rows):
    """Largest absolute difference between the /what-if answer and the predictions file."""
    output = answer["outputs"][0]
    pairs = {"prediction": (output["value"], rows[output["column"]].iloc[0])}
    if "lower" in output:
        pairs["lower"] = (output["lower"], rows["lower_90"].iloc[0])
        pairs["upper"] = (output["upper"], rows["upper_90"].iloc[0])
    diffs = {k: abs(float(a) - float(b)) for k, (a, b) in pairs.items()}
    return max(diffs.values()), diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True).stdout
    import sklearn

    (out / "env.json").write_text(
        json.dumps(
            {
                "commit": commit,
                "working_tree_changes": dirty.splitlines(),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "scikit-learn": sklearn.__version__,
                "pandas": pd.__version__,
                "data": DATA.name,
                "data_md5": hashlib.md5(DATA.read_bytes()).hexdigest(),  # noqa: S324
            },
            indent=1,
        )
    )
    note(out, "E12 run started")
    app.config["TESTING"] = True
    with app.test_client() as client:
        sid = uuid.uuid4().hex
        client.set_cookie("digiterra_session", sid)
        result = train(client)
        keep = ["valscore", "valrmse", "valmae", "trainscore", "train_n", "test_n", "model_params"]
        (out / "run_result.json").write_text(json.dumps({k: result.get(k) for k in keep}, indent=1, default=str))
        fields = client.get("/what-if").get_json()
        (out / "fields.json").write_text(json.dumps(fields, indent=1))
        assert fields["available"], fields
        start = {f["name"]: f["start"] for f in fields["inputs"]}
        zero = [n for n in FEATURES if start[n] == 0]
        design = cases(start)
        with open(out / "design.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["item", "base value", "action"])
            for case, item, base, new, kind, _change in design:
                if item:
                    w.writerow([item, base, f"{case}: {new!r} (expected {kind})"])
            for name in zero:
                w.writerow([name, 0, "left unchanged: the base value is zero"])

        for case, _item, _base, _new, kind, change in design:
            folder = cases_dir / case
            if (folder / "done.txt").exists():
                print(f"{now()} E12 {case} skipped (done)", flush=True)
                continue
            folder.mkdir(parents=True, exist_ok=True)
            request = {"values": {**start, **change.get("values", {})}, "curve": change.get("curve", "bmi")}
            before = session_files(sid)
            if "row" in change:
                (folder / "request.json").write_text(json.dumps({"GET": f"/what-if?row={change['row']}"}, indent=1))
                r = client.get(f"/what-if?row={change['row']}")
            else:
                (folder / "request.json").write_text(json.dumps(request, indent=1))
                r = client.post("/what-if", json=request)
            answer = r.get_json()
            unchanged_folder = session_files(sid) == before
            (folder / "what_if.json").write_text(json.dumps({"status": r.status_code, "answer": answer}, indent=1))
            record = {"case": case, "status": r.status_code, "session_folder_unchanged": unchanged_folder}
            if r.status_code == 200 and "row" not in change:
                row = {k: v for k, v in request["values"].items() if k in FEATURES}
                text, predicted = file_prediction(client, row)
                (folder / "one_row.csv").write_text(text)
                (folder / "file_prediction.csv").write_text(predicted)
                worst, diffs = differences(answer, pd.read_csv(io.StringIO(predicted)))
                output = answer["outputs"][0]
                record.update(
                    prediction=output["value"],
                    lower=output.get("lower"),
                    upper=output.get("upper"),
                    outside=answer["outside"],
                    novel_row=answer["novel_row"],
                    max_abs_diff=worst,
                    diffs=diffs,
                )
            elif r.status_code != 200:
                record["error"] = answer.get("error")
            (folder / "compare.json").write_text(json.dumps(record, indent=1))
            (folder / "done.txt").write_text(now() + "\n")
            size = sum(p.stat().st_size for p in folder.iterdir())
            print(f"{now()} E12 {case} saved {size} bytes, status {r.status_code}", flush=True)

        # Negative control: the base answer against a file whose bmi is the base value x 1.10.
        base_answer = json.loads((cases_dir / BASES[0] / "what_if.json").read_text())["answer"]
        _, predicted = file_prediction(client, {**start, "bmi": ten_digits(start["bmi"] * 1.10)})
        neg_diff, _ = differences(base_answer, pd.read_csv(io.StringIO(predicted)))

    # Analysis
    recs = {c[0]: json.loads((cases_dir / c[0] / "compare.json").read_text()) for c in design}
    answers = {c[0]: json.loads((cases_dir / c[0] / "what_if.json").read_text())["answer"] for c in design}
    control_ok = all(answers[b] == answers[BASES[0]] for b in BASES)
    negative_ok = neg_diff > TOLERANCE
    base = recs[BASES[0]]
    rows, failures = [], []
    for case, item, base_value, new, kind, _change in design:
        r, a = recs[case], answers[case]
        predicted = r["status"] == 200 and "prediction" in r
        equal_file = predicted and r["max_abs_diff"] <= TOLERANCE
        differs = predicted and r["prediction"] != base["prediction"]
        no_target_mark = predicted and a.get("outside_target") == []
        if kind == "base":
            ok = equal_file and not differs and r["outside"] == [] and no_target_mark
        elif kind == "value":
            ok = equal_file and differs and r["outside"] == [] and no_target_mark
        elif kind.startswith("target:"):
            marks = a.get("outside_target") or []
            ok = (
                equal_file
                and r["outside"] == [kind.split(":")[1]]
                and [m["name"] for m in marks] == [TARGET]
                and marks[0]["min"] == float(TABLE[TARGET].min())
                and marks[0]["max"] == float(TABLE[TARGET].max())
                and r["prediction"] > marks[0]["max"]
            )
        elif kind.startswith("marked:"):
            ok = equal_file and differs and r["outside"] == [kind.split(":")[1]]
        elif kind == "curve":
            ok = (
                equal_file
                and not differs
                and a["curve"]["column"] == "bp"
                and a["curve"]["x"] != answers[BASES[0]]["curve"]["x"]
            )
        elif kind == "unread":
            ok = equal_file and not differs and r["outside"] == []
        elif kind.startswith("refused:"):
            ok = r["status"] == 400 and f"'{kind.split(':')[1]}'" in (r.get("error") or "")
        elif kind == "row_refused":
            ok = r["status"] == 400
        else:  # row
            expected = TABLE.iloc[int(new) - 2]
            got = a.get("row") or {}
            ok = (
                r["status"] == 200
                and all(abs(got["values"][n] - float(expected[n])) <= TOLERANCE for n in FEATURES)
                and abs(got["measured"][0]["value"] - float(expected[TARGET])) <= TOLERANCE
            )
        ok = bool(ok) and r["session_folder_unchanged"]
        if not ok:
            failures.append(case)
        rows.append(
            [
                case,
                item,
                base_value,
                new,
                kind,
                "pass" if ok else "FAIL",
                r["status"],
                r.get("prediction", ""),
                r.get("lower", ""),
                r.get("upper", ""),
                (r["prediction"] - base["prediction"]) if predicted else "",
                r.get("max_abs_diff", ""),
                ";".join(r.get("outside", [])),
                r.get("novel_row", ""),
                r["session_folder_unchanged"],
                (r.get("error") or "")[:160],
            ]
        )
    with open(out / "values.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "case",
                "item",
                "base value",
                "case value",
                "expected",
                "check",
                "status",
                "prediction",
                "lower 90",
                "upper 90",
                "prediction minus base prediction",
                "largest absolute difference from the file prediction",
                "marked columns",
                "novel row",
                "session folder unchanged",
                "error",
            ]
        )
        w.writerows(rows)

    void = not (control_ok and negative_ok)
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    lines = [
        f"E12 RESULT {date} (UTC). One-at-a-time test of What If, the prediction of one typed row.",
        f"Program commit {commit}, with {len(dirty.splitlines())} changed or new files in the working tree (env.json).",
        f"Data: examples/{DATA.name}. Values: values.csv.",
        "",
        "Controls",
        f"  Three base requests, answers equal: {'pass' if control_ok else 'FAIL'}.",
        f"  Negative control, file with bmi x 1.10 against the base answer: largest absolute difference "
        f"{neg_diff:.6g}, reported as a difference: {'pass' if negative_ok else 'FAIL'}.",
        f"  Run status: {'VOID' if void else 'valid'}.",
        "",
        f"Base prediction {base['prediction']:.10g} ({TARGET}).",
        "",
        "Cases",
    ]
    for row in rows:
        change = f"{row[10]:+.6g}" if row[10] != "" else "none"
        diff = f"{row[11]:.3g}" if row[11] != "" else "not predicted"
        lines.append(
            f"  {row[0]:22s} {row[5]:4s} expected {row[4]:12s} status {row[6]} change of the prediction {change:>12s} "
            f"difference from the file {diff:>13s} marked [{row[12]}]"
        )
    lines += [
        "",
        f"Result: {len(rows) - len(failures)} of {len(rows)} cases agree with the expected responses."
        + (f" Cases that do not: {', '.join(failures)}." if failures else ""),
    ]
    (out / f"RESULT_{date}.txt").write_text("\n".join(lines) + "\n")
    note(out, f"E12 run finished: controls {'pass' if not void else 'FAIL'}, failures {failures or 'none'}")
    print("\n".join(lines))
    return 1 if (void or failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())

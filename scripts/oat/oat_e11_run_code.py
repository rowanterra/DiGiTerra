"""E11: one-at-a-time test of the code that the Results page shows for a run.

Purpose: check that the code of a run changes with each setting that the run reads, stays
equal for the other settings, and gives the scores of the application.
Input: examples/diabetes.csv. Test: each case changes
one setting of the base run; the code of the case is run and its scores are compared with
the scores of the application, and the code is compared with the code of the base case.
Output: cases/, design.csv, values.csv, env.json, NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e11_run_code.py --out <folder>
"""

import argparse
import contextlib
import csv
import difflib
import hashlib
import io
import json
import os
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
from python_scripts.preprocessing.progress_tracker import get_result  # noqa: E402

DATA = ROOT / "examples" / "diabetes.csv"
TOLERANCE = 1e-8
LABELS = {"Test R2": "valscore", "Test RMSE": "valrmse", "Test MAE": "valmae"}
HEADER = list(pd.read_csv(DATA, nrows=1).columns)
FEATURES = HEADER[:-1]

BASE = dict(
    hyperparameters={"C": 1.0},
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
    models="SVM",
)

# case, item, base value, new value, change of the request, expectation
CASES = [
    ("c000_base_a", "", "", "", {}, "base"),
    ("c001_base_b", "", "", "", {}, "base"),
    ("c010_test_size", "test size", "0.20", "0.22", {"testSize": "0.22"}, "code_differs"),
    ("c011_seed", "seed", "33", "36.3", {"seedValue": 36.3}, "refused"),
    ("c012_seed_whole", "seed", "33", "36", {"seedValue": 36}, "code_differs"),
    ("c013_C", "C", "1.0", "1.1", {"hyperparameters": {"C": 1.1}}, "code_differs"),
    ("c020_scaler_minmax", "scaler", "standard", "minmax", {"scaler": "minmax"}, "code_differs"),
    ("c021_scaler_robust", "scaler", "standard", "robust", {"scaler": "robust"}, "code_differs"),
    ("c022_scaler_none", "scaler", "standard", "none", {"scaler": "none"}, "code_differs"),
    ("c030_model_ridge", "model", "SVM", "Ridge", {"models": "Ridge", "hyperparameters": {}}, "code_differs"),
    (
        "c040_drop_feature",
        "feature list",
        "10 columns",
        "without s6",
        {"indicators": list(range(len(FEATURES) - 1))},
        "code_differs",
    ),
    ("c050_decimals", "decimals", "10", "11", {"sigfig": 11}, "code_equal"),
    ("c051_units", "units", "blank", "mg/L", {"units": "mg/L"}, "code_equal"),
    (
        "c060_outliers",
        "outlier handling",
        "none",
        "IQR",
        {"outlierMethod": "IQR", "outlierAction": "remove"},
        "no_code",
    ),
    ("c061_search", "hyperparameter search", "none", "grid", {"hyperparameterSearch": "grid"}, "no_code"),
    ("c999_base_c", "", "", "", {}, "base"),
]
UNCHANGED = [("kernel", "rbf", "no number"), ("gamma", "scale", "no number")]


def now():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def note(out, text):
    with open(out / "NOTEBOOK.txt", "a", encoding="utf-8") as f:
        f.write(f"{now()} {text}\n")


def run_case(request):
    """Send one run through the routes. Return (result or None, error, /run-code answer, file text)."""
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        with open(DATA, "rb") as handle:
            upload = client.post("/upload", data={"file": (handle, DATA.name)}, content_type="multipart/form-data")
        assert upload.status_code == 200, upload.get_json()
        prepared = client.post(
            "/preprocess",
            json={
                "indicators": request["indicators"],
                "predictors": request["predictors"],
                "stratify": 0,
                "outputType": "Regressor",
                "detectionLimitRule": "half",
            },
        )
        assert prepared.status_code == 200, prepared.get_json()
        started = client.post("/process", json=request)
        body = started.get_json() or {}
        result, error = None, None
        if started.status_code not in (200, 202) or "session_id" not in body:
            error = str(body.get("error") or body)
        else:
            for _ in range(4800):
                result = get_result(body["session_id"])
                if result is not None:
                    break
                time.sleep(0.25)
            if result is None:
                error = "the run did not finish"
            elif "error" in result:
                error, result = str(result["error"]), None
        answer = client.get("/run-code").get_json()
        got = client.get("/download/run_code.py")
        text = got.get_data(as_text=True) if got.status_code == 200 else None
        return result, error, answer, text


def code_scores(code):
    """Run the code in the folder of the data file and read the scores it prints."""
    here = os.getcwd()
    out = io.StringIO()
    try:
        os.chdir(DATA.parent)
        with contextlib.redirect_stdout(out):
            exec(compile(code, "run_code.py", "exec"), {"__name__": "__main__"})  # noqa: S102
    finally:
        os.chdir(here)
    scores = {}
    for line in out.getvalue().splitlines():
        label, value = line.rsplit(None, 1)
        scores[label.strip()] = float(value)
    return scores, out.getvalue()


def compare(result, scores):
    """Largest absolute difference between the scores of the application and of the code."""
    diffs = {label: abs(scores[label] - float(result[key])) for label, key in LABELS.items()}
    return max(diffs.values()), diffs


def changed_lines(base_code, code):
    diff = difflib.unified_diff(base_code.splitlines(), code.splitlines(), lineterm="", n=0)
    return [ln for ln in diff if ln[:1] in "+-" and ln[:3] not in ("+++", "---")]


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
    with open(out / "design.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "base value", "action"])
        for case, item, base, new, _change, expect in CASES:
            if item:
                w.writerow([item, base, f"{case}: {new} (expected {expect})"])
        for item, base, why in UNCHANGED:
            w.writerow([item, base, f"left unchanged: {why}"])
    note(out, "E11 run started")

    for case, _item, _base, _new, change, _expect in CASES:
        folder = cases_dir / case
        if (folder / "done.txt").exists():
            print(f"{now()} E11 {case} skipped (done)", flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        request = dict(BASE)
        request.update(change)
        (folder / "request.json").write_text(json.dumps(request, indent=1))
        result, error, answer, text = run_case(request)
        keep = {}
        if result is not None:
            keys = [*LABELS.values(), "trainscore", "train_n", "test_n", "model_params", "data_checks"]
            keep = {k: result.get(k) for k in keys}
        (folder / "result.json").write_text(json.dumps({"error": error, **keep}, indent=1, default=str))
        (folder / "run_code.json").write_text(json.dumps(answer, indent=1))
        record = {"case": case, "error": error, "code_shown": bool(answer.get("available")), "file": text is not None}
        if answer.get("available") and result is not None:
            (folder / "run_code.py").write_text(answer["code"], encoding="utf-8")
            scores, stdout = code_scores(answer["code"])
            (folder / "code_stdout.txt").write_text(stdout)
            worst, diffs = compare(result, scores)
            record.update(
                app={label: float(result[key]) for label, key in LABELS.items()},
                code=scores,
                max_abs_diff=worst,
                diffs=diffs,
                file_equals_page=text == answer["code"],
            )
        (folder / "compare.json").write_text(json.dumps(record, indent=1))
        (folder / "done.txt").write_text(now() + "\n")
        size = sum(p.stat().st_size for p in folder.iterdir())
        print(
            f"{now()} E11 {case} saved {size} bytes, code shown {record['code_shown']}, error {bool(error)}", flush=True
        )

    # Analysis
    recs = {c[0]: json.loads((cases_dir / c[0] / "compare.json").read_text()) for c in CASES}
    codes = {
        c[0]: (cases_dir / c[0] / "run_code.py").read_text(encoding="utf-8")
        for c in CASES
        if (cases_dir / c[0] / "run_code.py").exists()
    }
    bases = ["c000_base_a", "c001_base_b", "c999_base_c"]
    base_code = codes.get(bases[0], "")
    control_ok = all(b in codes and codes[b] == base_code and recs[b]["app"] == recs[bases[0]]["app"] for b in bases)
    # Negative control
    changed = base_code.replace("random_state=33)", "random_state=34)", 1)
    neg_scores, _ = code_scores(changed) if changed != base_code else ({}, "")
    base_result = json.loads((cases_dir / bases[0] / "result.json").read_text())
    neg_diff = compare(base_result, neg_scores)[0] if neg_scores else 0.0
    negative_ok = changed != base_code and neg_diff > TOLERANCE

    rows, failures = [], []
    for case, item, base, new, _change, expect in CASES:
        r = recs[case]
        n_changed = len(changed_lines(base_code, codes[case])) if case in codes else ""
        base_app, app = recs[bases[0]]["app"], r.get("app")
        # c050 shows one more decimal, so its scores equal the base scores within the pass rule.
        same_as_base = (
            app.keys() == base_app.keys() and all(abs(float(app[k]) - float(base_app[k])) <= TOLERANCE for k in app)
            if app
            else ""
        )
        if expect in ("base", "code_equal"):
            ok = r["code_shown"] and n_changed == 0 and r["max_abs_diff"] <= TOLERANCE and same_as_base is True
        elif expect == "code_differs":
            ok = r["code_shown"] and n_changed > 0 and r["max_abs_diff"] <= TOLERANCE and r["file_equals_page"]
        elif expect == "refused":
            ok = bool(r["error"]) and "seed" in r["error"].lower() and not r["code_shown"] and not r["file"]
        else:  # no_code
            answer = json.loads((cases_dir / case / "run_code.json").read_text())
            ok = not r["error"] and not r["code_shown"] and not r["file"] and bool(answer["reasons"])
        if not ok:
            failures.append(case)
        app_scores, code = r.get("app") or {}, r.get("code") or {}
        rows.append(
            [
                case,
                item,
                base,
                new,
                expect,
                "pass" if ok else "FAIL",
                r["code_shown"],
                n_changed,
                *(app_scores.get(label, "") for label in LABELS),
                *(code.get(label, "") for label in LABELS),
                r.get("max_abs_diff", ""),
                same_as_base,
                (r["error"] or "")[:160],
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
                "code shown",
                "code lines that differ from base",
                *(f"application {label}" for label in LABELS),
                *(f"code {label}" for label in LABELS),
                "largest absolute difference",
                "application scores equal base",
                "error",
            ]
        )
        w.writerows(rows)

    void = not (control_ok and negative_ok)
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    lines = [
        f"E11 RESULT {date} (UTC). One-at-a-time test of the code of a run.",
        f"Program commit {commit}, with {len(dirty.splitlines())} changed or new files in the working tree (env.json).",
        "Data: examples/diabetes.csv. Values: values.csv.",
        "",
        "Controls",
        f"  Three base runs, code text and application scores equal: {'pass' if control_ok else 'FAIL'}.",
        f"  Negative control, split seed 34 in the base code: largest absolute difference {neg_diff:.6g}, "
        f"reported as a difference: {'pass' if negative_ok else 'FAIL'}.",
        f"  Run status: {'VOID' if void else 'valid'}.",
        "",
        "Cases",
    ]
    for row in rows:
        diff = f"{row[14]:.3g}" if row[14] != "" else "no code"
        lines.append(
            f"  {row[0]:20s} {row[5]:4s} expected {row[4]:12s} code shown {str(row[6]):5s} "
            f"lines changed {str(row[7]):3s} largest difference {diff}"
        )
    lines += [
        "",
        f"Result: {len(rows) - len(failures)} of {len(rows)} cases agree with the expected responses."
        + (f" Cases that do not: {', '.join(failures)}." if failures else ""),
    ]
    (out / f"RESULT_{date}.txt").write_text("\n".join(lines) + "\n")
    note(out, f"E11 run finished: controls {'pass' if not void else 'FAIL'}, failures {failures or 'none'}")
    print("\n".join(lines))
    return 1 if (void or failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())

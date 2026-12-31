"""E6: one-at-a-time test of the warnings score_near_perfect and repeated_samples.

Purpose: check when the two warnings appear on each side of their limits (test R2 0.95, test
accuracy 0.99), and how often they appear on example files without a known leak.
Input: a table made here from numpy seed 20261222 and
the example files. Test: each case changes one item of the base case, and the test score
and data-check codes are compared with the expected responses. Output: cases/, design.csv, values.csv,
rate.csv, rate_summary.csv, env.json, NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e6_score_warnings.py --out <folder>
"""

import argparse
import csv
import hashlib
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

SEED = 20261222
CODES = ("score_near_perfect", "repeated_samples")


def now():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def base_frame(noise=0.6, sites=200, integer_sites=False, site_effect=False):
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    e = rng.normal(size=200)
    u = rng.normal(scale=5.0, size=200)
    effect = np.repeat(rng.normal(size=40), 5)
    number = np.repeat(np.arange(sites), 200 // sites)
    site = number if integer_sites else np.array([f"S{i:03d}" for i in number])
    frame.insert(0, "site", site)
    frame["y"] = effect + 0.05 * e if site_effect else 2 * frame.a + frame.b + noise * e
    return frame, u, rng


def run(frame, features, target, model, kind="Regressor", **kw):
    indicators = [frame.columns.get_loc(c) for c in features]
    predictors = [frame.columns.get_loc(target)]
    app.config["TESTING"] = True
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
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
        run_id = r.get_json()["session_id"]
        for _ in range(2400):
            result = get_result(run_id)
            if result is not None:
                return request, result
            time.sleep(0.25)
    raise RuntimeError("the run did not finish")


def values(result, kind):
    checks = result.get("data_checks") or {}
    findings = list(checks.get("blocking") or []) + list(checks.get("warnings") or [])
    codes = sorted(f["code"] for f in findings)
    columns = {f["code"]: f.get("columns") or [] for f in findings}
    score = result.get("valscore") if kind == "Regressor" else result.get("accuracy")
    return {
        "error": result.get("error", ""),
        "test_score": score,
        "train_score": result.get("trainscore", ""),
        "codes": codes,
        "repeated_columns": columns.get("repeated_samples", []),
    }


def cases():
    out = {}
    base, _u, _rng = base_frame()
    reg = dict(features=list("abc"), target="y", model="Linear", kind="Regressor", kw={"seedValue": 33})
    for name in ("c000_base_a", "c001_base_b"):
        out[name] = dict(frame=base, change="none", **reg)
    out["c010_low_noise"] = dict(frame=base_frame(noise=0.06)[0], change="noise 0.6 to 0.06", **reg)
    leak, u, _rng = base_frame()
    leak["p"] = leak.y / 2 + u
    leak["q"] = leak.y / 2 - u
    leak = leak[["site", "a", "b", "c", "p", "q", "y"]]
    out["c020_split_leak"] = dict(frame=leak, change="features p and q added", **{**reg, "features": list("abcpq")})
    out["c030_model_rf"] = dict(frame=base, change="model RF", **{**reg, "model": "RF"})
    square = base.copy()
    square.insert(4, "ysq", square.y**2)
    out["c031_rf_square"] = dict(
        frame=square,
        change="model RF and feature y squared",
        **{**reg, "model": "RF", "features": ["a", "b", "c", "ysq"]},
    )
    sites = base_frame(sites=40, site_effect=True)[0]
    out["c040_sites"] = dict(frame=sites, change="40 sites of 5 rows, y a site effect", **reg)
    out["c041_sites_group"] = dict(
        frame=sites,
        change="c040 with a group split on site",
        **{**reg, "kw": {"seedValue": 33, "splitMethod": "group", "splitColumn": 0}},
    )
    out["c042_sites_integer"] = dict(
        frame=base_frame(sites=40, site_effect=True, integer_sites=True)[0],
        change="c040 with whole-number sites",
        **reg,
    )
    cls = base.copy()
    cuts = cls.y.quantile([1 / 3, 2 / 3]).to_numpy()
    number = np.digitize(cls.y, cuts)
    cls["cls"] = np.array(["low", "mid", "high"])[number]
    cls = cls.drop(columns="y")
    clf = dict(features=list("abc"), target="cls", model="Logistic_classifier", kind="Classifier", kw={"seedValue": 33})
    out["c050_class_base"] = dict(frame=cls, change="target cls, Logistic_classifier", **clf)
    code = cls.copy()
    code.insert(4, "code", number + np.random.default_rng(SEED + 1).normal(scale=0.05, size=200))
    out["c051_class_code"] = dict(
        frame=code, change="c050 and feature class number with noise", **{**clf, "features": ["a", "b", "c", "code"]}
    )
    out["c999_base_c"] = dict(frame=base, change="none", **reg)
    return out


def rate_runs():
    examples = ROOT / "examples"
    penguins = pd.read_csv(examples / "penguins.csv").dropna().reset_index(drop=True)
    numeric = [c for c in penguins.columns if pd.api.types.is_numeric_dtype(penguins[c])]
    files = {"penguins": (penguins[numeric + ["species"]], "Classifier")}
    for name in ("iris", "wine", "breast_cancer"):
        files[name] = (pd.read_csv(examples / f"{name}.csv"), "Classifier")
    files["diabetes"] = (pd.read_csv(examples / "diabetes.csv"), "Regressor")
    models = {
        "Regressor": ("Linear", "RF", "gradient_boosting"),
        "Classifier": ("Logistic_classifier", "RF_classifier", "GradientBoosting_classifier"),
    }
    for name, (frame, kind) in files.items():
        for model in models[kind]:
            for seed in range(1, 6):
                yield name, frame, kind, model, seed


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

    all_cases = cases()
    base_csv = all_cases["c000_base_a"]["frame"].to_csv(index=False).encode()
    (out / "E6_base.csv").write_bytes(base_csv)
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
    for name, case in all_cases.items():
        folder = out / "cases" / name
        if (folder / "done.txt").exists():
            table[name] = json.loads((folder / "values.json").read_text())
            continue
        folder.mkdir(parents=True, exist_ok=True)
        case["frame"].to_csv(folder / "input.csv", index=False)
        request, result = run(
            case["frame"], case["features"], case["target"], case["model"], case["kind"], **case["kw"]
        )
        (folder / "request.json").write_text(json.dumps(request, indent=1, default=str))
        (folder / "result.json").write_text(json.dumps(result, indent=1, default=str))
        table[name] = values(result, case["kind"])
        (folder / "values.json").write_text(json.dumps(table[name], indent=1))
        (folder / "done.txt").write_text(now())
        note(f"{name} score {table[name]['test_score']} codes {','.join(table[name]['codes'])}")

    with (out / "design.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case", "change", "model", "features", "target"])
        for name, case in all_cases.items():
            writer.writerow([name, case["change"], case["model"], " ".join(case["features"]), case["target"]])
    with (out / "values.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case",
                "test_score",
                "train_score",
                "score_near_perfect",
                "repeated_samples",
                "repeated_columns",
                "codes",
                "error",
            ]
        )
        for name, v in table.items():
            writer.writerow(
                [
                    name,
                    v["test_score"],
                    v["train_score"],
                    "score_near_perfect" in v["codes"],
                    "repeated_samples" in v["codes"],
                    " ".join(v["repeated_columns"]),
                    " ".join(v["codes"]),
                    v["error"],
                ]
            )

    def score(name):
        return float(table[name]["test_score"])

    def has(name, code):
        return code in table[name]["codes"]

    def neither(name):
        return not has(name, CODES[0]) and not has(name, CODES[1])

    a, b, c = (table[n] for n in ("c000_base_a", "c001_base_b", "c999_base_c"))
    checks = [
        ("no case has an error", all(not v["error"] for v in table.values()), ""),
        ("control: the three base runs are equal", a == b == c, ""),
        ("negative control: low noise changes the test score", score("c010_low_noise") != score("c000_base_a"), ""),
        ("base: R2 below 0.95 and neither warning", score("c000_base_a") < 0.95 and neither("c000_base_a"), str(a)),
        (
            "c010: R2 at or above 0.95 with score_near_perfect and no repeated_samples",
            score("c010_low_noise") >= 0.95 and has("c010_low_noise", CODES[0]) and not has("c010_low_noise", CODES[1]),
            str(table["c010_low_noise"]),
        ),
        (
            "c020: R2 at or above 0.95 with score_near_perfect",
            score("c020_split_leak") >= 0.95 and has("c020_split_leak", CODES[0]),
            str(table["c020_split_leak"]),
        ),
        (
            "c030: R2 below 0.95 and neither warning",
            score("c030_model_rf") < 0.95 and neither("c030_model_rf"),
            str(table["c030_model_rf"]),
        ),
        (
            "c031: score_near_perfect if and only if R2 is at or above 0.95",
            (score("c031_rf_square") >= 0.95) == has("c031_rf_square", CODES[0]),
            str(table["c031_rf_square"]),
        ),
        (
            "c040: repeated_samples names column site",
            table["c040_sites"]["repeated_columns"] == ["site"],
            str(table["c040_sites"]),
        ),
        (
            "c041: no repeated_samples with a group split",
            not has("c041_sites_group", CODES[1]),
            str(table["c041_sites_group"]),
        ),
        (
            "c042: repeated_samples names the whole-number site column",
            table["c042_sites_integer"]["repeated_columns"] == ["site"],
            str(table["c042_sites_integer"]),
        ),
        (
            "c050: accuracy below 0.99 and neither warning",
            score("c050_class_base") < 0.99 and neither("c050_class_base"),
            str(table["c050_class_base"]),
        ),
        (
            "c051: accuracy at or above 0.99 with score_near_perfect",
            score("c051_class_code") >= 0.99 and has("c051_class_code", CODES[0]),
            str(table["c051_class_code"]),
        ),
    ]

    lines = [f"E6 result, {now()}, commit {commit}", ""]
    lines += [f"{'PASS' if ok else 'FAIL'}  {n}" + (f"  [{d}]" if d and not ok else "") for n, ok, d in checks]
    lines += ["", "Scores: " + ", ".join(f"{n} {v['test_score']}" for n, v in table.items())]

    if not args.no_rate:
        rate_path = out / "rate.csv"
        done = set()
        if rate_path.exists():
            with rate_path.open(encoding="utf-8") as handle:
                done = {(r["file"], r["model"], r["seed"]) for r in csv.DictReader(handle)}
        else:
            rate_path.write_text(
                "file,model,seed,test_score,score_near_perfect,repeated_samples,error\n", encoding="utf-8"
            )
        for name, frame, kind, model, seed in rate_runs():
            if (name, model, str(seed)) in done:
                continue
            _request_sent, result = run(frame, list(frame.columns[:-1]), frame.columns[-1], model, kind, seedValue=seed)
            v = values(result, kind)
            with rate_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    f"{name},{model},{seed},{v['test_score']},{CODES[0] in v['codes']},{CODES[1] in v['codes']},{str(v['error'])[:80]}\n"
                )
        rate = pd.read_csv(rate_path)
        summary = (
            rate.groupby("file")
            .agg(
                runs=("seed", "size"),
                score_near_perfect=("score_near_perfect", "sum"),
                repeated_samples=("repeated_samples", "sum"),
                lowest_score=("test_score", "min"),
                highest_score=("test_score", "max"),
            )
            .reset_index()
        )
        summary.to_csv(out / "rate_summary.csv", index=False)
        lines += ["", "Rate on the example files (runs with the warning of runs):"]
        lines += [
            f"  {r.file}: score_near_perfect {int(r.score_near_perfect)} of {int(r.runs)}, repeated_samples {int(r.repeated_samples)} of {int(r.runs)}, test score {r.lowest_score} to {r.highest_score}"
            for r in summary.itertuples()
        ]
        lines += [
            f"  all files: score_near_perfect {int(rate.score_near_perfect.sum())} of {len(rate)}, repeated_samples {int(rate.repeated_samples.sum())} of {len(rate)}, errors {int(rate.error.notna().sum())}"
        ]
    lines += ["", "Files: design.csv, values.csv, rate.csv, rate_summary.csv, env.json, NOTEBOOK.txt, cases/<case>/."]
    text = "\n".join(lines)
    (out / f"RESULT_{now()[:10]}.txt").write_text(text + "\n", encoding="utf-8")
    note("finished, " + ("all checks passed" if all(ok for _n, ok, _d in checks) else "a check failed"))
    print(text)
    sys.exit(0 if all(ok for _n, ok, _d in checks) else 1)


if __name__ == "__main__":
    main()

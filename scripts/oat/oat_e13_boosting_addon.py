"""E13: one-at-a-time test of the LightGBM and CatBoost models of the boosting add-on.

Purpose: check that each setting of LightGBM and CatBoost reaches the model, and that a model
file gives the predictions of the run on an installation without the library.
Input: a table made here from numpy seed 20261224.
Test: each case changes one item of the base case of its library, and the results are
compared with the expected responses. Output: cases/, design.csv, values.csv, env.json, NOTEBOOK.txt,
RESULT_<date>.txt.
Run: python scripts/oat/oat_e13_boosting_addon.py --out <folder>
Needs the boosting add-on: pip install -r requirements/boost.txt
"""

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import uuid
import zipfile
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DIGITERRA_ALLOW_BUNDLE_IMPORT", "1")

from app import app  # noqa: E402
from python_scripts.reporting import artifact  # noqa: E402
from scripts.oat.oat_e8_test_row_results import start  # noqa: E402

SEED = 20261224
FEATURES = list("abcd")
FILES = ("test_row_predictions.csv", "model_performance.xlsx")
MODEL = {"L": ("LightGBM", "LightGBM_classifier"), "C": ("CatBoost", "CatBoost_classifier")}


def now():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def base_frame(noise=0.5):
    rng = np.random.default_rng(SEED)
    frame = pd.DataFrame(rng.normal(size=(300, 4)), columns=FEATURES)
    e = rng.normal(size=300)
    frame["y"] = 2 * frame.a + 2 * np.sin(2 * frame.b) + frame.c * frame.d + noise * e
    cuts = frame.y.quantile([1 / 3, 2 / 3]).to_numpy()
    frame["cls"] = np.array(["low", "mid", "high"])[np.digitize(frame.y, cuts)]
    return frame


def cases():
    """Case name -> what the case changes. `params` goes to estimatorParams."""
    out = {}

    def add(name, change, params=None, frame=None, target="y", kw=None, expect="differ", compare=None):
        library = name[0]
        classifier = target == "cls"
        out[name] = dict(
            change=change,
            params=params or {},
            frame=frame,
            target=target,
            model=MODEL[library][1 if classifier else 0],
            kind="Classifier" if classifier else "Regressor",
            kw=kw or {},
            expect=expect,
            compare=compare or f"{library}000_base_a",
        )

    low = base_frame(noise=0.05)
    add("L000_base_a", "none", expect="base")
    add("L001_base_b", "none", expect="equal")
    add("L010_n_estimators", "n_estimators 100 to 110", {"n_estimators": 110})
    add("L011_learning_rate", "learning_rate 0.1 to 0.11", {"learning_rate": 0.11})
    add("L012_num_leaves_up", "num_leaves 31 to 34", {"num_leaves": 34}, expect="equal")
    add("L013_num_leaves_down", "num_leaves 31 to 7", {"num_leaves": 7})
    add("L014_min_child", "min_child_samples 20 to 22", {"min_child_samples": 22})
    add("L015_reg_lambda", "reg_lambda 0 to 1", {"reg_lambda": 1.0})
    add("L016_subsample", "subsample 1.0 to 0.9, subsample_freq 0", {"subsample": 0.9}, expect="equal")
    add("L017_subsample_freq", "subsample 0.9 and subsample_freq 1", {"subsample": 0.9, "subsample_freq": 1})
    add("L018_colsample", "colsample_bytree 1.0 to 0.7", {"colsample_bytree": 0.7})
    add("L019_max_depth", "max_depth -1 to 3", {"max_depth": 3})
    add("L020_objective", "objective regression to huber", {"objective": "huber"})
    add("L030_cores", "n_jobs 1 to 2", {"n_jobs": 2}, expect="equal")
    add("L040_seed", "seed 33 to 34", kw={"seedValue": 34})
    add("L041_scaler", "standard scaler to none", kw={"scaler": "none"}, expect="record")
    add("L050_low_noise", "noise 0.5 to 0.05", frame=low)
    add("L060_class", "target cls, LightGBM_classifier", target="cls", expect="class")
    add("L070_unknown_name", "estimatorParams leaves 5", {"leaves": 5}, expect="error")
    add("L071_objective_other", "objective poisson", {"objective": "poisson"}, expect="error")
    add("L999_base_c", "none", expect="equal")

    add("C000_base_a", "none", expect="base")
    add("C001_base_b", "none", expect="equal")
    add("C010_iterations", "iterations 1000 to 1100", {"iterations": 1100})
    add("C011_learning_rate", "learning_rate blank to 0.05", {"learning_rate": 0.05})
    add("C012_depth", "depth 6 to 7", {"depth": 7})
    add("C013_l2_leaf_reg", "l2_leaf_reg blank to 3", {"l2_leaf_reg": 3.0})
    add("C014_l2_leaf_reg_up", "l2_leaf_reg 3 to 3.3", {"l2_leaf_reg": 3.3}, compare="C013_l2_leaf_reg")
    add("C015_random_strength", "random_strength 1 to 1.1", {"random_strength": 1.1})
    add("C016_border_count", "border_count 254 to 280", {"border_count": 280}, expect="equal")
    add("C017_loss", "loss_function RMSE to MAE", {"loss_function": "MAE"})
    # Added after run 1, where C016 left every prediction unchanged: the base
    # table has 240 training rows, so each feature has fewer than 254 values to split between.
    add("C018_border_count_down", "border_count 254 to 32 (added after run 1)", {"border_count": 32})
    add("C030_cores", "n_jobs 1 to 2", {"n_jobs": 2}, expect="equal")
    add("C040_seed", "seed 33 to 34", kw={"seedValue": 34})
    add("C041_scaler", "standard scaler to none", kw={"scaler": "none"}, expect="record")
    add("C050_low_noise", "noise 0.5 to 0.05", frame=low)
    add("C060_class", "target cls, CatBoost_classifier", target="cls", expect="class")
    add("C070_unknown_name", "estimatorParams trees 5", {"trees": 5}, expect="error")
    add("C071_loss_other", "loss_function Poisson", {"loss_function": "Poisson"}, expect="error")
    add("C999_base_c", "none", expect="equal")
    return out


MODEL_FILE_CASES = ("L000_base_a", "C000_base_a", "C013_l2_leaf_reg", "L060_class", "C060_class")


def predict(client, rows: bytes):
    answer = client.post("/predict", data={"predictFile": (io.BytesIO(rows), "new.csv")})
    assert answer.status_code == 200, answer.get_json()
    return next(iter(answer.get_json()["predictions_preview"].values()))


def open_and_predict(model_zip: bytes, rows: bytes, without_libraries: bool):
    """A new session opens the model file and predicts. Optionally no import of either library works."""
    saved = {name: sys.modules.get(name, "absent") for name in ("lightgbm", "catboost")}
    if without_libraries:
        for name in saved:
            sys.modules[name] = None
    try:
        with app.test_client() as client:
            client.set_cookie("digiterra_session", uuid.uuid4().hex)
            answer = client.post("/import-bundle", data={"bundle": (io.BytesIO(model_zip), "model.zip")})
            assert answer.status_code == 200, answer.get_json()
            return predict(client, rows)
    finally:
        for name, module in saved.items():
            if module == "absent":
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def run(name, case, base):
    frame = case["frame"] if case["frame"] is not None else base
    app.config["TESTING"] = True
    extra = {}
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        request, result = start(
            client,
            frame,
            FEATURES,
            case["target"],
            case["model"],
            case["kind"],
            modelingMode="advanced",
            estimatorParams=case["params"],
            **case["kw"],
        )
        files = {}
        for file_name in FILES:
            answer = client.get(f"/download/{file_name}")
            if answer.status_code == 200:
                files[file_name] = answer.data
        if result.get("error"):
            extra["model_after_error"] = client.get("/export-bundle").status_code
        if name in MODEL_FILE_CASES and not result.get("error"):
            rows = base[FEATURES].iloc[:12].to_csv(index=False).encode()
            exported = client.get("/export-bundle")
            assert exported.status_code == 200, exported.get_json()
            files["model.zip"] = exported.data
            skops_bytes = zipfile.ZipFile(io.BytesIO(exported.data)).read("model.skops")
            import skops.io as sio

            asked = sorted(sio.get_untrusted_types(data=skops_bytes))
            model = artifact.loads(skops_bytes)["model"]
            extra["model_file"] = {
                "first_session": predict(client, rows),
                "second_session": open_and_predict(exported.data, rows, without_libraries=False),
                "without_libraries": open_and_predict(exported.data, rows, without_libraries=True),
                "library_types_named": [t for t in asked if t.startswith(("lightgbm", "catboost"))],
                "agreement": getattr(model, "agreement_", None),
                "learning_rate_": getattr(model, "learning_rate_", None),
                "library_": getattr(model, "library_", None),
            }
    return request, result, files, extra


def values(result, files, extra, kind):
    rows = files.get("test_row_predictions.csv")
    out = {
        "error": result.get("error") or "",
        "test_score": result.get("valscore") if kind == "Regressor" else result.get("accuracy"),
        "rows_md5": hashlib.md5(rows).hexdigest() if rows else "",
        "model_params": result.get("model_params") or {},
        **extra,
    }
    if rows and kind == "Regressor":
        table = pd.read_csv(io.BytesIO(rows))
        measured, predicted = table.iloc[:, 1].to_numpy(float), table.iloc[:, 2].to_numpy(float)
        out["r2_from_file"] = float(1 - ((measured - predicted) ** 2).sum() / ((measured - measured.mean()) ** 2).sum())
        out["predicted"] = {int(r): float(p) for r, p in zip(table.iloc[:, 0], predicted, strict=True)}
    return out


def input_check(case, value, base_params):
    """The settings of the run contain the case value of each changed setting and the base value of the rest."""
    params = value["model_params"]
    wrong = [k for k, v in case["params"].items() if params.get(k) != v]
    drifted = [
        k for k, v in base_params.items() if k not in case["params"] and k != "random_state" and params.get(k) != v
    ]
    return not wrong and not drifted, wrong + drifted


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
    base = base_frame()
    base_csv = base.to_csv(index=False).encode()
    (out / "E13_base.csv").write_bytes(base_csv)
    env = {
        "commit": commit,
        "working_tree_changed": dirty,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "base_md5": hashlib.md5(base_csv).hexdigest(),
    }
    for package in ("numpy", "scikit-learn", "lightgbm", "catboost", "skops"):
        env[package] = metadata.version(package)
    (out / "env.json").write_text(json.dumps(env, indent=1))
    note(f"start, commit {commit}, working tree changed {dirty}")

    all_cases = cases()
    table = {}
    for name, case in all_cases.items():
        folder = out / "cases" / name
        if (folder / "done.txt").exists():
            table[name] = json.loads((folder / "values.json").read_text())
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if case["frame"] is not None:
            case["frame"].to_csv(folder / "input.csv", index=False)
        request, result, files, extra = run(name, case, base)
        (folder / "request.json").write_text(json.dumps(request, indent=1, default=str))
        (folder / "result.json").write_text(json.dumps(result, indent=1, default=str))
        for file_name, content in files.items():
            (folder / file_name).write_bytes(content)
        if "model_file" in extra:
            (folder / "predictions.json").write_text(json.dumps(extra["model_file"], indent=1, default=str))
        table[name] = values(result, files, extra, case["kind"])
        (folder / "values.json").write_text(json.dumps(table[name], indent=1, default=str))
        (folder / "done.txt").write_text(now())
        note(f"{name} score {table[name]['test_score']} error {table[name]['error'][:80]!r}")

    # --- Comparison with the expected responses -------------------------------------------------
    lines, failed, design, value_rows = [], [], [], []

    def check(name, passed, text):
        lines.append(f"  {'pass' if passed else 'FAIL'}  {name}: {text}")
        if not passed:
            failed.append(name)

    void = []
    for library in "LC":
        trio = [table[f"{library}{n}"] for n in ("000_base_a", "001_base_b", "999_base_c")]
        same = len({(t["test_score"], t["rows_md5"]) for t in trio}) == 1 and trio[0]["rows_md5"] != ""
        check(f"{library} controls", same, f"three base runs, score {trio[0]['test_score']}, md5 {trio[0]['rows_md5']}")
        low = table[f"{library}050_low_noise"]
        negative = low["test_score"] != trio[0]["test_score"]
        check(f"{library} negative control", negative, f"low noise score {low['test_score']}")
        if not same or not negative:
            void.append(library)
        independent = abs(trio[0]["r2_from_file"] - float(trio[0]["test_score"])) <= 0.0005
        check(
            f"{library}000 independent R2",
            independent,
            f"R2 from the file rows {trio[0]['r2_from_file']:.6f}, reported {trio[0]['test_score']}",
        )

    for name, case in all_cases.items():
        value = table[name]
        reference = table[case["compare"]]
        base_params = table[f"{name[0]}000_base_a"]["model_params"]
        ok_input, items = (True, []) if case["expect"] in ("error", "class") else input_check(case, value, base_params)
        design.append(
            {
                "case": name,
                "model": case["model"],
                "change": case["change"],
                "compared_with": case["compare"],
                "expected": case["expect"],
            }
        )
        difference = ""
        if (
            value.get("predicted")
            and reference.get("predicted")
            and set(value["predicted"]) == set(reference["predicted"])
        ):
            difference = max(abs(value["predicted"][k] - reference["predicted"][k]) for k in value["predicted"])
        value_rows.append(
            {
                "case": name,
                "test_score": value["test_score"],
                "rows_md5": value["rows_md5"],
                "largest_prediction_difference": difference,
                "input_check": "ok" if ok_input else "mismatch " + " ".join(items),
                "error": value["error"],
            }
        )
        if case["expect"] in ("base",) or name.endswith(("001_base_b", "999_base_c", "050_low_noise")):
            continue
        if not ok_input:
            check(name, False, f"input check: {items}")
            continue
        if case["expect"] == "differ":
            check(
                name,
                value["rows_md5"] not in ("", reference["rows_md5"]),
                f"score {value['test_score']}, {case['change']}",
            )
        elif case["expect"] == "equal":
            check(name, value["rows_md5"] == reference["rows_md5"], f"score {value['test_score']}, {case['change']}")
        elif case["expect"] == "record":
            lines.append(
                f"  record {name}: score {value['test_score']} (base {reference['test_score']}), largest "
                f"difference of a prediction {difference:.3g}"
            )
        elif case["expect"] == "class":
            score = float(value["test_score"] or 0)
            check(name, score > 0.5, f"test accuracy {value['test_score']}")
        elif case["expect"] == "error":
            setting = next(iter(case["params"]))
            word = str(case["params"][setting]) if setting in base_params else setting
            named = word.lower() in value["error"].lower()
            check(name, named and value.get("model_after_error") != 200, f"message: {value['error'][:150]}")

    blank, typed = table["C000_base_a"]["model_file"], table["C013_l2_leaf_reg"]["model_file"]
    check(
        "C013 learning rate",
        abs(typed["learning_rate_"] - 0.03) < 1e-6 and blank["learning_rate_"] > 0.03,
        f"learning_rate_ {typed['learning_rate_']:.4f} with l2_leaf_reg typed, {blank['learning_rate_']:.4f} with both blank",
    )
    for name in MODEL_FILE_CASES:
        if name == "C013_l2_leaf_reg":
            continue
        record = table[name]["model_file"]
        same = record["first_session"] == record["second_session"] == record["without_libraries"]
        check(
            f"{name} model file",
            same and not record["library_types_named"] and len(record["first_session"]) > 0,
            f"{len(record['first_session'])} predictions equal in three sessions, one of the three without the "
            f"libraries, {record['library_']}, difference from the library on the training rows {record['agreement']}",
        )

    for path, rows in ((out / "design.csv", design), (out / "values.csv", value_rows)):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    date = datetime.now(UTC).strftime("%Y-%m-%d")
    head = [
        f"E13 RESULT {date} (UTC). Commit {commit}, working tree changed {dirty}.",
        f"Python {env['python']}, scikit-learn {env['scikit-learn']}, LightGBM {env['lightgbm']}, "
        f"CatBoost {env['catboost']}, {env['platform']}.",
        f"Cases: {len(all_cases)}. Checks: {len([x for x in lines if x.startswith(('  pass', '  FAIL'))])}, "
        f"failed: {len(failed)}.",
        "VOID: " + ", ".join(void) if void else "Controls passed for both libraries.",
        "Values of every case: values.csv. Changes: design.csv. Files of each case: cases/<case>/.",
        "",
    ]
    (out / f"RESULT_{date}.txt").write_text("\n".join(head + lines) + "\n", encoding="utf-8")
    note(f"end, {len(failed)} failed checks{', VOID ' + ' '.join(void) if void else ''}")
    print("\n".join(head + lines))
    return 1 if failed or void else 0


if __name__ == "__main__":
    raise SystemExit(main())

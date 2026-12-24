"""E16: one-at-a-time (OAT) test of TabICL 2, the pretrained model of the optional install.

Purpose: show that the setting of TabICL changes a run, that a seed repeats a run, that a value
outside its range and a table above the row limit stop the run with a message, that the note on
the training rows follows the model, and that the model file reads back to the same predictions.
Input: none. The script writes the base file (numpy seed 20261224). The tabicl package and PyTorch
must be installed, and the weights file must be on the computer or downloadable.
Test: the plan is scripts/oat/E16_PLAN.txt. Three base runs and the cases that design.csv lists.
Output: <out>/cases/<case>/ with every response and file, design.csv, values.csv, comparison.csv,
env.json, NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e16_tabicl.py --out <folder>   (about 5 minutes)
"""

import argparse
import csv
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import uuid
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oat_e1_features as e1  # noqa: E402

EXP = "E16"
FEATURES, TARGET, CLASS_TARGET = [0, 1, 2], [3], [4]

# name, kind, item, base value, case value, changes to the request
DESIGN = [
    ("c000_base_a", "base", "", "", "", {}),
    ("c001_base_b", "base", "", "", "", {}),
    ("c010_n_estimators_9", "case", "n_estimators", 8, 9, {"params": {"n_estimators": 9}}),
    ("c011_n_estimators_8.8", "case", "n_estimators", 8, 8.8, {"params": {"n_estimators": 8.8}}),
    ("c012_n_estimators_33", "case", "n_estimators", 8, 33, {"params": {"n_estimators": 33}}),
    ("c013_n_estimators_2", "case", "n_estimators", 8, 2, {"params": {"n_estimators": 2}}),
    ("c020_seed", "case", "seedValue", 33, 37, {"seed": 37}),
    ("c030_rows_264", "case", "rows of the file", 240, 264, {"rows": 264}),
    ("c040_rows_6400", "case", "rows of the file", 240, 6400, {"rows": 6400}),
    ("c050_model_rf", "case", "model", "TabICL", "RF", {"model": "RF"}),
    ("c060_model_torchmlp", "case", "model", "TabICL", "TorchMLP", {"model": "TorchMLP"}),
    (
        "c070_classifier",
        "case",
        "target and model",
        "y, TabICL",
        "cls, TabICL_classifier",
        {"model": "TabICL_classifier", "classifier": True},
    ),
    ("c999_base_c", "base", "", "", "", {}),
]


def csv_text(rows: int = 240) -> str:
    import numpy as np

    rng = np.random.default_rng(20261224)
    x = rng.normal(size=(rows, 3))
    y = 2 * x[:, 0] + np.sin(2 * x[:, 1]) + 0.3 * rng.normal(size=rows)
    low, high = np.quantile(y, [1 / 3, 2 / 3])
    cls = np.where(y < low, "low", np.where(y < high, "middle", "high"))
    lines = ["a,b,c,y,cls"]
    lines += [f"{a:.6f},{b:.6f},{c:.6f},{t:.6f},{k}" for (a, b, c), t, k in zip(x, y, cls, strict=True)]
    return "\n".join(lines) + "\n"


def new_rows_text(text: str) -> str:
    rows = text.splitlines()
    return "\n".join(",".join(line.split(",")[:3]) for line in rows[:11]) + "\n"


def request(change: dict) -> dict:
    classifier = bool(change.get("classifier"))
    return dict(
        hyperparameters={},
        nonreq=False,
        estimatorParams=dict(change.get("params") or {}),
        scaler="standard",
        units="",
        sigfig=6,
        seedValue=change.get("seed", 33),
        testSize="0.20",
        stratifyBool=False,
        dropMissing="none",
        imputeStrategy="none",
        dropZero="none",
        quantileBinDict={"quantile": 0, "bin": 0, "binsLabel": ""},
        useTransformer="No",
        transformerCols=[],
        filename="E16_base.csv",
        crossValidationType="None",
        modelingMode="advanced",
        indicators=FEATURES,
        predictors=CLASS_TARGET if classifier else TARGET,
        models=change.get("model", "TabICL"),
    )


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out", required=True, help="folder for the outputs of this run")
    args = parser.parse_args()
    repo, out = Path(args.repo).resolve(), Path(args.out).resolve()
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    support = Path(tempfile.mkdtemp(prefix="digiterra_E16_support_"))
    os.environ["DIGITERRA_APP_SUPPORT_DIR"] = str(support)
    os.environ["DIGITERRA_OUTPUT_DIR"] = str(support / "user_visualizations")
    os.environ["DIGITERRA_ALLOW_BUNDLE_IMPORT"] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    # The SHAP plot is not part of this experiment (E16_PLAN.txt). The limit leaves the plot out.
    os.environ["DIGITERRA_SHAP_MAX_SECONDS"] = "1"
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import warnings

    warnings.filterwarnings("ignore")
    import importlib.metadata

    import sklearn
    import torch

    from core.flask_app import app
    from python_scripts.nn import tabicl_models
    from python_scripts.preprocessing.progress_tracker import get_result

    app.config["TESTING"] = True

    def note(text):
        line = f"{e1.utc()}  {EXP}  {text}"
        with open(out / "NOTEBOOK.txt", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    def git(*a):
        try:
            return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
        except OSError:
            return ""

    base_text = csv_text()
    new_rows = new_rows_text(base_text)
    (out / "E16_base.csv").write_text(base_text, encoding="utf-8", newline="")
    (out / "E16_new_rows.csv").write_text(new_rows, encoding="utf-8", newline="")
    env = {
        "experiment": EXP,
        "started_utc": e1.utc(),
        "commit": git("rev-parse", "HEAD"),
        "working_tree_changed": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "tabicl": importlib.metadata.version("tabicl"),
        "weights_revision": tabicl_models.WEIGHTS_REVISION,
        "weights_expected": {task: list(info) for task, info in tabicl_models.WEIGHTS_FILES.items()},
        "weights_found_sha256": {
            task: tabicl_models._sha256(tabicl_models.weights_file(task)) for task in tabicl_models.WEIGHTS_FILES
        },
        "platform": platform.platform(),
        "machine": platform.machine(),
        "E16_base_md5": e1.md5(base_text.encode()),
        "E16_new_rows_md5": e1.md5(new_rows.encode()),
    }
    (out / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    note(
        f"start. commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}, "
        f"python {env['python']}, scikit-learn {env['scikit_learn']}, torch {env['torch']}, "
        f"tabicl {env['tabicl']}, {env['platform']}"
    )

    with open(out / "design.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "kind", "item", "base value", "case value"])
        for name, kind, item, base_value, case_value, _change in DESIGN:
            w.writerow([name, kind, item, base_value, case_value])

    outcomes = {}
    for name, _kind, _item, _base_value, _case_value, change in DESIGN:
        case_dir = cases_dir / name
        if (case_dir / "done.txt").exists():
            note(f"{name}: finished in an earlier start, skipped")
            outcomes[name] = read_json(case_dir / "outcome.json") or {}
            continue
        text = csv_text(change["rows"]) if "rows" in change else base_text
        output_type = "Classifier" if change.get("classifier") else "Regressor"
        got = e1.run_case(app, get_result, case_dir, text, "half", request(change), output_type, new_rows)
        outcome = {"failed_step": got.get("failed_step"), "error": got.get("error")}
        e1.dump(case_dir, "outcome.json", outcome)
        size = sum(p.stat().st_size for p in case_dir.iterdir())
        (case_dir / "done.txt").write_text(e1.utc(), encoding="utf-8")
        outcomes[name] = outcome
        note(f"{name}: saved {size} bytes, failed step {outcome['failed_step']}")

    values = {name: e1.case_values(cases_dir / name)[0] for name, *_ in DESIGN}
    keys = sorted({k for v in values.values() for k in v})
    with open(out / "values.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key"] + [n for n, *_ in DESIGN])
        for k in keys:
            w.writerow([k] + [values[n].get(k, "") for n, *_ in DESIGN])

    def differing(a, b):
        return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))

    def predictions_differ(name):
        return [k for k in differing(values[name], base) if k.startswith("pred|")]

    def codes(name):
        return values[name].get("note|data_check_codes", "").split()

    base = values["c000_base_a"]
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), str(detail)))

    check("base case finished with predictions", outcomes["c000_base_a"]["failed_step"] is None and len(base) > 30)
    for other in ("c001_base_b", "c999_base_c"):
        d = differing(base, values[other])
        check(f"control: c000_base_a equals {other} ({len(base)} values)", not d, f"{len(d)} values differ {d[:5]}")
    check("negative control: c020_seed changes a prediction", predictions_differ("c020_seed"))
    controls_ok = all(ok for _n, ok, _d in checks)

    def message(name, code):
        result = read_json(cases_dir / name / "result.json") or {}
        warnings_ = (result.get("data_checks") or {}).get("warnings") or []
        return next((w.get("message", "") for w in warnings_ if w.get("code") == code), "")

    # A table with 3 feature columns has 6 distinct passes, so 8 and 9 passes are one model.
    check(
        "c010: 9 passes give the predictions of 8 passes on a table with 3 feature columns",
        outcomes["c010_n_estimators_9"]["failed_step"] is None and not predictions_differ("c010_n_estimators_9"),
        predictions_differ("c010_n_estimators_9")[:5],
    )
    for name in ("c013_n_estimators_2", "c030_rows_264"):
        check(
            f"{name}: a prediction for the new rows differs from the base case",
            outcomes[name]["failed_step"] is None and predictions_differ(name),
            outcomes[name],
        )
    for name in ("c011_n_estimators_8.8", "c012_n_estimators_33"):
        stopped = outcomes[name]
        check(
            f"{name}: the run stops and the message names n_estimators",
            stopped["failed_step"] == "training" and "n_estimators" in str(stopped["error"]),
            stopped,
        )
    stopped = outcomes["c040_rows_6400"]
    check(
        "c040: the run stops and the message states 5,120 training rows and the limit 5,000",
        stopped["failed_step"] == "training"
        and "5,120 training rows" in str(stopped["error"])
        and "5,000 training rows" in str(stopped["error"]),
        stopped,
    )
    check(
        "base: tabicl_training_rows is present and states 192 training rows",
        "192 training rows" in message("c000_base_a", "tabicl_training_rows"),
        codes("c000_base_a"),
    )
    check(
        "c030: tabicl_training_rows states 211 training rows",
        "211 training rows" in message("c030_rows_264", "tabicl_training_rows"),
        message("c030_rows_264", "tabicl_training_rows"),
    )
    check(
        "c050: tabicl_training_rows is absent for RF",
        outcomes["c050_model_rf"]["failed_step"] is None and "tabicl_training_rows" not in codes("c050_model_rf"),
        codes("c050_model_rf"),
    )
    check(
        "c060: TorchMLP has network_small_table and no tabicl_training_rows",
        outcomes["c060_model_torchmlp"]["failed_step"] is None
        and "tabicl_training_rows" not in codes("c060_model_torchmlp")
        and "network_small_table" in codes("c060_model_torchmlp"),
        codes("c060_model_torchmlp"),
    )
    class_result = read_json(cases_dir / "c070_classifier" / "result.json") or {}
    try:
        accuracy = float(class_result.get("accuracy"))
    except (TypeError, ValueError):
        accuracy = None
    check(
        "c070: the classifier finishes with a test accuracy above 0.5 and the note",
        accuracy is not None and accuracy > 0.5 and "tabicl_training_rows" in codes("c070_classifier"),
        f"accuracy {accuracy}, codes {codes('c070_classifier')}",
    )

    # The model file of the base case: its types, and its predictions after it is read again.
    bundle_path = cases_dir / "c000_base_a" / "bundle.zip"
    asked, again, model_bytes, held = [], None, 0, None
    if bundle_path.exists():
        import skops.io as sio

        from python_scripts.reporting import artifact as artifact_

        with zipfile.ZipFile(bundle_path) as z:
            model_data = z.read("model.skops")
        asked = sorted(sio.get_untrusted_types(data=model_data))
        model_bytes = len(model_data)
        held = artifact_.training_rows_held(artifact_.loads(model_data))
        with app.test_client() as client:
            client.set_cookie("digiterra_session", uuid.uuid4().hex)
            r = client.post(
                "/import-bundle",
                data={"bundle": (io.BytesIO(bundle_path.read_bytes()), "bundle.zip")},
                content_type="multipart/form-data",
            )
            if r.status_code == 200:
                r = client.post(
                    "/predict",
                    data={"predictFile": (io.BytesIO(new_rows.encode()), "E16_new_rows.csv")},
                    content_type="multipart/form-data",
                )
                again = (r.get_json(silent=True) or {}).get("predictions_preview")
            e1.dump(
                out,
                "bundle_reload.json",
                {
                    "status": r.status_code,
                    "types": asked,
                    "model_skops_bytes": model_bytes,
                    "training_rows_held": held,
                    "predictions": again,
                },
            )
    from python_scripts.reporting import artifact

    network_types = [t for t in asked if t.startswith("python_scripts.nn.")]
    check(
        "model file: every type is on the allowed list, the one type of python_scripts.nn is "
        "PretrainedTabICLRegressor, none is of tabicl or PyTorch",
        asked
        and not [t for t in asked if t not in artifact.TRUSTED_TYPES]
        and network_types == ["python_scripts.nn.tabicl_models.PretrainedTabICLRegressor"]
        and not [t for t in asked if t.startswith(("torch", "tabicl"))],
        asked,
    )
    check(
        f"model file: model.skops has {model_bytes:,} bytes, below 10 MB, so the weights (114 MB) are not inside",
        0 < model_bytes < 10_000_000,
        model_bytes,
    )
    check("model file: the model read from the file keeps 192 training rows", (held or {}).get("rows") == 192, held)
    first = (read_json(cases_dir / "c000_base_a" / "predict_response.json") or {}).get("body") or {}
    check(
        "model file: read again in a new session, it predicts the values of the base case",
        again is not None and again == first.get("predictions_preview"),
        again,
    )

    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "failed step", "test score", "values that differ from base", "predictions that differ"])
        for name, *_ in DESIGN:
            w.writerow(
                [
                    name,
                    outcomes[name].get("failed_step") or "",
                    values[name].get("metric|valscore", ""),
                    len(differing(values[name], base)),
                    len(predictions_differ(name)),
                ]
            )

    passed = sum(1 for _n, ok, _d in checks if ok)
    date = e1.utc()[:10]
    lines = [
        f"{EXP} RESULT {date} (UTC). Plan: scripts/oat/E16_PLAN.txt.",
        f"Program: commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}. "
        f"Python {env['python']}, scikit-learn {env['scikit_learn']}, torch {env['torch']}, tabicl {env['tabicl']}, "
        f"{env['platform']}.",
        f"Weights: revision {env['weights_revision'][:12]}, SHA-256 found equal to expected: "
        f"{all(env['weights_found_sha256'][t] == env['weights_expected'][t][1] for t in env['weights_expected'])}.",
        f"Data: E16_base.csv md5 {env['E16_base_md5']}, E16_new_rows.csv md5 {env['E16_new_rows_md5']}.",
        f"Cases: {len(DESIGN)}. Compared values in the base case: {len(base)}.",
        f"Controls passed: {controls_ok}. A run with a failed control is void.",
        f"Checks passed: {passed} of {len(checks)}.",
        "",
    ]
    lines += [f"{'PASS' if ok else 'FAIL'}  {n}" + (f"  [{d}]" if d and not ok else "") for n, ok, d in checks]
    lines += ["", "Test score of each case (R2, or accuracy for c070):"]
    lines += [f"  {n}: {values[n].get('metric|valscore', 'no score')}" for n, *_ in DESIGN if n != "c070_classifier"]
    lines += [f"  c070_classifier: accuracy {accuracy}"]
    lines += ["", "Files: design.csv, values.csv, comparison.csv, env.json, NOTEBOOK.txt, cases/<case>/."]
    (out / f"RESULT_{date}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    note(f"end. controls passed {controls_ok}. checks passed {passed} of {len(checks)}")
    print("\n".join(lines))
    return 0 if passed == len(checks) and controls_ok else 1


if __name__ == "__main__":
    sys.exit(main())

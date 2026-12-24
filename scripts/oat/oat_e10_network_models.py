"""E10: one-at-a-time (OAT) test of the optional neural network models.

Purpose: show that each network setting changes a run, that a seed repeats a run, that the
small-table warning follows the row count, and that the model file reads back to the same predictions.
Input: none. The script writes the base file (numpy seed 20261223). PyTorch must be installed.
Test: the plan is scripts/oat/E10_PLAN.txt. Three base runs and the cases that design.csv lists.
Output: <out>/cases/<case>/ with every response and file, design.csv, values.csv, comparison.csv,
env.json, NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e10_network_models.py --out <folder>   (about 10 minutes)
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

EXP = "E10"
FEATURES, TARGET, CLASS_TARGET = [0, 1, 2], [3], [4]

# name, kind, item, base value, case value, changes to the request
DESIGN = [
    ("c000_base_a", "base", "", "", "", {}),
    ("c001_base_b", "base", "", "", "", {}),
    ("c010_n_layers", "case", "n_layers", 3, 4, {"params": {"n_layers": 4}}),
    ("c020_layer_width", "case", "layer_width", 128, 141, {"params": {"layer_width": 141}}),
    ("c021_layer_width_140.8", "case", "layer_width", 128, 140.8, {"params": {"layer_width": 140.8}}),
    ("c030_dropout", "case", "dropout", 0.1, 0.11, {"params": {"dropout": 0.11}}),
    ("c040_learning_rate", "case", "learning_rate", 0.001, 0.0011, {"params": {"learning_rate": 0.0011}}),
    ("c050_weight_decay", "case", "weight_decay", 0.01, 0.011, {"params": {"weight_decay": 0.011}}),
    ("c060_batch_size_18", "case", "batch_size", "auto", 18, {"params": {"batch_size": 18}}),
    ("c061_batch_size_16", "case", "batch_size", "auto", 16, {"params": {"batch_size": 16}}),
    ("c070_max_epochs_330", "case", "max_epochs", 300, 330, {"params": {"max_epochs": 330}}),
    ("c071_max_epochs_5", "case", "max_epochs", 300, 5, {"params": {"max_epochs": 5}}),
    ("c080_patience", "case", "patience", 30, 33, {"params": {"patience": 33}}),
    ("c081_patience_1", "case", "patience", 30, 1, {"params": {"patience": 1}}),
    (
        "c090_validation_fraction",
        "case",
        "validation_fraction",
        0.15,
        0.165,
        {"params": {"validation_fraction": 0.165}},
    ),
    ("c100_seed", "case", "seedValue", 33, 37, {"seed": 37}),
    ("c110_model_resnet", "case", "model", "TorchMLP", "TorchResNet", {"model": "TorchResNet"}),
    ("c120_rows_1300", "case", "rows of the file", 240, 1300, {"rows": 1300}),
    ("c130_model_rf", "case", "model", "TorchMLP", "RF", {"model": "RF"}),
    (
        "c140_classifier",
        "case",
        "target and model",
        "y, TorchMLP",
        "cls, TorchMLP_classifier",
        {"model": "TorchMLP_classifier", "classifier": True},
    ),
    ("c999_base_c", "base", "", "", "", {}),
]


def csv_text(rows: int = 240) -> str:
    import numpy as np

    rng = np.random.default_rng(20261223)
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
        filename="E10_base.csv",
        crossValidationType="None",
        modelingMode="advanced",
        indicators=FEATURES,
        predictors=CLASS_TARGET if classifier else TARGET,
        models=change.get("model", "TorchMLP"),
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

    support = Path(tempfile.mkdtemp(prefix="digiterra_E10_support_"))
    os.environ["DIGITERRA_APP_SUPPORT_DIR"] = str(support)
    os.environ["DIGITERRA_OUTPUT_DIR"] = str(support / "user_visualizations")
    os.environ["DIGITERRA_ALLOW_BUNDLE_IMPORT"] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    import warnings

    warnings.filterwarnings("ignore")
    import sklearn
    import torch

    from core.flask_app import app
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
    (out / "E10_base.csv").write_text(base_text, encoding="utf-8", newline="")
    (out / "E10_new_rows.csv").write_text(new_rows, encoding="utf-8", newline="")
    env = {
        "experiment": EXP,
        "started_utc": e1.utc(),
        "commit": git("rev-parse", "HEAD"),
        "working_tree_changed": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "E10_base_md5": e1.md5(base_text.encode()),
        "E10_new_rows_md5": e1.md5(new_rows.encode()),
    }
    (out / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    note(
        f"start. commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}, "
        f"python {env['python']}, scikit-learn {env['scikit_learn']}, torch {env['torch']}, {env['platform']}"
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
    check("negative control: c040_learning_rate changes a prediction", predictions_differ("c040_learning_rate"))
    controls_ok = all(ok for _n, ok, _d in checks)

    for name in (
        "c010_n_layers",
        "c020_layer_width",
        "c030_dropout",
        "c050_weight_decay",
        "c060_batch_size_18",
        "c071_max_epochs_5",
        "c081_patience_1",
        "c090_validation_fraction",
        "c100_seed",
        "c110_model_resnet",
    ):
        check(
            f"{name}: a prediction for the new rows differs from the base case",
            outcomes[name]["failed_step"] is None and predictions_differ(name),
            outcomes[name],
        )
    stopped = outcomes["c021_layer_width_140.8"]
    check(
        "c021: the run stops and the message names layer_width",
        stopped["failed_step"] == "training" and "layer_width" in str(stopped["error"]),
        stopped,
    )
    same = [k for k in differing(values["c061_batch_size_16"], base) if not k.startswith("xlsx|")]
    check("c061: batch size 16 gives the scores and predictions of auto", not same, same[:5])
    inert = differing(values["c070_max_epochs_330"], base)
    check(
        f"c070: recorded, {len(inert)} values differ from the base case with max_epochs 330",
        outcomes["c070_max_epochs_330"]["failed_step"] is None,
    )
    inert = differing(values["c080_patience"], base)
    check(
        f"c080: recorded, {len(inert)} values differ from the base case with patience 33",
        outcomes["c080_patience"]["failed_step"] is None,
    )
    check("base: network_small_table is present (192 training rows)", "network_small_table" in codes("c000_base_a"))
    check(
        "c120: network_small_table is absent with 1,040 training rows",
        outcomes["c120_rows_1300"]["failed_step"] is None and "network_small_table" not in codes("c120_rows_1300"),
        codes("c120_rows_1300"),
    )
    check(
        "c130: network_small_table is absent for RF",
        outcomes["c130_model_rf"]["failed_step"] is None and "network_small_table" not in codes("c130_model_rf"),
        codes("c130_model_rf"),
    )
    class_result = read_json(cases_dir / "c140_classifier" / "result.json") or {}
    try:
        accuracy = float(class_result.get("accuracy"))
    except (TypeError, ValueError):
        accuracy = None
    check(
        "c140: the classifier finishes with a test accuracy above 0.5 and the warning",
        accuracy is not None and accuracy > 0.5 and "network_small_table" in codes("c140_classifier"),
        f"accuracy {accuracy}, codes {codes('c140_classifier')}",
    )

    # The model file of the base case: its types, and its predictions after it is read again.
    bundle_path = cases_dir / "c000_base_a" / "bundle.zip"
    asked, again = [], None
    if bundle_path.exists():
        import skops.io as sio

        with zipfile.ZipFile(bundle_path) as z:
            asked = sorted(sio.get_untrusted_types(data=z.read("model.skops")))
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
                    data={"predictFile": (io.BytesIO(new_rows.encode()), "E10_new_rows.csv")},
                    content_type="multipart/form-data",
                )
                again = (r.get_json(silent=True) or {}).get("predictions_preview")
            e1.dump(out, "bundle_reload.json", {"status": r.status_code, "types": asked, "predictions": again})
    from python_scripts.reporting import artifact

    network_types = [t for t in asked if t.startswith("python_scripts.nn.")]
    check(
        "model file: every type is on the allowed list, the one network type is TorchMLPRegressor, none is of PyTorch",
        asked
        and not [t for t in asked if t not in artifact.TRUSTED_TYPES]
        and network_types == ["python_scripts.nn.estimators.TorchMLPRegressor"]
        and not [t for t in asked if t.startswith("torch")],
        asked,
    )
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
        f"{EXP} RESULT {date} (UTC). Plan: scripts/oat/E10_PLAN.txt.",
        f"Program: commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}. "
        f"Python {env['python']}, scikit-learn {env['scikit_learn']}, torch {env['torch']}, {env['platform']}.",
        f"Data: E10_base.csv md5 {env['E10_base_md5']}, E10_new_rows.csv md5 {env['E10_new_rows_md5']}.",
        f"Cases: {len(DESIGN)}. Compared values in the base case: {len(base)}.",
        f"Controls passed: {controls_ok}. A run with a failed control is void.",
        f"Checks passed: {passed} of {len(checks)}.",
        "",
    ]
    lines += [f"{'PASS' if ok else 'FAIL'}  {n}" + (f"  [{d}]" if d and not ok else "") for n, ok, d in checks]
    lines += ["", "Test score of each case (R2, or accuracy for c140):"]
    lines += [f"  {n}: {values[n].get('metric|valscore', 'no score')}" for n, *_ in DESIGN if n != "c140_classifier"]
    lines += [f"  c140_classifier: accuracy {accuracy}"]
    lines += ["", "Files: design.csv, values.csv, comparison.csv, env.json, NOTEBOOK.txt, cases/<case>/."]
    (out / f"RESULT_{date}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    note(f"end. controls passed {controls_ok}. checks passed {passed} of {len(checks)}")
    print("\n".join(lines))
    return 0 if passed == len(checks) and controls_ok else 1


if __name__ == "__main__":
    sys.exit(main())

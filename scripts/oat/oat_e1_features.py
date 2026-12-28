"""E1: one-at-a-time (OAT) test of the DiGiTerra features added on 2026-12-19.

Purpose  Change one new setting at a time from a base case and record every output,
         with base-run controls, a negative control and stated expected responses.
         The plan is scripts/oat/E1_PLAN.txt, written before the first run.
Input    A checkout of rowanterra/DiGiTerra (branch updates-2026-12-18) and its Python
         environment. The data files are made by this script with a fixed seed.
Test     The program runs through its routes (/upload, /preprocess, /process, /predict,
         /download) with the Flask test client. One session per case.
Output   <out>/cases/<case>/ (request, responses, workbook, bundle, done.txt), and at run
         level design.csv, values.csv, comparison.csv, env.json, NOTEBOOK.txt,
         RESULT_<date>.txt, E1_response.pdf/.png with E1_response_data.csv.
Run      python scripts/oat/oat_e1_features.py --out /path/to/E1_out
         (--repo /path/to/DiGiTerra when the script is not inside the checkout)
         A restart skips each case that has done.txt. Exit code 0 means every check passed.
"""

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

EXP = "E1"
SIZE_LIMIT = 50 * 1024 * 1024
SITE_ROWS = 6


def utc():
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%SZ")


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def fmt(value):
    """Print a value the same way in every case, 10 significant digits for a number."""
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, (int, float)):
        return f"{float(value):.10g}"
    try:
        return f"{float(str(value)):.10g}"
    except ValueError:
        return str(value)


# ---------------------------------------------------------------- data files


def base_csv_text() -> str:
    import numpy as np

    rng = np.random.default_rng(5)
    lines = ["site,Fe_mg_L,b,c,REE_ug_L"]
    for s in range(40):
        base = rng.normal(size=2)
        fe0 = np.exp(rng.normal())
        for _ in range(SITE_ROWS):
            fe = fe0 * np.exp(rng.normal(scale=0.05))
            b, c = base + rng.normal(scale=0.05, size=2)
            y = np.exp(0.8 * np.log(fe) + 0.9 * b + rng.normal(scale=0.1))
            fe_text = "<0.5" if fe < 0.5 else f"{fe:.4f}"
            lines.append(f"S{s:02d},{fe_text},{b:.6f},{c:.6f},{y:.6f}")
    return "\n".join(lines) + "\n"


def edit_limit(text: str) -> str:
    """Limit x 1.10 by text edit: every '<0.5' cell becomes '<0.55'."""
    return text.replace(",<0.5,", ",<0.55,")


def edit_target(text: str) -> str:
    """Target x 1.10 by text edit of the last column, 10 significant digits."""
    out = []
    for i, line in enumerate(text.splitlines()):
        if i == 0:
            out.append(line)
            continue
        head, _, last = line.rpartition(",")
        out.append(f"{head},{float(last) * 1.10:.10g}")
    return "\n".join(out) + "\n"


def changed_columns(base: str, case: str):
    """Names of the columns in which the case file differs from the base file."""
    rows_a = list(csv.reader(io.StringIO(base)))
    rows_b = list(csv.reader(io.StringIO(case)))
    if len(rows_a) != len(rows_b):
        return ["row count"]
    names = rows_a[0]
    return sorted({names[j] for a, b in zip(rows_a, rows_b, strict=True) for j in range(len(a)) if a[j] != b[j]})


NEW_ROWS = "Fe_mg_L,b,c\n<0.5,0.1,0.0\n0.25,0.1,0.0\n0.5,0.1,0.0\n0,0.1,0.0\n"

# ---------------------------------------------------------------- design

BASE_REQUEST = dict(
    hyperparameters={},
    nonreq=False,
    scaler="standard",
    units="",
    sigfig=6,
    seedValue=33,
    testSize="0.20",
    stratifyBool=False,
    dropMissing="none",
    imputeStrategy="none",
    dropZero="none",
    quantileBinDict={"quantile": 0, "bin": 0, "binsLabel": ""},
    useTransformer="No",
    transformerCols=[],
    filename="E1_sites.csv",
    crossValidationType="None",
    modelingMode="simple",
    indicators=[1, 2, 3],
    predictors=[4],
    models="Linear",
    targetTransform="none",
)

# name, item, base value, case value, data edit, upload rule, request changes, kind
DESIGN = [
    ("c000_base_a", "control", "", "", None, "half", {}, "base"),
    ("c001_base_b", "control", "", "", None, "half", {}, "base"),
    ("c010_transform_log", "targetTransform", "none", "log", None, "half", {"targetTransform": "log"}, "oat"),
    ("c020_rule_limit", "detectionLimitRule", "half", "limit", None, "limit", {}, "oat"),
    ("c021_rule_zero", "detectionLimitRule", "half", "zero", None, "zero", {}, "oat"),
    ("c022_rule_text", "detectionLimitRule", "half", "text", None, "text", {}, "oat"),
    (
        "c030_group_site",
        "splitMethod",
        "random",
        "group on column A",
        None,
        "half",
        {"splitMethod": "group", "splitColumn": 0},
        "oat",
    ),
    ("c040_limit_x110", "detection limit in the file", "<0.5", "<0.55", "limit", "half", {}, "oat"),
    ("c041_target_x110", "target values in the file", "y", "y x 1.10", "target", "half", {}, "oat"),
    ("c050_zero_limit_x110", "invariant: rule zero + limit x 1.10", "", "", "limit", "zero", {}, "invariant"),
    (
        "c051_log_target_x110",
        "invariant: log + target x 1.10",
        "",
        "",
        "target",
        "half",
        {"targetTransform": "log"},
        "invariant",
    ),
    (
        "c060_class_base",
        "control not read: classification",
        "",
        "",
        "iris",
        "half",
        {"targetTransform": "none"},
        "class",
    ),
    (
        "c061_class_log",
        "control not read: classification + log",
        "none",
        "log",
        "iris",
        "half",
        {"targetTransform": "log"},
        "class",
    ),
    ("c900_seed_34", "negative control: seedValue", "33", "34", None, "half", {"seedValue": 34}, "negative"),
    ("c999_base_c", "control", "", "", None, "half", {}, "base"),
]

# ---------------------------------------------------------------- one case


def save(case_dir: Path, name: str, data: bytes):
    if len(data) > SIZE_LIMIT:
        with open(case_dir / "not_saved.txt", "a", encoding="utf-8") as fh:
            fh.write(f"{name}\t{len(data)}\t{md5(data)}\n")
        return
    (case_dir / name).write_bytes(data)


def dump(case_dir: Path, name: str, obj):
    save(case_dir, name, json.dumps(obj, indent=1, default=str, sort_keys=True).encode("utf-8"))


def run_case(app, get_result, case_dir: Path, csv_text: str, rule: str, request: dict, output_type: str, new_rows):
    """Drive one case through the routes. Every response is saved as it arrives."""
    case_dir.mkdir(parents=True, exist_ok=True)
    save(case_dir, "input.csv", csv_text.encode("utf-8"))
    dump(case_dir, "request.json", {"detectionLimitRule": rule, "outputType": output_type, "process": request})
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        r = client.post(
            "/upload",
            data={"file": (io.BytesIO(csv_text.encode("utf-8")), request["filename"]), "detectionLimitRule": rule},
            content_type="multipart/form-data",
        )
        dump(case_dir, "upload_response.json", {"status": r.status_code, "body": r.get_json(silent=True)})
        if r.status_code != 200:
            return {"failed_step": "upload", "error": str(r.get_json(silent=True))}
        r = client.post(
            "/preprocess",
            json={
                "indicators": request["indicators"],
                "predictors": request["predictors"],
                "stratify": 0,
                "outputType": output_type,
            },
        )
        dump(case_dir, "preprocess_response.json", {"status": r.status_code, "body": r.get_json(silent=True)})
        if r.status_code != 200:
            return {"failed_step": "preprocess", "error": str(r.get_json(silent=True))}
        r = client.post("/process", json=request)
        body = r.get_json(silent=True) or {}
        if r.status_code not in (200, 202):
            dump(case_dir, "result.json", {"status": r.status_code, "body": body})
            return {"failed_step": "process", "error": str(body.get("error", body))}
        result = None
        for _ in range(2400):
            result = get_result(body["session_id"])
            if result is not None:
                break
            time.sleep(0.25)
        dump(case_dir, "result.json", result)
        if result is None or "error" in result:
            return {"failed_step": "training", "error": str((result or {}).get("error", "no result in 600 s"))}
        out = {"result": result}
        if new_rows:
            r = client.post(
                "/predict",
                data={"predictFile": (io.BytesIO(new_rows.encode("utf-8")), "E1_new_rows.csv")},
                content_type="multipart/form-data",
            )
            out["predict"] = {"status": r.status_code, "body": r.get_json(silent=True)}
            dump(case_dir, "predict_response.json", out["predict"])
            r = client.get("/download/predictions.csv")
            if r.status_code == 200:
                save(case_dir, "predictions.csv", r.data)
        r = client.get("/download/model_performance.xlsx")
        if r.status_code == 200:
            save(case_dir, "model_performance.xlsx", r.data)
        for key, name in (("bundle_url", "bundle.zip"), ("model_card_url", "model_card.md")):
            url = result.get(key)
            if url:
                r = client.get(url)
                if r.status_code == 200:
                    save(case_dir, name, r.data)
        return out


# ---------------------------------------------------------------- values of a case


def workbook_cells(path: Path):
    from openpyxl import load_workbook

    cells, width_faults = {}, []
    book = load_workbook(path)
    for sheet in book.worksheets:
        longest = {}
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is None:
                    continue
                if sheet.title != "About This File":  # It has the time of the run, which differs in every case.
                    cells[f"xlsx|{sheet.title}!{cell.coordinate}"] = fmt(cell.value)
                text = f"{cell.value:.6g}" if isinstance(cell.value, float) else str(cell.value)
                longest[cell.column_letter] = max(
                    longest.get(cell.column_letter, 0), max(len(t) for t in text.splitlines() or [""])
                )
        for letter, n in longest.items():
            need = min(60, max(8, n + 2))
            have = sheet.column_dimensions[letter].width
            if have is None or have + 1e-9 < need:
                width_faults.append(f"{sheet.title}!{letter}: width {have}, longest text {n}")
    return cells, width_faults


def case_values(case_dir: Path):
    """Every compared value of a finished case, as text."""
    values = {}
    result_path = case_dir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    if isinstance(result, dict) and "error" not in result and "body" not in result:
        for key in ("trainscore", "valscore", "trainrmse", "valrmse", "trainmae", "valmae", "train_n", "test_n"):
            if key in result:
                values[f"metric|{key}"] = fmt(result[key])
        for key in ("target_transform", "split_note", "detection_limits_note"):
            values[f"note|{key}"] = str(result.get(key))
        checks = result.get("data_checks") or {}
        codes = sorted(f.get("code", "?") for group in ("blocking", "warnings") for f in (checks.get(group) or []))
        values["note|data_check_codes"] = " ".join(codes)
    predict_path = case_dir / "predict_response.json"
    if predict_path.exists():
        body = json.loads(predict_path.read_text(encoding="utf-8")).get("body") or {}
        for column, column_values in (body.get("predictions_preview") or {}).items():
            for i, v in enumerate(column_values):
                values[f"pred|{column}[{i}]"] = fmt(v)
        if "error" in body:
            values["pred|error"] = str(body["error"])
    width_faults = []
    book_path = case_dir / "model_performance.xlsx"
    if book_path.exists():
        cells, width_faults = workbook_cells(book_path)
        values.update(cells)
    return values, width_faults


def number(values, key):
    try:
        return float(values[key])
    except (KeyError, ValueError):
        return None


# ---------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--repo", default=str(Path(__file__).resolve().parents[2]), help="path of the DiGiTerra checkout"
    )
    parser.add_argument("--out", required=True, help="folder for the outputs of this run")
    args = parser.parse_args()
    repo = Path(args.repo).resolve()
    out = Path(args.out).resolve()
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    support = Path(tempfile.mkdtemp(prefix="digiterra_E1_support_"))
    os.environ["DIGITERRA_APP_SUPPORT_DIR"] = str(support)
    os.environ["DIGITERRA_OUTPUT_DIR"] = str(support / "user_visualizations")
    os.environ.setdefault("MPLBACKEND", "Agg")
    sys.path.insert(0, str(repo))
    os.chdir(repo)

    import warnings

    warnings.filterwarnings("ignore")
    import sklearn

    from core.flask_app import app
    from python_scripts.preprocessing.progress_tracker import get_result

    app.config["TESTING"] = True

    notebook = out / "NOTEBOOK.txt"

    def note(text):
        with open(notebook, "a", encoding="utf-8") as fh:
            fh.write(f"{utc()}  {EXP}  {text}\n")
        print(f"{utc()}  {EXP}  {text}", flush=True)

    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        commit, dirty = "unknown", ""

    base_text = base_csv_text()
    iris_text = (repo / "examples" / "iris.csv").read_text(encoding="utf-8")
    data_files = {None: base_text, "limit": edit_limit(base_text), "target": edit_target(base_text), "iris": iris_text}
    (out / "E1_sites.csv").write_text(base_text, encoding="utf-8", newline="")
    (out / "E1_new_rows.csv").write_text(NEW_ROWS, encoding="utf-8", newline="")
    env = {
        "experiment": EXP,
        "started_utc": utc(),
        "commit": commit,
        "working_tree_changed": bool(dirty),
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "E1_sites_md5": md5(base_text.encode("utf-8")),
        "E1_new_rows_md5": md5(NEW_ROWS.encode("utf-8")),
        "iris_md5": md5(iris_text.encode("utf-8")),
    }
    (out / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    note(f"start. commit {commit[:7]}, python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}")

    # The case files differ from the base in the intended column only.
    file_checks = {
        "limit": changed_columns(base_text, data_files["limit"]) == ["Fe_mg_L"],
        "target": changed_columns(base_text, data_files["target"]) == ["REE_ug_L"],
    }
    note(
        f"case file check: limit edit changes Fe_mg_L only = {file_checks['limit']}, target edit changes REE_ug_L only = {file_checks['target']}"
    )

    with open(out / "design.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "case",
                "kind",
                "item",
                "base value",
                "case value",
                "data file",
                "data md5",
                "detectionLimitRule",
                "request changes",
            ]
        )
        for name, item, base_value, case_value, edit, rule, changes, kind in DESIGN:
            text = data_files[edit]
            w.writerow(
                [
                    name,
                    kind,
                    item,
                    base_value,
                    case_value,
                    edit or "base",
                    md5(text.encode("utf-8")),
                    rule,
                    json.dumps(changes),
                ]
            )

    failures = {}
    for name, item, base_value, case_value, edit, rule, changes, kind in DESIGN:
        case_dir = cases_dir / name
        if (case_dir / "done.txt").exists():
            note(f"{name} skipped, done.txt present")
            if (case_dir / "error.txt").exists():
                failures[name] = (case_dir / "error.txt").read_text(encoding="utf-8")
            continue
        request = dict(BASE_REQUEST)
        output_type = "Regressor"
        new_rows = NEW_ROWS
        if kind == "class":
            request.update(indicators=[0, 1, 2, 3], predictors=[4], models="Logistic_classifier", filename="iris.csv")
            output_type = "Classifier"
            new_rows = "\n".join(",".join(line.split(",")[:4]) for line in iris_text.splitlines()[:5]) + "\n"
        request.update(changes)
        started = time.time()
        try:
            outcome = run_case(app, get_result, case_dir, data_files[edit], rule, request, output_type, new_rows)
        except Exception as exc:  # the failure is a result of the case and is recorded
            outcome = {"failed_step": "script", "error": repr(exc)}
        if "failed_step" in outcome:
            failures[name] = f"{outcome['failed_step']}: {outcome['error']}"
            (case_dir / "error.txt").write_text(failures[name], encoding="utf-8")
        size = sum(p.stat().st_size for p in case_dir.iterdir())
        (case_dir / "done.txt").write_text(utc(), encoding="utf-8")
        note(
            f"{name} done in {time.time() - started:.1f} s, {size} bytes saved, "
            + (f"FAILED at {failures[name][:160]}" if name in failures else "run finished")
        )

    # ------------------------------------------------------------ comparison
    values, width_faults = {}, {}
    for name, *_ in DESIGN:
        values[name], width_faults[name] = case_values(cases_dir / name)
    keys = sorted({k for v in values.values() for k in v})
    with open(out / "values.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item"] + [d[0] for d in DESIGN])
        for key in keys:
            w.writerow([key] + [values[d[0]].get(key, "") for d in DESIGN])

    def diff(a, b, prefix=None):
        ks = {k for k in set(values[a]) | set(values[b]) if prefix is None or k.startswith(prefix)}
        return sorted(k for k in ks if values[a].get(k) != values[b].get(k))

    base = "c000_base_a"
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "case",
                "against",
                "metric items changed",
                "prediction items changed",
                "note items changed",
                "workbook cells changed",
                "failed",
            ]
        )
        for name, *_rest, kind in DESIGN:
            against = "c060_class_base" if kind == "class" else base
            w.writerow(
                [name, against]
                + [len(diff(name, against, p)) for p in ("metric|", "pred|", "note|", "xlsx|")]
                + [failures.get(name, "")]
            )

    checks = []

    def check(label, ok, detail=""):
        checks.append((label, bool(ok), detail))

    def pred(case, i):
        """Prediction i of a case. The column is Predicted_<target>, and Predicted_Target before 2026-12-21."""
        keys = [k for k in values[case] if k.startswith("pred|Predicted_") and k.endswith(f"[{i}]")]
        return number(values[case], keys[0]) if keys else None

    close = lambda a, b, rel=1e-6: a is not None and b is not None and abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)  # noqa: E731

    check("case files differ from the base in the intended column only", all(file_checks.values()), str(file_checks))
    for name, *_rest, kind in DESIGN:
        if name != "c022_rule_text":
            check(f"{name} ran to a result", name not in failures, failures.get(name, ""))
    d_ab, d_ac = diff(base, "c001_base_b"), diff(base, "c999_base_c")
    check("control: three base runs give equal values", not d_ab and not d_ac, f"a/b {d_ab[:5]} a/c {d_ac[:5]}")
    d_neg = diff(base, "c900_seed_34", "metric|")
    check("negative control: seed 34 is reported as different", len(d_neg) > 0, f"{len(d_neg)} metric items differ")
    d_class = diff("c060_class_base", "c061_class_log")
    check(
        "control not read: log on a classification changes nothing",
        not d_class and "c060_class_base" not in failures,
        str(d_class[:5]),
    )

    v = values["c010_transform_log"]
    check("c010 log changes the metrics", len(diff(base, "c010_transform_log", "metric|")) > 0)
    check(
        "c010 result states target_transform log10",
        v.get("note|target_transform") == "log10",
        str(v.get("note|target_transform")),
    )
    check(
        "c010 all predictions above 0",
        all((pred("c010_transform_log", i) or -1) > 0 for i in range(4)),
        str([pred("c010_transform_log", i) for i in range(4)]),
    )
    # Run 1 showed that the E1 target does not raise skewed_target in the base case, so the
    # planned check "c010 no skewed_target" tests nothing here. The codes are recorded.
    note(
        f"data-check codes: base [{values[base].get('note|data_check_codes', '')}], c010 [{v.get('note|data_check_codes', '')}]"
    )
    log_row = [val for key, val in v.items() if key.startswith("xlsx|Preprocessing!B") and val == "log10"]
    check("c010 workbook Preprocessing sheet states log10", bool(log_row))

    # Row 0 of the new rows is "<0.5". Rows 1, 2, 3 hold 0.25, 0.5 and 0.
    for case, row, label in (
        (base, 1, "half the limit (0.25)"),
        ("c020_rule_limit", 2, "the limit (0.5)"),
        ("c021_rule_zero", 3, "0"),
    ):
        check(
            f"{case} prediction for '<0.5' equals the prediction for {label}",
            close(pred(case, 0), pred(case, row)),
            f"{pred(case, 0)} and {pred(case, row)}",
        )
    check("c020 rule limit changes the metrics", len(diff(base, "c020_rule_limit", "metric|")) > 0)
    check("c021 rule zero changes the metrics", len(diff(base, "c021_rule_zero", "metric|")) > 0)
    check("c022 rule text: response recorded", True, failures.get("c022_rule_text", "the run finished; see values.csv"))

    v = values["c030_group_site"]
    n_train, n_test = number(v, "metric|train_n"), number(v, "metric|test_n")
    check(
        "c030 split note names the group column",
        "Grouped holdout on column 'site'" in v.get("note|split_note", ""),
        v.get("note|split_note", ""),
    )
    check(
        "c030 train + test = 240 and test rows are a multiple of 6",
        n_train is not None and n_train + n_test == 240 and n_test % SITE_ROWS == 0,
        f"{n_train} + {n_test}",
    )
    check("c030 group split changes the metrics", len(diff(base, "c030_group_site", "metric|")) > 0)

    check("c040 limit x 1.10 changes the metrics under rule half", len(diff(base, "c040_limit_x110", "metric|")) > 0)
    for key in ("valrmse", "valmae", "trainrmse", "trainmae"):
        a, b = number(values[base], f"metric|{key}"), number(values["c041_target_x110"], f"metric|{key}")
        check(
            f"c041 target x 1.10 gives {key} x 1.10", close(b, 1.10 * a if a is not None else None, 1e-5), f"{a} -> {b}"
        )
    for key in ("valscore", "trainscore"):
        a, b = number(values[base], f"metric|{key}"), number(values["c041_target_x110"], f"metric|{key}")
        check(f"c041 target x 1.10 leaves {key} unchanged", close(a, b, 1e-6), f"{a} -> {b}")
    d = [k for k in diff("c021_rule_zero", "c050_zero_limit_x110") if not k.startswith("xlsx|Preprocessing")]
    check("c050 invariant: under rule zero the limit value has no effect", not d, str(d[:5]))
    for key in ("valscore", "trainscore"):
        a, b = (
            number(values["c010_transform_log"], f"metric|{key}"),
            number(values["c051_log_target_x110"], f"metric|{key}"),
        )
        check(f"c051 invariant: log + target x 1.10 leaves {key} unchanged", close(a, b, 1e-5), f"{a} -> {b}")
    ratios = [(pred("c051_log_target_x110", i) or 0) / (pred("c010_transform_log", i) or 1) for i in range(4)]
    check(
        "c051 invariant: log + target x 1.10 gives predictions x 1.10",
        all(abs(r - 1.10) < 1e-5 for r in ratios),
        str([round(r, 8) for r in ratios]),
    )

    all_faults = [f"{case}: {fault}" for case, faults in width_faults.items() for fault in faults]
    check("workbook: every column fits its longest cell text", not all_faults, "; ".join(all_faults[:5]))
    for name, *_rest, kind in DESIGN:
        if name in failures or kind == "class":
            continue
        labels = {
            values[name].get(k.replace("!B", "!A")): val
            for k, val in values[name].items()
            if k.startswith("xlsx|Preprocessing!B")
        }
        want_transform = "log10" if "log" in name.split("_") else "none"
        want_limit = "Values below a detection limit" in labels
        check(
            f"{name} workbook states the settings of the case",
            labels.get("Target transform") == want_transform
            and "Train/test split" in labels
            and want_limit == (name != "c022_rule_text"),
            f"transform {labels.get('Target transform')}, split row {'Train/test split' in labels}, limit row {want_limit}",
        )

    # ------------------------------------------------------------ response table and figure
    outputs = [
        ("metric|valscore", "test R2"),
        ("metric|valrmse", "test RMSE"),
        ("metric|valmae", "test MAE"),
        ("metric|trainscore", "training R2"),
    ]
    pred_column = next(
        (k.split("|")[1].split("[")[0] for k in values[base] if k.startswith("pred|Predicted_")), "Predicted_Target"
    )
    outputs += [(f"pred|{pred_column}[{i}]", f"prediction row {i + 1}") for i in range(4)]
    rows = []
    for name, item, base_value, case_value, *_rest, kind in DESIGN:
        if kind in ("class",) or name in failures:
            continue
        for key, label in outputs:
            a, b = number(values[base], key), number(values[name], key)
            if a is None or b is None:
                continue
            rows.append(
                [name, item, label, fmt(a), fmt(b), fmt(b - a), fmt(100 * (b - a) / a) if abs(a) > 1e-10 else ""]
            )
    with open(out / "E1_response_data.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "item", "output", "base value", "case value", "difference", "percent change"])
        w.writerows(rows)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        case_names = [d[0] for d in DESIGN if d[-1] != "class" and d[0] not in failures]
        fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharey=True)
        for ax, (key, label) in zip(axes.ravel(), outputs, strict=True):
            a = number(values[base], key)
            xs = [number(values[c], key) for c in case_names]
            ax.plot(
                [x for x in xs if x is not None],
                [i for i, x in enumerate(xs) if x is not None],
                "o",
                color="black",
                markersize=4,
            )
            if a is not None:
                ax.axvline(a, color="black", linewidth=0.5)
            ax.set_title(f"{label} (base {fmt(a)})", fontsize=9)
            ax.set_yticks(range(len(case_names)))
            ax.set_yticklabels(case_names, fontsize=7)
            ax.invert_yaxis()
            ax.tick_params(labelsize=7, width=0.5)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_linewidth(0.5)
        fig.suptitle(f"E1 one-at-a-time response, commit {commit[:7]}, {platform.system()}", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "E1_response.pdf")
        fig.savefig(out / "E1_response.png", dpi=200)
        plt.close(fig)
    except Exception as exc:
        note(f"figure not made: {exc!r}")

    # ------------------------------------------------------------ result file
    n_fail = sum(1 for _, ok, _ in checks if not ok)
    controls_ok = all(ok for label, ok, _ in checks if label.startswith(("control", "negative control", "case files")))
    lines = [
        f"E1 RESULT. OAT test of the DiGiTerra features of 2026-12-19. Written {utc()}.",
        f"Program: commit {commit}{' (working tree changed)' if dirty else ''}. Python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}.",
        f"Data: E1_sites.csv md5 {env['E1_sites_md5']}, E1_new_rows.csv md5 {env['E1_new_rows_md5']}. Plan: scripts/oat/E1_PLAN.txt.",
        f"Cases: {len(DESIGN)} in design.csv. Values: values.csv. Changes per case: comparison.csv. Responses: E1_response_data.csv.",
        "",
        "RUN VOID. A control failed, so no response below is a result." if not controls_ok else "Controls passed.",
        f"Checks: {len(checks) - n_fail} of {len(checks)} passed.",
        "",
    ]
    lines += [
        f"{'PASS' if ok else 'FAIL'}  {label}"
        + (f"  [{detail}]" if detail and (not ok or label.startswith(("c022", "negative"))) else "")
        for label, ok, detail in checks
    ]
    result_path = out / f"RESULT_{dt.datetime.now(dt.UTC):%Y-%m-%d}.txt"
    result_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    note(
        f"finish. {len(checks) - n_fail} of {len(checks)} checks passed. Controls {'passed' if controls_ok else 'FAILED, run void'}."
    )
    print("\n".join(lines))
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

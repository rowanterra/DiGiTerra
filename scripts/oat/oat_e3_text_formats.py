"""E3: one-at-a-time (OAT) test of tab-separated (.tsv) and delimited text (.txt) upload.

Purpose: show that a table saved as .tsv or .txt gives the results of the same table saved as .csv.
Input: none. The script writes the base file from the E2 table (numpy seed 20261221).
Test: the plan is scripts/oat/E3_PLAN.txt. Three base runs, five format cases, one negative control.
Output: <out>/cases/<case>/ with every response and file, design.csv, values.csv, comparison.csv,
env.json, NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e3_text_formats.py --out <folder>   (about 1 minute)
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
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oat_e1_features as e1  # noqa: E402
import oat_e2_audit_fixes as e2  # noqa: E402

EXP = "E3"
NEW_ROWS = "a,b,c\n0.5,0.1,0.2\n1.5,<0.5,0.2\n-0.3,0.4,0.6\n2.0,0.25,0.1\n"
BASE_REQUEST = dict(e1.BASE_REQUEST, indicators=[1, 2, 3], predictors=[6])

# name, kind, extension, separator, edit
DESIGN = [
    ("c000_base_a", "base", "csv", ",", None),
    ("c001_base_b", "base", "csv", ",", None),
    ("c010_tsv", "case", "tsv", "\t", None),
    ("c020_txt_tab", "case", "txt", "\t", None),
    ("c021_txt_comma", "case", "txt", ",", None),
    ("c022_txt_semicolon", "case", "txt", ";", None),
    ("c023_txt_bar", "case", "txt", "|", None),
    ("c900_tsv_x110", "negative control", "tsv", "\t", "x110"),
    ("c999_base_c", "base", "csv", ",", None),
]
SEPARATOR_NAMES = {",": "comma", "\t": "tab", ";": "semicolon", "|": "vertical bar"}


def base_csv_text() -> str:
    lines = e2.base_csv_text().split("\n")
    cells = lines[1].split(",")
    cells[2] = "<0.5"
    lines[1] = ",".join(cells)
    return "\n".join(lines)


def edit_x110(text: str):
    """Cell a of data row 2 multiplied by 1.10, 10 significant digits."""
    lines = text.split("\n")
    cells = lines[2].split(",")
    old = cells[1]
    cells[1] = f"{float(old) * 1.10:.10g}"
    lines[2] = ",".join(cells)
    return "\n".join(lines), old, cells[1]


def run_case(
    app,
    get_result,
    case_dir: Path,
    ext: str,
    sep: str,
    text: str,
    new_rows: str,
    upload_rule: str | None = "half",
    preprocess_rules=(),
):
    """Drive one case through the routes. Every response is saved as it arrives.

    upload_rule is sent with the upload, or not sent when None. Each rule in
    preprocess_rules is sent with one /preprocess request, in order (None sends no rule).
    E5 uses the two arguments. E3 uses the defaults.
    """
    train_name, new_name = f"E3_sites.{ext}", f"E3_new_rows.{ext}"
    train_bytes = text.replace(",", sep).encode("utf-8")
    new_bytes = new_rows.replace(",", sep).encode("utf-8")
    e1.save(case_dir, train_name, train_bytes)
    e1.save(case_dir, new_name, new_bytes)
    request = dict(BASE_REQUEST, filename=train_name)
    e1.dump(
        case_dir,
        "request.json",
        {
            "detectionLimitRule at upload": upload_rule,
            "detectionLimitRule at preprocess": list(preprocess_rules),
            "outputType": "Regressor",
            "process": request,
        },
    )
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        r = client.post(
            "/upload",
            data={"file": (io.BytesIO(train_bytes), train_name)}
            | ({"detectionLimitRule": upload_rule} if upload_rule else {}),
            content_type="multipart/form-data",
        )
        upload = r.get_json(silent=True) or {}
        e1.dump(case_dir, "upload_response.json", {"status": r.status_code, "body": upload})
        if r.status_code != 200:
            return {"failed_step": "upload", "error": str(upload)}
        for step, rule in enumerate(preprocess_rules or (None,)):
            r = client.post(
                "/preprocess",
                json={
                    "indicators": request["indicators"],
                    "predictors": request["predictors"],
                    "stratify": 0,
                    "outputType": "Regressor",
                }
                | ({"detectionLimitRule": rule} if rule else {}),
            )
            name = "preprocess_response.json" if step == 0 else f"preprocess_response_{step + 1}.json"
            e1.dump(case_dir, name, {"status": r.status_code, "body": r.get_json(silent=True)})
        if r.status_code != 200:
            return {"failed_step": "preprocess", "error": str(r.get_json(silent=True))}
        r = client.post("/process", json=request)
        body = r.get_json(silent=True) or {}
        if r.status_code not in (200, 202):
            e1.dump(case_dir, "result.json", {"status": r.status_code, "body": body})
            return {"failed_step": "process", "error": str(body.get("error", body))}
        result = None
        for _ in range(2400):
            result = get_result(body["session_id"])
            if result is not None:
                break
            time.sleep(0.25)
        e1.dump(case_dir, "result.json", result)
        if result is None or "error" in result:
            return {"failed_step": "training", "error": str((result or {}).get("error", "no result in 600 s"))}
        r = client.post(
            "/predict", data={"predictFile": (io.BytesIO(new_bytes), new_name)}, content_type="multipart/form-data"
        )
        e1.dump(case_dir, "predict_response.json", {"status": r.status_code, "body": r.get_json(silent=True)})
        if r.status_code != 200:
            return {"failed_step": "predict", "error": str(r.get_json(silent=True))}
        for url, name in (
            ("/download/predictions.csv", "predictions.csv"),
            ("/download/model_performance.xlsx", "model_performance.xlsx"),
            (result.get("bundle_url"), "bundle.zip"),
            (result.get("model_card_url"), "model_card.md"),
        ):
            if url:
                r = client.get(url)
                if r.status_code == 200:
                    e1.save(case_dir, name, r.data)
        return {
            "failed_step": None,
            "error": None,
            "rows": upload.get("rows"),
            "numcols": upload.get("numcols"),
            "detection_limits_note": upload.get("detection_limits_note"),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out", required=True, help="folder for the outputs of this run")
    args = parser.parse_args()
    repo, out = Path(args.repo).resolve(), Path(args.out).resolve()
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    support = Path(tempfile.mkdtemp(prefix="digiterra_E3_support_"))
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

    base_text = base_csv_text()
    if any(ch in base_text or ch in NEW_ROWS for ch in "\t;|"):
        note("void: a cell of the base file contains a separator character")
        return 1
    x110_text, x110_old, x110_new = edit_x110(base_text)
    texts = {None: base_text, "x110": x110_text}
    (out / "E3_sites.csv").write_text(base_text, encoding="utf-8", newline="")
    (out / "E3_new_rows.csv").write_text(NEW_ROWS, encoding="utf-8", newline="")
    env = {
        "experiment": EXP,
        "started_utc": e1.utc(),
        "commit": git("rev-parse", "HEAD"),
        "working_tree_changed": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "E3_sites_md5": e1.md5(base_text.encode()),
        "E3_new_rows_md5": e1.md5(NEW_ROWS.encode()),
    }
    (out / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    note(
        f"start. commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}, "
        f"python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}"
    )
    note(f"case file check: the x 1.10 edit changes these columns: {e1.changed_columns(base_text, x110_text)}")

    with open(out / "design.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "kind", "item", "base value", "case value", "data edit"])
        for name, kind, ext, sep, edit in DESIGN:
            edit_text = f"a of data row 2: {x110_old} to {x110_new}" if edit else "none"
            w.writerow([name, kind, "file format", ".csv, comma", f".{ext}, {SEPARATOR_NAMES[sep]}", edit_text])

    outcomes = {}
    for name, _kind, ext, sep, edit in DESIGN:
        case_dir = cases_dir / name
        if (case_dir / "done.txt").exists():
            note(f"{name}: finished in an earlier start, skipped")
            outcomes[name] = json.loads((case_dir / "outcome.json").read_text(encoding="utf-8"))
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        outcome = run_case(app, get_result, case_dir, ext, sep, texts[edit], NEW_ROWS)
        e1.dump(case_dir, "outcome.json", outcome)
        size = sum(p.stat().st_size for p in case_dir.iterdir())
        (case_dir / "done.txt").write_text(e1.utc(), encoding="utf-8")
        outcomes[name] = outcome
        note(f"{name}: saved {size} bytes, failed step {outcome['failed_step']}")

    values = {name: e1.case_values(cases_dir / name)[0] for name, *_ in DESIGN}
    for name in values:
        for i, v in enumerate(e2.predicted(cases_dir / name)):
            values[name][f"csv|prediction[{i}]"] = e1.fmt(v)
    keys = sorted({k for v in values.values() for k in v})
    with open(out / "values.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key"] + [n for n, *_ in DESIGN])
        for k in keys:
            w.writerow([k] + [values[n].get(k, "") for n, *_ in DESIGN])

    def same_name(value, ext):
        return str(value).replace(f"E3_sites.{ext}", "E3_sites.csv").replace(f"E3_new_rows.{ext}", "E3_new_rows.csv")

    def differing(a, b, ext="csv"):
        return sorted(k for k in set(a) | set(b) if same_name(a.get(k), ext) != b.get(k))

    base = values["c000_base_a"]
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    check("base case finished with predictions", outcomes["c000_base_a"]["failed_step"] is None and len(base) > 50)
    for other in ("c001_base_b", "c999_base_c"):
        d = differing(values[other], base)
        check(f"control: c000_base_a equals {other}", not d, f"{len(d)} values differ {d[:5]}")
    neg = differing(values["c900_tsv_x110"], values["c010_tsv"])
    check("negative control: the x 1.10 edit changes values of the tsv case", len(neg) > 0, "no value differs")
    controls_ok = all(ok for _n, ok, _d in checks)

    rows = []
    for name, kind, ext, sep, _edit in DESIGN:
        if kind != "case":
            continue
        o = outcomes[name]
        check(f"{name}: the run finishes", o["failed_step"] is None, f"{o['failed_step']}: {o['error']}")
        check(f"{name}: upload reads 300 rows and 7 columns", (o.get("rows"), o.get("numcols")) == (300, 7))
        check(f"{name}: the upload note names column b", "The column 'b' has" in str(o.get("detection_limits_note")))
        d = differing(values[name], base, ext)
        raw = sorted(k for k in set(values[name]) | set(base) if values[name].get(k) != base.get(k))
        check(
            f"{name}: every compared value equals the csv base ({len(base)} values)",
            not d and len(values[name]) == len(base),
            f"{len(d)} values differ {d[:5]}",
        )
        rows.append([name, f".{ext}", SEPARATOR_NAMES[sep], len(values[name]), len(d), len(raw)])
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "extension", "separator", "compared values", "values that differ", "file name only"])
        w.writerows(rows)

    passed = sum(1 for _n, ok, _d in checks if ok)
    date = e1.utc()[:10]
    lines = [
        f"{EXP} RESULT {date} (UTC). Plan: scripts/oat/E3_PLAN.txt.",
        f"Program: commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}. "
        f"Python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}.",
        f"Data: E3_sites.csv md5 {env['E3_sites_md5']}, E3_new_rows.csv md5 {env['E3_new_rows_md5']}.",
        f"Cases: {len(DESIGN)}. Compared values in the base case: {len(base)}.",
        f"Controls passed: {controls_ok}. A run with a failed control is void.",
        f"Checks passed: {passed} of {len(checks)}.",
        "",
    ]
    lines += [f"{'PASS' if ok else 'FAIL'}  {n}" + (f"  [{d}]" if d and not ok else "") for n, ok, d in checks]
    lines += ["", "Files: design.csv, values.csv, comparison.csv, env.json, NOTEBOOK.txt, cases/<case>/."]
    (out / f"RESULT_{date}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    note(f"end. controls passed {controls_ok}. checks passed {passed} of {len(checks)}")
    print("\n".join(lines))
    return 0 if passed == len(checks) and controls_ok else 1


if __name__ == "__main__":
    sys.exit(main())

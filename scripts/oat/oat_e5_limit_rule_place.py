"""E5: one-at-a-time (OAT) test of the detection-limit rule sent with Model Preprocessing.

Purpose: show that the rule gives the same results from /preprocess as from the upload,
and that a file with such values does not train without a rule.
Input: none. The script writes the E3 base file (numpy seed 20261221).
Test: the plan is scripts/oat/E5_PLAN.txt. Three base runs and six cases.
Output: <out>/cases/<case>/ with every response and file, design.csv, values.csv, comparison.csv,
env.json, NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e5_limit_rule_place.py --out <folder>   (about 1 minute)
"""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oat_e1_features as e1  # noqa: E402
import oat_e2_audit_fixes as e2  # noqa: E402
import oat_e3_text_formats as e3  # noqa: E402

EXP = "E5"

# name, kind, rule with the upload, rules with /preprocess in order
DESIGN = [
    ("c000_base_a", "base", "half", ()),
    ("c001_base_b", "base", "half", ()),
    ("c010_half_at_preprocess", "case", None, ("half",)),
    ("c020_limit_at_upload", "case", "limit", ()),
    ("c021_limit_at_preprocess", "case", None, ("limit",)),
    ("c022_half_then_limit", "case", None, ("half", "limit")),
    ("c030_no_rule", "case", None, ()),
    ("c040_text_at_preprocess", "case", None, ("text",)),
    ("c999_base_c", "base", "half", ()),
]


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

    support = Path(tempfile.mkdtemp(prefix="digiterra_E5_support_"))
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

    base_text = e3.base_csv_text()
    (out / "E5_sites.csv").write_text(base_text, encoding="utf-8", newline="")
    (out / "E5_new_rows.csv").write_text(e3.NEW_ROWS, encoding="utf-8", newline="")
    env = {
        "experiment": EXP,
        "started_utc": e1.utc(),
        "commit": git("rev-parse", "HEAD"),
        "working_tree_changed": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "E5_sites_md5": e1.md5(base_text.encode()),
        "E5_new_rows_md5": e1.md5(e3.NEW_ROWS.encode()),
    }
    (out / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    note(
        f"start. commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}, "
        f"python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}"
    )

    with open(out / "design.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "kind", "item", "base value", "rule with the upload", "rules with /preprocess"])
        for name, kind, upload_rule, rules in DESIGN:
            w.writerow(
                [
                    name,
                    kind,
                    "place and value of the rule",
                    "half with the upload",
                    upload_rule or "none",
                    " then ".join(rules) or "none",
                ]
            )

    outcomes = {}
    for name, _kind, upload_rule, rules in DESIGN:
        case_dir = cases_dir / name
        if (case_dir / "done.txt").exists():
            note(f"{name}: finished in an earlier start, skipped")
            outcomes[name] = read_json(case_dir / "outcome.json") or {}
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        outcome = e3.run_case(
            app,
            get_result,
            case_dir,
            "csv",
            ",",
            base_text,
            e3.NEW_ROWS,
            upload_rule=upload_rule,
            preprocess_rules=rules,
        )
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

    def differing(a, b):
        return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))

    base = values["c000_base_a"]
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    check("base case finished with predictions", outcomes["c000_base_a"]["failed_step"] is None and len(base) > 50)
    for other in ("c001_base_b", "c999_base_c"):
        d = differing(base, values[other])
        check(f"control: c000_base_a equals {other}", not d, f"{len(d)} values differ {d[:5]}")
    neg = differing(base, values["c020_limit_at_upload"])
    check(
        "negative control: rule limit changes the prediction for the new row with <0.5",
        "csv|prediction[1]" in neg,
        f"{len(neg)} values differ",
    )
    controls_ok = all(ok for _n, ok, _d in checks)

    upload = (read_json(cases_dir / "c010_half_at_preprocess" / "upload_response.json") or {}).get("body") or {}
    check(
        "c010: the upload counts 1 value and replaces none",
        upload.get("detection_limit_count") == 1 and "detection_limits" not in upload,
        json.dumps({k: upload.get(k) for k in ("detection_limit_count", "detection_limits_note")}),
    )
    d = differing(values["c010_half_at_preprocess"], base)
    check(f"c010: every compared value equals the base ({len(base)} values)", not d, f"{len(d)} differ {d[:5]}")
    limit = values["c020_limit_at_upload"]
    for name in ("c021_limit_at_preprocess", "c022_half_then_limit"):
        d = differing(values[name], limit)
        check(
            f"{name[:4]}: every compared value equals c020 ({len(limit)} values)",
            not d and len(limit) > 50,
            f"{len(d)} differ {d[:5]}",
        )
    stopped = read_json(cases_dir / "c030_no_rule" / "preprocess_response.json") or {}
    message = str((stopped.get("body") or {}).get("error"))
    check(
        "c030: /preprocess answers 400 and names column b",
        stopped.get("status") == 400
        and "these columns: b." in message
        and outcomes["c030_no_rule"]["failed_step"] == "preprocess",
        message,
    )
    check("c030: no run started", not (cases_dir / "c030_no_rule" / "result.json").exists())
    text_codes = values["c040_text_at_preprocess"].get("note|data_check_codes", "").split()
    # Expected response changed on 2026-12-21 (see the correction at the end of E5_PLAN.txt).
    # A column of numbers with a few text cells is a blocking data check, so the run stops
    # at training and the message names column b and the replacement rule.
    c040 = outcomes["c040_text_at_preprocess"]
    c040_error = str(c040.get("error") or "")
    check(
        "c040: the data check stops the run, names column b and points to the replacement rule",
        c040["failed_step"] == "training"
        and "Column 'b'" in c040_error
        and "Select a replacement rule for values below a detection limit in Model Preprocessing" in c040_error,
        f"{c040} {text_codes}",
    )

    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "case",
                "failed step",
                "values that differ from base",
                "values that differ from c020",
                "prediction for <0.5",
            ]
        )
        for name, *_ in DESIGN:
            w.writerow(
                [
                    name,
                    outcomes[name].get("failed_step") or "",
                    len(differing(values[name], base)),
                    len(differing(values[name], limit)),
                    values[name].get("csv|prediction[1]", ""),
                ]
            )

    passed = sum(1 for _n, ok, _d in checks if ok)
    date = e1.utc()[:10]
    lines = [
        f"{EXP} RESULT {date} (UTC). Plan: scripts/oat/E5_PLAN.txt.",
        f"Program: commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}. "
        f"Python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}.",
        f"Data: E5_sites.csv md5 {env['E5_sites_md5']}, E5_new_rows.csv md5 {env['E5_new_rows_md5']}.",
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

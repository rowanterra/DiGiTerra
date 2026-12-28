"""E4: one-at-a-time (OAT) test of the fixes of the second pipeline audit of 2026-12-21.

Purpose: show that each fix changes the output that the audit finding names.
Input: none. The script writes the base file from the E2 table (numpy seed 20261221).
Test: the plan is scripts/oat/E4_PLAN.txt. Three base runs, ten cases, one negative control.
Output: <out>/cases/<case>/ with every response and file, design.csv, values.csv, comparison.csv,
env.json, NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e4_second_audit.py --out <folder>   (about 1 minute)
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

EXP = "E4"
NEW_ROWS = e2.NEW_ROWS
NEW_POINT = "a,b,c\n<5.,0.1,0.2\n2.5,0.1,0.2\n0.5,0.1,0.2\n-0.3,0.4,0.6\n"
NEW_POINT_X110 = "a,b,c\n<5.5,0.1,0.2\n2.75,0.1,0.2\n0.5,0.1,0.2\n-0.3,0.4,0.6\n"
NEW_ABOVE = "a,b,c\n>100,0.1,0.2\n100,0.1,0.2\n0.5,0.1,0.2\n-0.3,0.4,0.6\n"
NEW_MEASURED = "a,b,c,y\n0.5,0.1,0.2,<0.5\n1.0,0.1,0.2,23.2\n0.2,0.1,0.2,20.5\n-0.3,0.4,0.6,19.4\n"
NEW_FAR = "a,b,c\n0.5,0.1,0.2\n500,0.1,0.2\n1.0,0.1,0.2\n-0.3,0.4,0.6\n"

BASE_REQUEST = dict(e2.BASE_REQUEST, filename="E4_sites.csv")
GROUP = dict(splitMethod="group", splitColumn=0)
TIME = dict(splitMethod="time", splitColumn=5)

# name, kind, item, base value, case value, request changes, new rows, output type
DESIGN = [
    ("c000_base_a", "base", "control", "", "", {}, NEW_ROWS, "Regressor"),
    ("c001_base_b", "base", "control", "", "", {}, NEW_ROWS, "Regressor"),
    ("c010_lassocv", "case", "model", "Linear", "LassoCV", dict(models="LassoCV"), NEW_ROWS, "Regressor"),
    (
        "c011_lassocv_group",
        "pair",
        "model, split",
        "Linear, random",
        "LassoCV, group on site",
        dict(models="LassoCV", **GROUP),
        NEW_ROWS,
        "Regressor",
    ),
    (
        "c012_lassocv_time",
        "pair",
        "model, split",
        "Linear, random",
        "LassoCV, time on t",
        dict(models="LassoCV", **TIME),
        NEW_ROWS,
        "Regressor",
    ),
    ("c020_limit_point", "case", "new row a", "0.5", "<5. and twin 2.5", {}, NEW_POINT, "Regressor"),
    ("c021_limit_point_x110", "case", "new row a", "0.5", "<5.5 and twin 2.75", {}, NEW_POINT_X110, "Regressor"),
    ("c030_above_limit", "case", "new row a", "0.5", ">100 and twin 100", {}, NEW_ABOVE, "Regressor"),
    (
        "c040_measured_limit",
        "case",
        "new rows column y",
        "none",
        "measured, one cell <0.5",
        {},
        NEW_MEASURED,
        "Regressor",
    ),
    ("c050_units", "case", "units", "none", "mg/L", dict(units="mg/L"), NEW_ROWS, "Regressor"),
    (
        "c060_radius",
        "case",
        "model",
        "Linear",
        "RadiusNeighbors radius 0.5",
        dict(models="RadiusNeighbors", hyperparameters={"radius": 0.5}, nonreq=True),
        NEW_FAR,
        "Regressor",
    ),
    (
        "c070_cluster_group",
        "pair",
        "model, split",
        "Linear, random",
        "kmeans, group on site",
        dict(models="kmeans", predictors=[], hyperparameters={"n_clusters": 3}, nonreq=True, **GROUP),
        NEW_ROWS,
        "Cluster",
    ),
    ("c900_seed_34", "negative control", "seedValue", "33", "34", dict(seedValue=34), NEW_ROWS, "Regressor"),
    ("c999_base_c", "base", "control", "", "", {}, NEW_ROWS, "Regressor"),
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

    support = Path(tempfile.mkdtemp(prefix="digiterra_E4_support_"))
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

    base_text = e2.base_csv_text()
    (out / "E4_sites.csv").write_text(base_text, encoding="utf-8", newline="")
    (out / "E4_new_rows.csv").write_text(NEW_ROWS, encoding="utf-8", newline="")
    env = {
        "experiment": EXP,
        "started_utc": e1.utc(),
        "commit": git("rev-parse", "HEAD"),
        "working_tree_changed": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "E4_sites_md5": e1.md5(base_text.encode()),
        "E4_new_rows_md5": e1.md5(NEW_ROWS.encode()),
    }
    (out / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    note(
        f"start. commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}, "
        f"python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}"
    )

    with open(out / "design.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "kind", "item", "base value", "case value", "request changes", "new rows"])
        for name, kind, item, base_value, case_value, changes, new_rows, _otype in DESIGN:
            w.writerow([name, kind, item, base_value, case_value, json.dumps(changes, sort_keys=True), new_rows])

    outcomes = {}
    for name, _kind, _item, _bv, _cv, changes, new_rows, output_type in DESIGN:
        case_dir = cases_dir / name
        if (case_dir / "done.txt").exists():
            note(f"{name}: finished in an earlier start, skipped")
            outcomes[name] = read_json(case_dir / "outcome.json") or {}
            continue
        request = dict(BASE_REQUEST, **changes)
        case_dir.mkdir(parents=True, exist_ok=True)
        e1.save(case_dir, "new_rows.csv", new_rows.encode())
        res = e1.run_case(app, get_result, case_dir, base_text, "half", request, output_type, new_rows)
        outcome = {"failed_step": res.get("failed_step"), "error": res.get("error")}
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

    base = values["c000_base_a"]
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    def differing(a, b):
        return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))

    def result(name):
        return read_json(cases_dir / name / "result.json") or {}

    def codes(name):
        return values[name].get("note|data_check_codes", "").split()

    def predict_body(name):
        return (read_json(cases_dir / name / "predict_response.json") or {}).get("body") or {}

    def split_note(name):
        return str(result(name).get("split_note") or "")

    for other in ("c001_base_b", "c999_base_c"):
        d = differing(base, values[other])
        check(f"control: c000_base_a equals {other}", not d, f"{len(d)} values differ {d[:5]}")
    neg = differing(base, values["c900_seed_34"])
    check(
        "negative control: seed 34 changes the test metrics",
        any(k.startswith("metric|val") for k in neg),
        f"{len(neg)} values differ",
    )
    controls_ok = all(ok for _n, ok, _d in checks)

    for name, kind, *_ in DESIGN:
        if kind in ("case", "pair"):
            o = outcomes[name]
            check(
                f"{name}: the run finishes", o.get("failed_step") is None, f"{o.get('failed_step')}: {o.get('error')}"
            )

    built_in = "built-in penalty search of the model used"
    check("c010: no built-in fold note with a random split", built_in not in split_note("c010_lassocv"))
    check(
        "c011: built-in penalty search on grouped folds",
        f"{built_in} grouped folds" in split_note("c011_lassocv_group"),
        split_note("c011_lassocv_group"),
    )
    check(
        "c012: built-in penalty search on time-ordered folds",
        f"{built_in} time-ordered folds" in split_note("c012_lassocv_time"),
        split_note("c012_lassocv_time"),
    )
    for name, token, twin in (
        ("c020_limit_point", "<5.", "2.5"),
        ("c021_limit_point_x110", "<5.5", "2.75"),
        ("c030_above_limit", ">100", "100"),
    ):
        p = e2.predicted(cases_dir / name)
        check(
            f"{name[:4]}: prediction for {token} equals prediction for {twin}",
            len(p) == 4 and p[0] == p[1],
            f"predictions {p[:2]}",
        )
    limit_note = str(predict_body("c020_limit_point").get("detection_limits_note"))
    check(
        "c020: the response names column a",
        "The column 'a' has 1 value below a detection limit." in limit_note,
        limit_note,
    )
    above_note = str(predict_body("c030_above_limit").get("detection_limits_note"))
    check(
        "c030: the response states 1 above a limit",
        "The column 'a' has 1 value above a detection limit." in above_note,
        above_note,
    )
    measured = predict_body("c040_measured_limit").get("check") or {}
    check(
        "c040: measured check reports n 3, dropped 1, not numeric 1",
        (measured.get("n"), measured.get("dropped"), measured.get("not_numeric")) == (3, 1, 1),
        json.dumps({k: measured.get(k) for k in ("found", "n", "dropped", "not_numeric")}),
    )
    base_check = predict_body("c000_base_a").get("check") or {}
    check("base: no measured column in the new rows", base_check.get("found") is False)
    units = (predict_body("c050_units").get("uncertainty_summary") or {}).get("units")
    check("c050: the interval summary states mg/L", units == "mg/L", f"units {units!r}")
    base_units = (predict_body("c000_base_a").get("uncertainty_summary") or {}).get("units")
    check("base: the interval summary has no units", base_units == "", f"units {base_units!r}")
    metric_diff = [k for k in differing(base, values["c050_units"]) if k.startswith("metric|")]
    check("c050: every training metric equals the base value", not metric_diff, f"{metric_diff[:5]}")
    radius_notes = predict_body("c060_radius").get("prediction_notes") or []
    check("c060: data check radius_fallback is present", "radius_fallback" in codes("c060_radius"))
    check(
        "c060: the prediction response states rows with no training row inside the radius",
        any("no training row inside the radius" in n for n in radius_notes),
        json.dumps(radius_notes),
    )
    base_notes = predict_body("c000_base_a").get("prediction_notes") or []
    check(
        "base: no radius check and no prediction note about the radius",
        "radius_fallback" not in codes("c000_base_a") and not any("radius" in n for n in base_notes),
        json.dumps(base_notes),
    )
    check(
        "c070: the clustering split keeps each site in one half",
        "no group is in both halves" in split_note("c070_cluster_group"),
        split_note("c070_cluster_group"),
    )

    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "kind", "failed step", "values that differ from base", "test R2", "split note"])
        for name, kind, *_ in DESIGN:
            w.writerow(
                [
                    name,
                    kind,
                    outcomes[name].get("failed_step") or "",
                    len(differing(base, values[name])),
                    values[name].get("metric|valscore", ""),
                    split_note(name),
                ]
            )

    passed = sum(1 for _n, ok, _d in checks if ok)
    date = e1.utc()[:10]
    lines = [
        f"{EXP} RESULT {date} (UTC). Plan: scripts/oat/E4_PLAN.txt.",
        f"Program: commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}. "
        f"Python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}.",
        f"Data: E4_sites.csv md5 {env['E4_sites_md5']}, E4_new_rows.csv md5 {env['E4_new_rows_md5']}.",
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

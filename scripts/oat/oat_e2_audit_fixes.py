"""E2: one-at-a-time (OAT) test of the fixes of the pipeline audit of 2026-12-21.

Purpose  Change one item at a time from a base case and check the response that each fix
         is expected to give, with base-run controls and a negative control.
         The plan is scripts/oat/E2_PLAN.txt, written before the first run.
Input    A checkout of rowanterra/DiGiTerra and its Python environment. The data files are
         made by this script with a fixed seed.
Test     The program runs through its routes (/upload, /preprocess, /process, /predict,
         /download) with the Flask test client. One session per case.
Output   <out>/cases/<case>/ (inputs, request, responses, workbook, bundle, done.txt), and at
         run level design.csv, values.csv, comparison.csv, env.json, NOTEBOOK.txt,
         RESULT_<date>.txt, E2_response.pdf/.png with E2_response_data.csv.
Run      python scripts/oat/oat_e2_audit_fixes.py --out /path/to/E2_out
         A restart skips each case that has done.txt. Exit code 0 means every check passed.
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oat_e1_features as e1  # noqa: E402

EXP = "E2"
SEED = 20261221

# ---------------------------------------------------------------- data files


def base_csv_text() -> str:
    import numpy as np

    rng = np.random.default_rng(SEED)
    sizes = [120] + [10] * 18
    lines = ["site,a,b,c,kind,t,y"]
    order = rng.permutation(300)
    row = 0
    for s, size in enumerate(sizes):
        for _ in range(size):
            a, b = rng.normal(), rng.normal()
            c = 0.0 if row % 25 == 3 else abs(rng.normal()) + 0.1
            y = 3 * a + b + 20 + rng.normal(scale=0.3)
            lines.append(f"S{s:02d},{a:.6f},{b:.6f},{c:.6f},{'pqr'[row % 3]},{int(order[row])},{y:.6f}")
            row += 1
    return "\n".join(lines) + "\n"


def edit_first_30(text: str) -> str:
    """The header and the first 30 data rows of site S00, so every row is from one site."""
    return "\n".join(text.split("\n")[:31]) + "\n"


def edit_target_zeros(text: str) -> str:
    """Target of data rows 1 to 5 set to 0. A text edit of the last field alone."""
    lines = text.split("\n")
    for i in range(1, 6):
        lines[i] = lines[i].rsplit(",", 1)[0] + ",0"
    return "\n".join(lines)


def rows_without_zero(text: str) -> int:
    count = 0
    for line in text.strip().split("\n")[1:]:
        f = line.split(",")
        if all(float(f[j]) != 0 for j in (1, 2, 3, 5, 6)):
            count += 1
    return count


NEW_ROWS = "a,b,c\n0.5,0.1,0.2\n10,0.1,0.2\n1000,0.1,0.2\n-0.3,0.4,0.6\n"
NEW_ROWS_X110 = NEW_ROWS.replace("\n10,", "\n11,")
NEW_LIMIT = "a,b,c\n<0.5,0.1,0.2\n0.25,0.1,0.2\n0.5,0.1,0.2\n-0.3,0.4,0.6\n"
NEW_LIMIT_X110 = "a,b,c\n<0.55,0.1,0.2\n0.275,0.1,0.2\n0.5,0.1,0.2\n-0.3,0.4,0.6\n"
NEW_FORMULA = "a,b,c,id\n0.5,0.1,0.2,=1+1\n10,0.1,0.2,@x\n1000,0.1,0.2,plain\n-0.3,0.4,0.6,-5\n"

BASE_REQUEST = dict(e1.BASE_REQUEST, filename="E2_sites.csv", indicators=[1, 2, 3], predictors=[6])
CAP = dict(modelingMode="advanced", outlierMethod="IQR", outlierAction="cap")
SEARCH = dict(modelingMode="advanced", models="Ridge", hyperparameterSearch="grid", searchCVFolds=3)

# name, kind, item, base value, case value, data edit, request changes, new rows
DESIGN = [
    ("c000_base_a", "base", "control", "", "", None, {}, NEW_ROWS),
    ("c001_base_b", "base", "control", "", "", None, {}, NEW_ROWS),
    (
        "c010_automl",
        "case",
        "modelingMode",
        "simple, Linear",
        "automl, no model",
        None,
        dict(modelingMode="automl", models="", taskType="Numeric"),
        NEW_ROWS,
    ),
    ("c020_cap", "case", "outlier handling", "none", "IQR, cap", None, CAP, NEW_ROWS),
    ("c021_cap_x110", "case", "new row a (with c020)", "10", "11", None, CAP, NEW_ROWS_X110),
    (
        "c030_zero_all",
        "case",
        "zero rule",
        "none",
        "remove rows, All columns",
        None,
        dict(dropZero="all", zeroHandle="drop"),
        NEW_ROWS,
    ),
    (
        "c040_group",
        "case",
        "split method",
        "random",
        "group on site",
        None,
        dict(splitMethod="group", splitColumn=0),
        NEW_ROWS,
    ),
    (
        "c050_time_search",
        "pair",
        "split method + search",
        "random, none",
        "time on t, grid",
        None,
        dict(SEARCH, splitMethod="time", splitColumn=5),
        NEW_ROWS,
    ),
    (
        "c051_group_cut_search",
        "pair",
        "group split + removal + search",
        "random, none, none",
        "group on site, IQR remove, grid",
        None,
        dict(SEARCH, splitMethod="group", splitColumn=0, outlierMethod="IQR", outlierAction="remove"),
        NEW_ROWS,
    ),
    ("c060_limit_new_column", "case", "new row a", "0.5", "<0.5 and twin 0.25", None, {}, NEW_LIMIT),
    ("c061_limit_x110", "case", "new row a", "0.5", "<0.55 and twin 0.275", None, {}, NEW_LIMIT_X110),
    ("c070_small_test", "case", "training rows", "300", "30", "first30", {}, NEW_ROWS),
    (
        "c080_zero_target_log",
        "pair",
        "target zeros + constant + log",
        "none",
        "5 zeros, 0.01 on target, log",
        "zeros",
        dict(dropZero="target", zeroHandle="0.01", targetTransform="log"),
        NEW_ROWS,
    ),
    (
        "c081_zero_target_mean",
        "case",
        "target zeros + mean on target",
        "none",
        "5 zeros, mean on target",
        "zeros",
        dict(dropZero="target", zeroHandle="mean"),
        NEW_ROWS,
    ),
    ("c090_formula_text", "case", "new rows text column", "absent", "cells =1+1 and @x", None, {}, NEW_FORMULA),
    ("c900_seed_34", "negative", "seedValue", "33", "34", None, dict(seedValue=34), NEW_ROWS),
    ("c999_base_c", "base", "control", "", "", None, {}, NEW_ROWS),
]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def predictions(case_dir: Path):
    path = case_dir / "predictions.csv"
    if not path.exists():
        return [], []
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))
    return rows[0], rows[1:]


def predicted(case_dir: Path):
    header, rows = predictions(case_dir)
    col = next((i for i, h in enumerate(header) if h.startswith("Predicted")), None)
    return [float(r[col]) for r in rows] if col is not None else []


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out", required=True, help="folder for the outputs of this run")
    args = parser.parse_args()
    repo, out = Path(args.repo).resolve(), Path(args.out).resolve()
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    support = Path(tempfile.mkdtemp(prefix="digiterra_E2_support_"))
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
    data_files = {None: base_text, "first30": edit_first_30(base_text), "zeros": edit_target_zeros(base_text)}
    (out / "E2_sites.csv").write_text(base_text, encoding="utf-8", newline="")
    (out / "E2_new_rows.csv").write_text(NEW_ROWS, encoding="utf-8", newline="")
    env = {
        "experiment": EXP,
        "started_utc": e1.utc(),
        "commit": git("rev-parse", "HEAD"),
        "working_tree_changed": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "E2_sites_md5": e1.md5(base_text.encode()),
        "E2_new_rows_md5": e1.md5(NEW_ROWS.encode()),
    }
    (out / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    note(
        f"start. commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}, "
        f"python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}"
    )
    zeros_changed = e1.changed_columns(base_text, data_files["zeros"])
    note(f"case file check: the target-zero edit changes these columns: {zeros_changed}")

    with open(out / "design.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "kind", "item", "base value", "case value", "data file", "request changes"])
        for name, kind, item, base_value, case_value, edit, changes, _new in DESIGN:
            w.writerow([name, kind, item, base_value, case_value, edit or "base", json.dumps(changes, sort_keys=True)])

    outcomes = {}
    for name, _kind, _item, _bv, _cv, edit, changes, new_rows in DESIGN:
        case_dir = cases_dir / name
        if (case_dir / "done.txt").exists():
            note(f"{name}: finished in an earlier start, skipped")
            outcomes[name] = read_json(case_dir / "outcome.json") or {}
            continue
        request = dict(BASE_REQUEST, **changes)
        case_dir.mkdir(parents=True, exist_ok=True)
        e1.save(case_dir, "new_rows.csv", new_rows.encode())
        res = e1.run_case(app, get_result, case_dir, data_files[edit], "half", request, "Regressor", new_rows)
        outcome = {"failed_step": res.get("failed_step"), "error": res.get("error")}
        e1.dump(case_dir, "outcome.json", outcome)
        size = sum(p.stat().st_size for p in case_dir.iterdir())
        (case_dir / "done.txt").write_text(e1.utc(), encoding="utf-8")
        outcomes[name] = outcome
        note(f"{name}: saved {size} bytes, failed step {outcome['failed_step']}")

    values = {name: e1.case_values(cases_dir / name)[0] for name, *_ in DESIGN}
    for name in values:
        for i, v in enumerate(predicted(cases_dir / name)):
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

    # Controls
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

    def result(name):
        return read_json(cases_dir / name / "result.json") or {}

    def codes(name):
        return values[name].get("note|data_check_codes", "").split()

    def predict_body(name):
        return (read_json(cases_dir / name / "predict_response.json") or {}).get("body") or {}

    base_n = (e1.number(base, "metric|train_n"), e1.number(base, "metric|test_n"))
    check(
        "base: no fix-related data check",
        not ({"interval_not_measured", "target_zeros_replaced"} & set(codes("c000_base_a"))),
    )
    check("base: predictions.csv has lower_90", "lower_90" in predictions(cases_dir / "c000_base_a")[0])

    comparison = result("c010_automl").get("model_comparison") or {}
    train_n = e1.number(values["c010_automl"], "metric|train_n")
    check(
        "c010: comparison rows equal the training rows",
        comparison.get("rows") == 240 and (train_n in (None, 240.0)),
        f"rows {comparison.get('rows')}, train_n {train_n}",
    )
    check(
        "c010: note states that the 60 test rows were not used",
        "60 test rows were not used" in str(comparison.get("note")),
    )

    p20, p21 = predicted(cases_dir / "c020_cap"), predicted(cases_dir / "c021_cap_x110")
    check(
        "c020: predictions for a = 10 and a = 1000 are equal",
        len(p20) == 4 and e1.fmt(p20[1]) == e1.fmt(p20[2]),
        str(p20),
    )
    check(
        "c020: response states 2 limited feature values",
        "2 feature values" in str(predict_body("c020_cap").get("outlier_capping_note")),
    )
    check(
        "c020: base predictions for a = 10 and a = 1000 differ",
        len(predicted(cases_dir / "c000_base_a")) == 4
        and e1.fmt(predicted(cases_dir / "c000_base_a")[1]) != e1.fmt(predicted(cases_dir / "c000_base_a")[2]),
    )
    check(
        "c021: every prediction equal to c020", [e1.fmt(v) for v in p20] == [e1.fmt(v) for v in p21] and len(p21) == 4
    )

    expected_rows = rows_without_zero(base_text)
    n30 = (e1.number(values["c030_zero_all"], "metric|train_n") or 0) + (
        e1.number(values["c030_zero_all"], "metric|test_n") or 0
    )
    check(
        "c030: rows kept equal the rows with no 0 in a numeric column",
        n30 == expected_rows and expected_rows < 300,
        f"kept {n30}, expected {expected_rows}",
    )

    note40 = values["c040_group"].get("note|split_note", "")
    t40, tr40 = e1.number(values["c040_group"], "metric|test_n"), e1.number(values["c040_group"], "metric|train_n")
    check("c040: no site in both halves", "no group is in both halves" in note40, note40)
    check(
        "c040: share of test rows within 0.05 of 0.20",
        t40 is not None and tr40 is not None and abs(t40 / (t40 + tr40) - 0.2) <= 0.05,
        f"test {t40}, train {tr40}",
    )

    note50 = values["c050_time_search"].get("note|split_note", "")
    check("c050: search used time-ordered folds", "time-ordered folds" in note50, note50)
    note51 = values["c051_group_cut_search"].get("note|split_note", "")
    check(
        "c051: search used grouped folds and no random folds",
        "grouped folds" in note51 and "random folds" not in note51,
        note51,
    )

    for name, text in (("c060_limit_new_column", "<0.5 equals 0.25"), ("c061_limit_x110", "<0.55 equals 0.275")):
        p = predicted(cases_dir / name)
        check(
            f"{name}: prediction for {text}",
            len(p) == 4 and e1.fmt(p[0]) == e1.fmt(p[1]),
            str(p) + str(predict_body(name).get("error", "")),
        )
    check(
        "c060: response names column a",
        "The column 'a' has 1 value below a detection limit."
        in str(predict_body("c060_limit_new_column").get("detection_limits_note")),
    )
    p60, p61 = predicted(cases_dir / "c060_limit_new_column"), predicted(cases_dir / "c061_limit_x110")
    check(
        "c061: prediction differs from c060 for the changed limit",
        len(p60) == 4 and len(p61) == 4 and e1.fmt(p60[0]) != e1.fmt(p61[0]),
    )

    check(
        "c070: data check interval_not_measured",
        "interval_not_measured" in codes("c070_small_test"),
        str(codes("c070_small_test")),
    )
    check(
        "c070: predictions.csv has no lower_90",
        predictions(cases_dir / "c070_small_test")[0] != []
        and "lower_90" not in predictions(cases_dir / "c070_small_test")[0],
    )

    o80 = outcomes.get("c080_zero_target_log") or {}
    check("c080: run stops and states 5 values of 0", "5 values of 0" in str(o80.get("error")), str(o80))
    check(
        "c081: data check target_zeros_replaced",
        "target_zeros_replaced" in codes("c081_zero_target_mean"),
        str(codes("c081_zero_target_mean")),
    )

    header90, rows90 = predictions(cases_dir / "c090_formula_text")
    ids = [r[header90.index("id")] for r in rows90] if "id" in header90 else []
    check("c090: formula text has a leading apostrophe", ids == ["'=1+1", "'@x", "plain", "-5"], str(ids))
    check(
        "c090: predictions equal to base",
        [e1.fmt(v) for v in predicted(cases_dir / "c090_formula_text")]
        == [e1.fmt(v) for v in predicted(cases_dir / "c000_base_a")],
    )

    rows = []
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "kind", "item", "values that differ from c000_base_a", "test R2", "test R2 minus base"])
        base_r2 = e1.number(base, "metric|valscore")
        for name, kind, item, *_ in DESIGN:
            r2 = e1.number(values[name], "metric|valscore")
            delta = "" if r2 is None or base_r2 is None else f"{r2 - base_r2:.6g}"
            row = [name, kind, item, len(differing(base, values[name])), "" if r2 is None else f"{r2:.6g}", delta]
            w.writerow(row)
            rows.append(row)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        with open(out / "E2_response_data.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["case", "values that differ from base", "test R2 minus base"])
            for r in rows:
                w.writerow([r[0], r[3], r[5]])
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
        names = [r[0] for r in rows][::-1]
        axes[0].plot([r[3] for r in rows][::-1], names, "o", color="black", markersize=4)
        axes[0].set_xlabel("Values that differ from the base case (count)")
        axes[0].set_title(f"Compared values, base has {len(base)}", fontsize=9)
        axes[1].plot(
            [float(r[5]) if r[5] else float("nan") for r in rows][::-1], names, "o", color="black", markersize=4
        )
        axes[1].axvline(0, color="black", linewidth=0.5)
        axes[1].set_xlabel("Test R2 minus base")
        axes[1].set_title(f"Test R2, base {base_r2:.4f}" if base_r2 is not None else "Test R2", fontsize=9)
        for ax in axes:
            ax.tick_params(labelsize=7)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "E2_response.pdf")
        fig.savefig(out / "E2_response.png", dpi=200)
        plt.close(fig)
    except Exception as e:  # The figure is a record, not a check.
        note(f"figure not written: {e}")

    passed = sum(1 for _n, ok, _d in checks if ok)
    date = e1.utc()[:10]
    lines = [
        f"{EXP} RESULT {date} (UTC). Plan: scripts/oat/E2_PLAN.txt.",
        f"Program: commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}. "
        f"Python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}.",
        f"Data: E2_sites.csv md5 {env['E2_sites_md5']}, E2_new_rows.csv md5 {env['E2_new_rows_md5']}.",
        f"Cases: {len(DESIGN)}. Base training and test rows: {base_n}.",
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

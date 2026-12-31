"""E14: one-at-a-time test of Join a Second File.

Purpose: check that a join gives the table of an independent pandas merge, and that each join
setting changes the table only when the files give the setting something to act on.
Input: examples/diabetes.csv, written as a first file
and a second file with the column sample in both. Test: each case changes one item of
the files or of the join settings; the joined table is compared with a pandas merge that
the script makes, the counts of the check are compared with counts of the script, and
the scores of a run on the joined table are compared with the base case.
Output: cases/, reference.csv, design.csv, values.csv, env.json, NOTEBOOK.txt,
RESULT_<date>.txt.
Run: python scripts/oat/oat_e14_join.py --out <folder>
"""

import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app import app  # noqa: E402
from python_scripts.preprocessing.progress_tracker import get_result  # noqa: E402

DATA = ROOT / "examples" / "diabetes.csv"
SCORES = {"Test R2": "valscore", "Test RMSE": "valrmse", "Test MAE": "valmae"}
FIRST_COLUMNS = ["sample", "age", "sex", "bmi", "bp", "s1", "s2", "s3", "target"]
SECOND_COLUMNS = ["sample", "s4", "s5", "s6"]
PERMUTATION_SEED = 14
TOLERANCE = 1e-12

RUN = dict(
    hyperparameters={},
    nonreq=False,
    scaler="standard",
    units="",
    sigfig=10,
    seedValue=33,
    testSize="0.20",
    stratifyBool=False,
    dropMissing="all",
    imputeStrategy="none",
    dropZero="none",
    quantileBinDict={"quantile": 0, "bin": 0, "binsLabel": ""},
    useTransformer="No",
    transformerCols=[],
    filename="first.csv",
    crossValidationType="None",
    modelingMode="simple",
    indicators=[1, 2, 3, 4, 5, 6, 7, 9, 10, 11],
    predictors=[8],
    models="Ridge",
)
BASE_SETTINGS = {"first_key": "sample", "second_key": "sample", "keep": "all", "repeated": "stop", "ignore_case": False}


def source_cells():
    """The cells of the source file as text, with the column sample in front."""
    with open(DATA, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    return ["sample", *header], [[f"S{i + 1:04d}", *row] for i, row in enumerate(body)]


def table_text(header, rows, columns):
    index = [header.index(c) for c in columns]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows([[row[i] for i in index] for row in rows])
    return out.getvalue()


def base_files():
    header, rows = source_cells()
    order = np.random.default_rng(PERMUTATION_SEED).permutation(len(rows)).tolist()
    return {
        "reference": table_text(header, rows, [*FIRST_COLUMNS, "s4", "s5", "s6"]),
        "first": table_text(header, rows, FIRST_COLUMNS),
        "second": table_text(header, [rows[i] for i in order], SECOND_COLUMNS),
    }


def _lines(text):
    lines = text.splitlines()
    return lines[0], lines[1:]


def second_reversed(text):
    head, body = _lines(text)
    return "\n".join([head, *reversed(body)]) + "\n"


def second_key_renamed(text):
    head, body = _lines(text)
    return "\n".join([head.replace("sample", "Sample ID", 1), *body]) + "\n"


def second_key_spaces(text):
    head, body = _lines(text)
    return "\n".join([head, *(" " + ln.replace(",", " ,", 1) for ln in body)]) + "\n"


def second_extra_column(text):
    head, body = _lines(text)
    return "\n".join([head + ",age", *(ln + ",7" for ln in body)]) + "\n"


def second_minus_44(text):
    head, body = _lines(text)
    return "\n".join([head, *body[:-44]]) + "\n"


def times_1_10(cell):
    return f"{float(cell) * 1.10:.10g}"


def second_repeats(text):
    head, body = _lines(text)
    more = []
    for line in body[:44]:
        cells = line.split(",")
        cells[2] = times_1_10(cells[2])
        more.append(",".join(cells))
    return "\n".join([head, *body, *more]) + "\n"


def second_keys_lower(text):
    head, body = _lines(text)
    return "\n".join([head, *(ln.replace("S", "s", 1) for ln in body)]) + "\n"


def second_one_cell(text):
    head, body = _lines(text)
    cells = body[0].split(",")
    cells[2] = times_1_10(cells[2])
    return "\n".join([head, ",".join(cells), *body[1:]]) + "\n"


def first_blank_keys(text):
    head, body = _lines(text)
    return "\n".join([head, *(ln[5:] if i % 10 == 9 else ln for i, ln in enumerate(body))]) + "\n"


# case, item, base value, case value, change of the second file, change of the first file,
# change of the settings, expectation, case that the scores are compared with
CASES = [
    ("c000_base_a", "", "", "", None, None, {}, "base", None),
    ("c001_base_b", "", "", "", None, None, {}, "base", None),
    (
        "c010_second_reversed",
        "row order of second.csv",
        "permutation",
        "reversed",
        second_reversed,
        None,
        {},
        "equal",
        None,
    ),
    (
        "c011_key_renamed",
        "name of the matching column of second.csv",
        "sample",
        "Sample ID",
        second_key_renamed,
        None,
        {"second_key": "Sample ID"},
        "equal",
        None,
    ),
    ("c012_key_spaces", "sample cells of second.csv", "S0001", "' S0001 '", second_key_spaces, None, {}, "equal", None),
    ("c013_keep_matching", "Rows to keep", "all", "matching", None, None, {"keep": "matching"}, "equal", None),
    (
        "c014_repeated_first",
        "rule for repeated values",
        "stop",
        "first",
        None,
        None,
        {"repeated": "first"},
        "equal",
        None,
    ),
    ("c015_ignore_case", "case option", "off", "on", None, None, {"ignore_case": True}, "equal", None),
    ("c016_extra_column", "columns of second.csv", "4", "5, with age", second_extra_column, None, {}, "extra", None),
    ("c020_second_minus_44", "rows of second.csv", "442", "398", second_minus_44, None, {}, "differs", None),
    (
        "c021_minus_44_matching",
        "Rows to keep, from c020",
        "all",
        "matching",
        second_minus_44,
        None,
        {"keep": "matching"},
        "scores_as",
        "c020_second_minus_44",
    ),
    ("c030_second_repeats", "rows of second.csv", "442", "486, 44 repeats", second_repeats, None, {}, "refused", None),
    (
        "c031_repeats_first",
        "rule for repeated values, from c030",
        "stop",
        "first",
        second_repeats,
        None,
        {"repeated": "first"},
        "equal",
        None,
    ),
    (
        "c032_repeats_all",
        "rule for repeated values, from c030",
        "stop",
        "all",
        second_repeats,
        None,
        {"repeated": "all"},
        "differs",
        None,
    ),
    ("c040_keys_lower", "sample cells of second.csv", "S0001", "s0001", second_keys_lower, None, {}, "refused", None),
    (
        "c041_lower_ignore_case",
        "case option, from c040",
        "off",
        "on",
        second_keys_lower,
        None,
        {"ignore_case": True},
        "equal",
        None,
    ),
    (
        "c050_first_blank_keys",
        "sample cells of first.csv",
        "442 filled",
        "44 blank",
        None,
        first_blank_keys,
        {},
        "differs",
        None,
    ),
    ("c060_one_cell", "one s5 cell of second.csv", "cell", "cell x 1.10", second_one_cell, None, {}, "one_cell", None),
    ("c999_base_c", "", "", "", None, None, {}, "base", None),
]
UNCHANGED = [
    ("route of the check", "/join/check", "one allowed value"),
    ("route of the join", "/join/apply", "one allowed value"),
    ("form field names", "file, firstColumns, secondColumns, keep, repeated, ignoreCase", "one allowed value"),
]
REFUSAL_TEXT = {
    "c030_second_repeats": "more than one row of the second file",
    "c040_keys_lower": "No row of the first file",
}


def now():
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def note(out, text):
    with open(out / "NOTEBOOK.txt", "a", encoding="utf-8") as f:
        f.write(f"{now()} {text}\n")


def _key_text(frame, name, ignore_case):
    text = frame[name].astype("string").str.strip()
    text = text.mask(text == "")
    return text.str.lower() if ignore_case else text


def expected(first_text, second_text, settings):
    """Counts and the joined table from pandas.merge. This code does not call the join of the application."""
    left = pd.read_csv(io.StringIO(first_text))
    right = pd.read_csv(io.StringIO(second_text))
    left_text = pd.read_csv(io.StringIO(first_text), dtype=str, keep_default_na=False)
    right_text = pd.read_csv(io.StringIO(second_text), dtype=str, keep_default_na=False)
    lk = _key_text(left_text, settings["first_key"], settings["ignore_case"])
    rk = _key_text(right_text, settings["second_key"], settings["ignore_case"])
    sides = pd.merge(
        pd.DataFrame({"k": lk.dropna().unique()}),
        pd.DataFrame({"k": rk.dropna().unique()}),
        how="outer",
        indicator=True,
    )
    both = set(sides.loc[sides["_merge"] == "both", "k"])
    repeats = rk.dropna().value_counts()
    counts = {
        "first_rows_matched": int(lk.isin(both).sum()),
        "first_rows_unmatched": int((lk.notna() & ~lk.isin(both)).sum()),
        "first_rows_blank": int(lk.isna().sum()),
        "second_rows_unmatched": int((rk.notna() & ~rk.isin(both)).sum()),
        "second_rows_blank": int(rk.isna().sum()),
        "multiplying_values": int(sum(1 for value, n in repeats.items() if n > 1 and value in both)),
    }
    add = right.drop(columns=[settings["second_key"]])
    add.columns = [f"{c} (file 2)" if c in left.columns else c for c in add.columns]
    add = add.assign(k=rk.to_numpy())
    add = add[add["k"].notna()]
    if settings["repeated"] != "all":
        add = add.drop_duplicates("k")
    # A blank of the first file gets a text that no row of the second file has.
    keyed = left.assign(k=[v if isinstance(v, str) else f"\0blank{i}" for i, v in enumerate(lk.tolist())])
    table = keyed.merge(add, how="left" if settings["keep"] == "all" else "inner", on="k").drop(columns="k")
    return counts, table.reset_index(drop=True)


def differing_cells(a, b):
    """Count of cells that differ between two tables, and the columns with a difference. None when shapes differ."""
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return None, [f"shape {a.shape} and {b.shape}"]
    total, where = 0, []
    for name in a.columns:
        x, y = a[name], b[name]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            same = np.isclose(x.to_numpy(float), y.to_numpy(float), rtol=0, atol=TOLERANCE, equal_nan=True)
        else:
            same = (x.astype("string").fillna("\0") == y.astype("string").fillna("\0")).to_numpy()
        n = int((~same).sum())
        if n:
            total += n
            where.append(str(name))
    return total, where


def _post(client, route, second_text, second_name, settings, with_rules=False):
    data = {
        "file": (io.BytesIO(second_text.encode("utf-8")), second_name),
        "firstColumns": json.dumps([settings["first_key"]]),
        "secondColumns": json.dumps([settings["second_key"]]),
    }
    if settings["ignore_case"]:
        data["ignoreCase"] = "true"
    if with_rules:
        data["keep"], data["repeated"] = settings["keep"], settings["repeated"]
    return client.post(route, data=data, content_type="multipart/form-data")


def train(client, request):
    prepared = client.post(
        "/preprocess",
        json={"indicators": request["indicators"], "predictors": request["predictors"], "stratify": 0},
    )
    if prepared.status_code != 200:
        return None, str(prepared.get_json())
    started = client.post("/process", json=request)
    body = started.get_json() or {}
    if started.status_code not in (200, 202) or "session_id" not in body:
        return None, str(body.get("error") or body)
    for _ in range(4800):
        result = get_result(body["session_id"])
        if result is not None:
            return (None, str(result["error"])) if "error" in result else (result, None)
        time.sleep(0.25)
    return None, "the run did not finish"


def run_case(folder, first_text, second_text, settings, join=True):
    """Send one case through the routes and write its files. Return the record of the case."""
    app.config["TESTING"] = True
    record = {"join": join}
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        upload = client.post(
            "/upload",
            data={"file": (io.BytesIO(first_text.encode("utf-8")), "first.csv")},
            content_type="multipart/form-data",
        )
        assert upload.status_code == 200, upload.get_json()
        if join:
            check = _post(client, "/join/check", second_text, "second.csv", settings)
            (folder / "check.json").write_text(json.dumps(check.get_json(), indent=1))
            record["check_status"] = check.status_code
            record["check"] = (check.get_json() or {}).get("check") or {}
            applied = _post(client, "/join/apply", second_text, "second.csv", settings, with_rules=True)
            answer = applied.get_json() or {}
            (folder / "apply.json").write_text(json.dumps(answer, indent=1))
            record["apply_status"] = applied.status_code
            record["apply_error"] = answer.get("error")
            record["apply_columns"] = answer.get("columns")
            if applied.status_code != 200:
                # The table of the session after a refusal.
                again = _post(client, "/join/check", second_text, "second.csv", settings)
                record["columns_after_refusal"] = (again.get_json() or {}).get("first_columns")
                return record
            got = client.get("/download/joined_table.csv")
            record["table_status"] = got.status_code
            (folder / "joined_table.csv").write_bytes(got.data)
        request = dict(RUN)
        (folder / "request.json").write_text(json.dumps(request, indent=1))
        result, error = train(client, request)
        record["run_error"] = error
        keep = {}
        if result is not None:
            keys = [*SCORES.values(), "trainscore", "train_n", "test_n", "join_note", "data_checks"]
            keep = {k: result.get(k) for k in keys}
            record["scores"] = {label: float(result[key]) for label, key in SCORES.items()}
            manifest = json.loads(client.get("/download/manifest.json").data)
            (folder / "manifest_data.json").write_text(json.dumps(manifest.get("data"), indent=1))
            record["manifest_rows"] = (manifest.get("data") or {}).get("rows")
            record["manifest_joins"] = (manifest.get("data") or {}).get("joins") or []
        (folder / "result.json").write_text(json.dumps({"error": error, **keep}, indent=1, default=str))
    return record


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

    files = base_files()
    (out / "reference.csv").write_text(files["reference"], encoding="utf-8", newline="")
    md5 = lambda text: hashlib.md5(text.encode("utf-8")).hexdigest()  # noqa: E731, S324
    (out / "env.json").write_text(
        json.dumps(
            {
                "commit": commit,
                "working_tree_changes": dirty.splitlines(),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "scikit-learn": sklearn.__version__,
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "data": DATA.name,
                "data_md5": hashlib.md5(DATA.read_bytes()).hexdigest(),  # noqa: S324
                "reference_md5": md5(files["reference"]),
                "first_md5": md5(files["first"]),
                "second_md5": md5(files["second"]),
            },
            indent=1,
        )
    )
    with open(out / "design.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item", "base value", "action"])
        w.writerow(["table as one file", "two files", "r000_reference: reference.csv, no join (expected base scores)"])
        for case, item, base, new, *_rest, expect, _other in CASES:
            if item:
                w.writerow([item, base, f"{case}: {new} (expected {expect})"])
        for item, base, why in UNCHANGED:
            w.writerow([item, base, f"left unchanged: {why}"])
    note(out, "E14 run started")

    plan = [("r000_reference", None, None, {}, False), *((c[0], c[4], c[5], c[6], True) for c in CASES)]
    for case, change_second, change_first, change_settings, join in plan:
        folder = cases_dir / case
        if (folder / "done.txt").exists():
            print(f"{now()} E14 {case} skipped (done)", flush=True)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        settings = {**BASE_SETTINGS, **change_settings}
        first_text = files["reference"] if not join else files["first"]
        first_text = change_first(first_text) if change_first else first_text
        second_text = change_second(files["second"]) if change_second else files["second"]
        (folder / "first.csv").write_text(first_text, encoding="utf-8", newline="")
        (folder / "settings.json").write_text(json.dumps(settings if join else {"join": False}, indent=1))
        record = {"case": case}
        if join:
            (folder / "second.csv").write_text(second_text, encoding="utf-8", newline="")
            record["second_sha256"] = hashlib.sha256(second_text.encode("utf-8")).hexdigest()
            counts, table = expected(first_text, second_text, settings)
            table.to_csv(folder / "expected_table.csv", index=False)
            record["expected_counts"] = counts
            record["expected_shape"] = list(table.shape)
        record.update(run_case(folder, first_text, second_text, settings, join))
        if join and record.get("apply_status") == 200:
            got = pd.read_csv(folder / "joined_table.csv")
            want = pd.read_csv(folder / "expected_table.csv")
            record["cells_differ_from_expected"], record["columns_differ_from_expected"] = differing_cells(got, want)
            record["shape"] = list(got.shape)
        if join:
            record["counts_equal"] = all(record["check"].get(k) == v for k, v in record["expected_counts"].items())
        (folder / "compare.json").write_text(json.dumps(record, indent=1))
        (folder / "done.txt").write_text(now() + "\n")
        size = sum(p.stat().st_size for p in folder.iterdir())
        print(
            f"{now()} E14 {case} saved {size} bytes, join status {record.get('apply_status', 'no join')}, "
            f"run error {bool(record.get('run_error'))}",
            flush=True,
        )

    # Analysis
    recs = {p[0]: json.loads((cases_dir / p[0] / "compare.json").read_text()) for p in plan}
    bases = ["c000_base_a", "c001_base_b", "c999_base_c"]
    base = recs[bases[0]]
    base_text = (cases_dir / bases[0] / "joined_table.csv").read_bytes()
    base_table = pd.read_csv(cases_dir / bases[0] / "joined_table.csv")
    reference = pd.read_csv(out / "reference.csv")
    control_ok = all(
        (cases_dir / b / "joined_table.csv").read_bytes() == base_text
        and recs[b]["check"] == base["check"]
        and recs[b].get("scores") == base.get("scores")
        for b in bases
    ) and bool(base.get("scores"))
    reference_ok = (
        recs["r000_reference"].get("scores") == base.get("scores") and differing_cells(base_table, reference)[0] == 0
    )
    negative_table = pd.read_csv(cases_dir / "c060_one_cell" / "joined_table.csv")
    negative_cells, negative_columns = differing_cells(negative_table, reference)
    negative_ok = negative_cells == 1 and negative_columns == ["s5"]

    def joined_ok(r):
        joins = r.get("manifest_joins") or []
        return (
            r.get("apply_status") == 200
            and r.get("cells_differ_from_expected") == 0
            and r.get("counts_equal") is True
            and not r.get("run_error")
            and len(joins) == 1
            and joins[0]["second_file"]["sha256"] == r["second_sha256"]
            and joins[0]["second_file"]["filename"] == "second.csv"
            and joins[0]["rows_after"] == r["shape"][0] == r.get("manifest_rows")
        )

    rows, failures = [], []
    for case, item, base_value, new, _s, _f, _set, expect, other in CASES:
        r = recs[case]
        versus_base, where = (None, [])
        if r.get("apply_status") == 200:
            versus_base, where = differing_cells(pd.read_csv(cases_dir / case / "joined_table.csv"), base_table)
        same_scores = r.get("scores") == base.get("scores") if r.get("scores") else ""
        if expect in ("base", "equal"):
            ok = joined_ok(r) and versus_base == 0 and same_scores is True
        elif expect == "extra":
            got = pd.read_csv(cases_dir / case / "joined_table.csv")
            ok = (
                joined_ok(r)
                and list(got.columns) == [*base_table.columns, "age (file 2)"]
                and differing_cells(got[list(base_table.columns)], base_table)[0] == 0
                and same_scores is True
            )
        elif expect == "differs":
            ok = joined_ok(r) and versus_base != 0 and same_scores is False
        elif expect == "scores_as":
            ok = joined_ok(r) and r.get("scores") == recs[other].get("scores") and same_scores is False
        elif expect == "one_cell":
            ok = joined_ok(r) and versus_base == 1 and where == ["s5"]
        else:  # refused
            ok = (
                r.get("apply_status") == 400
                and REFUSAL_TEXT[case] in (r.get("apply_error") or "")
                and r.get("columns_after_refusal") == FIRST_COLUMNS
                and r.get("counts_equal") is True
            )
        if not ok:
            failures.append(case)
        check, scores = r.get("check") or {}, r.get("scores") or {}
        rows.append(
            [
                case,
                item,
                base_value,
                new,
                expect + (f" {other}" if other else ""),
                "pass" if ok else "FAIL",
                r.get("apply_status", ""),
                check.get("first_rows_matched", ""),
                check.get("first_rows_unmatched", ""),
                check.get("first_rows_blank", ""),
                check.get("second_rows_unmatched", ""),
                check.get("multiplying_values", ""),
                r.get("counts_equal", ""),
                (r.get("shape") or ["", ""])[0],
                (r.get("shape") or ["", ""])[1],
                r.get("cells_differ_from_expected", ""),
                "" if r.get("apply_status") != 200 else ("shape differs" if versus_base is None else versus_base),
                *(scores.get(label, "") for label in SCORES),
                same_scores,
                (r.get("apply_error") or r.get("run_error") or "")[:200],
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
                "status of /join/apply",
                "first rows with a match",
                "first rows with no match",
                "first rows with a blank",
                "second rows with no match",
                "matching values that repeat in second",
                "counts equal the counts of the script",
                "rows of the joined table",
                "columns of the joined table",
                "cells that differ from the expected table",
                "cells that differ from the base table",
                *SCORES,
                "scores equal base",
                "message",
            ]
        )
        ref = recs["r000_reference"].get("scores") or {}
        reference_row = ["r000_reference", "table as one file", "two files", "one file", "base scores"]
        reference_row += ["pass" if reference_ok else "FAIL", *[""] * 7, len(reference), len(reference.columns), "", ""]
        reference_row += [*(ref.get(label, "") for label in SCORES), ref == base.get("scores"), ""]
        w.writerow(reference_row)
        w.writerows(rows)

    void = not (control_ok and negative_ok)
    if not reference_ok:
        failures.insert(0, "r000_reference")
    date = datetime.now(UTC).strftime("%Y-%m-%d")
    lines = [
        f"E14 RESULT {date} (UTC). One-at-a-time test of Join a Second File.",
        f"Program commit {commit}, with {len(dirty.splitlines())} changed or new files in the working tree (env.json).",
        "Data: examples/diabetes.csv as first.csv and second.csv. Values: values.csv.",
        "",
        "Controls",
        f"  Three base runs, joined table text, counts and scores equal: {'pass' if control_ok else 'FAIL'}.",
        f"  Negative control c060_one_cell, cells that differ from reference.csv: {negative_cells} "
        f"in {negative_columns}: {'pass' if negative_ok else 'FAIL'}.",
        f"  Run status: {'VOID' if void else 'valid'}.",
        "",
        "Reference",
        f"  Base joined table equals reference.csv, and the scores of the run on reference.csv equal the base "
        f"scores: {'pass' if reference_ok else 'FAIL'}.",
        "",
        "Cases",
    ]
    for row in rows:
        lines.append(
            f"  {row[0]:24s} {row[5]:4s} expected {row[4]:30s} status {str(row[6]):3s} rows {str(row[13]):3s} "
            f"cells differing from expected {str(row[15]):2s} from base {str(row[16]):5s} R2 {row[17]}"
        )
    total = len(rows) + 1
    lines += [
        "",
        f"Result: {total - len(failures)} of {total} cases agree with the expected responses (the reference case included)."
        + (f" Cases that do not: {', '.join(failures)}." if failures else ""),
    ]
    (out / f"RESULT_{date}.txt").write_text("\n".join(lines) + "\n")
    note(out, f"E14 run finished: controls {'pass' if not void else 'FAIL'}, failures {failures or 'none'}")
    print("\n".join(lines))
    return 1 if (void or failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())

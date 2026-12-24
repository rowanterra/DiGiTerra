"""E7: one-at-a-time (OAT) test of a shared model file opened in a second installation.

Purpose: show that a shared model predicts in a second installation as it predicts for its sender,
which items of the share step leave the predictions unchanged, and which files are refused.
Input: none. The script writes the base file from the E3 table (numpy seed 20261221).
Test: the plan is scripts/oat/E7_PLAN.txt. Three base runs, twelve cases, nine refusals, one negative control.
Output: <out>/cases/<case>/ with every response and file, design.csv, values.csv, comparison.csv,
env.json, NOTEBOOK.txt, RESULT_<date>.txt.
Run: python scripts/oat/oat_e7_shared_model.py --out <folder>   (about 5 minutes)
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
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oat_e1_features as e1  # noqa: E402
import oat_e3_text_formats as e3  # noqa: E402

EXP = "E7"
SENDER_KEY, RECIPIENT_KEY = "E7-sender", "E7-recipient"
NEW_ROWS = e3.NEW_ROWS
BASE_REQUEST = dict(e3.BASE_REQUEST, filename="E7_sites.csv")
NOTE = "Synthetic table of the E3 test. Predictions of y from a, b and c. Not for use outside the test."

# name, kind, item, base value, case value, options
DESIGN = [
    ("c000_base_a", "base", "none", "", "", {}),
    ("c001_base_b", "base", "none", "", "", {}),
    ("c010_note", "same", "note of the sender", "none", "80 characters", {"note": NOTE[:80]}),
    ("c011_plots", "same", "graphics PDF in the file", "no", "yes", {"plots": True}),
    ("c012_model_zip", "same", "kind of file", "shared file", "Model ZIP", {"share": False}),
    ("c020_same_key", "same", "key of the recipient", "other key", "key of the sender", {"same_key": True}),
    ("c030_columns_reorder", "same", "column order of the new rows", "a, b, c", "c, a, b", {"rows": "reorder"}),
    ("c031_extra_column", "same", "columns of the new rows", "a, b, c", "a, b, c, extra", {"rows": "extra"}),
    ("c040_random_forest", "model", "model", "Linear", "RF", {"model": "RF"}),
    ("c041_svm", "model", "model", "Linear", "SVM", {"model": "SVM"}),
    ("c013_sender_name", "same", "sender name in the share request", "none", "Field lab", {"sender_name": "Field lab"}),
    ("c021_sender_trusted", "same", "trusted list of the recipient", "empty", "sender added", {"trust": True}),
    ("c050_byte_changed", "refuse", "model.skops in the zip", "as written", "one byte appended", {"file": "byte"}),
    (
        "c054_record_changed",
        "refuse",
        "metrics.valscore in the record",
        "as written",
        "0.99",
        {"file": "record"},
    ),
    ("c055_card_replaced", "refuse", "model_card.html in the zip", "as written", "other text", {"file": "card"}),
    ("c056_file_added", "refuse", "files in the zip", "as written", "visualizations.pdf added", {"file": "added"}),
    (
        "c057_own_record_changed",
        "refuse",
        "metrics.valscore in the record, sender block removed, key of the sender",
        "as written",
        "0.99",
        {"file": "own_record", "same_key": True},
    ),
    (
        "c058_malformed_model",
        "refuse",
        "model.skops in the zip, hashes of the record made to agree",
        "as written",
        "gradient boosting table of 3,000 columns",
        {"file": "malformed"},
    ),
    (
        "c059_model_swapped",
        "refuse",
        "model.skops in the zip, hashes of the record made to agree",
        "as written",
        "random forest in the file of a linear run",
        {"file": "swapped"},
    ),
    (
        "c060_forest_outputs",
        "refuse",
        "model.skops in the zip, hashes of the record made to agree",
        "as written",
        "random forest that states 134 million outputs",
        {"file": "outputs"},
    ),
    ("c051_no_accept", "refuse", "accept_other in the import", "sent", "not sent", {"accept": False}),
    ("c052_column_missing", "refuse", "columns of the new rows", "a, b, c", "a, c", {"rows": "missing"}),
    ("c053_text_cell", "refuse", "cell a of new row 2", "1.5", "heavy", {"rows": "text"}),
    ("c900_rows_x110", "negative control", "cell a of new row 2", "1.5", "1.65", {"rows": "x110"}),
    ("c999_base_c", "base", "none", "", "", {}),
]


def new_rows_text(edit: str | None) -> str:
    """The new rows file of a case. Each edit changes one item of the base text."""
    rows = [line.split(",") for line in NEW_ROWS.strip().split("\n")]
    if edit == "reorder":
        rows = [[r[2], r[0], r[1]] for r in rows]
    elif edit == "extra":
        rows = [r + (["extra"] if i == 0 else [str(i)]) for i, r in enumerate(rows)]
    elif edit == "missing":
        rows = [[r[0], r[2]] for r in rows]
    elif edit == "text":
        rows[2][0] = "heavy"
    elif edit == "x110":
        rows[2][0] = f"{float(rows[2][0]) * 1.10:.10g}"
    return "\n".join(",".join(r) for r in rows) + "\n"


def change_model_member(data: bytes) -> bytes:
    """The zip with one zero byte appended to model.skops. Every other member is copied."""
    src = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in src.namelist():
            payload = src.read(name)
            z.writestr(name, payload + b"\x00" if name == "model.skops" else payload)
    return out.getvalue()


def change_record(data: bytes) -> bytes:
    """The zip with metrics.valscore of manifest.json set to 0.99. Every other member is copied."""
    src = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in src.namelist():
            payload = src.read(name)
            if name == "manifest.json":
                record = json.loads(payload)
                record["metrics"]["valscore"] = 0.99
                payload = json.dumps(record).encode("utf-8")
            z.writestr(name, payload)
    return out.getvalue()


def change_members(data: bytes, kind: str) -> bytes:
    """The zip with one change that leaves the sender signature valid, or with a record that names no sender.

    card: model_card.html has other text. added: a file visualizations.pdf is added.
    own_record: metrics.valscore is 0.99 in manifest.json and in model_card.json, and the sender block is removed.
    """
    src = zipfile.ZipFile(io.BytesIO(data))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in src.namelist():
            payload = src.read(name)
            if kind == "card" and name == "model_card.html":
                payload = b"<h1>R2 = 1.0</h1>"
            if kind == "own_record" and name in ("manifest.json", "model_card.json"):
                record = json.loads(payload)
                record["metrics"]["valscore"] = 0.99
                record.pop("sender", None)
                payload = json.dumps(record).encode("utf-8")
            z.writestr(name, payload)
        if kind == "added":
            z.writestr("visualizations.pdf", b"%PDF-1.4 added after the file was written")
    return out.getvalue()


def malformed_model(data: bytes, swapped: bool = False, outputs: bool = False) -> bytes:
    """The zip with a gradient boosting model whose table of trees has 3,000 columns for one output.

    The record states the hash of the new model, has no sender block and no signatures, so no
    signature check stands before the read of the model. With `swapped`, the new model is a
    well-formed random forest, and the record still names the model of the run.
    """
    import hashlib

    import numpy as np
    from sklearn.ensemble import GradientBoostingRegressor

    from python_scripts.reporting import artifact

    src = zipfile.ZipFile(io.BytesIO(data))
    objects = artifact.loads(src.read("model.skops"))
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, objects["model"].n_features_in_))
    model = GradientBoostingRegressor(n_estimators=1, max_depth=1).fit(X, X[:, 0])
    model.estimators_ = np.repeat(model.estimators_, 3000, axis=1)
    if swapped:
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(n_estimators=3, random_state=0).fit(X, X[:, 0])
    if outputs:
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(n_estimators=3, random_state=0).fit(X, X[:, 0])
        model.n_outputs_ = 2**27
    objects["model"] = model
    model_bytes = artifact.dumps(objects)
    digest = hashlib.sha256(model_bytes).hexdigest()
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in src.namelist():
            payload = src.read(name)
            if name == "model.skops":
                payload = model_bytes
            if name in ("manifest.json", "model_card.json"):
                record = json.loads(payload)
                record.pop("sender", None)
                record["artifact"].update(sha256=digest, bytes=len(model_bytes), signature=None, record_signature=None)
                record["artifact"]["key_id"] = None
                record["members"]["model.skops"] = digest
                payload = json.dumps(record).encode("utf-8")
            z.writestr(name, payload)
    return out.getvalue()


def use_identity(folder: Path) -> None:
    """Keep the sender key and the trusted list in `folder`, as one installation does."""
    from python_scripts.reporting import sender_identity

    folder.mkdir(parents=True, exist_ok=True)
    sender_identity._support_file = lambda name: folder / name


def prediction_cells(data: bytes) -> dict:
    """Every cell of a predictions file, keyed by column name and row."""
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))
    if not rows:
        return {}
    return {f"{name}[{i}]": e1.fmt(row[j]) for i, row in enumerate(rows[1:]) for j, name in enumerate(rows[0])}


def run_case(app, get_result, case_dir: Path, train_text: str, options: dict):
    """Drive one case through the routes. Every response is saved as it arrives."""
    request = dict(BASE_REQUEST, models=options.get("model", "Linear"))
    rows_text = new_rows_text(options.get("rows"))
    train_bytes, rows_bytes = train_text.encode("utf-8"), rows_text.encode("utf-8")
    e1.save(case_dir, "E7_sites.csv", train_bytes)
    e1.save(case_dir, "E7_new_rows.csv", rows_bytes)
    e1.dump(case_dir, "request.json", {"process": request, "options": options, "detectionLimitRule": "half"})
    outcome = {"failed_step": None, "error": None, "refused_at": None}

    def predict(client, name):
        r = client.post(
            "/predict",
            data={"predictFile": (io.BytesIO(rows_bytes), "E7_new_rows.csv")},
            content_type="multipart/form-data",
        )
        body = r.get_json(silent=True) or {}
        e1.dump(case_dir, f"{name}_predict_response.json", {"status": r.status_code, "body": body})
        if r.status_code != 200:
            return r.status_code, None
        got = client.get("/download/" + (body.get("results_file") or "predictions.csv"))
        e1.save(case_dir, f"{name}_predictions.csv", got.data)
        return 200, got.data

    # Sender: the first installation.
    os.environ["DIGITERRA_BUNDLE_KEY"] = SENDER_KEY
    use_identity(case_dir.parent.parent / "identity_sender")
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)
        r = client.post(
            "/upload",
            data={"file": (io.BytesIO(train_bytes), "E7_sites.csv"), "detectionLimitRule": "half"},
            content_type="multipart/form-data",
        )
        e1.dump(case_dir, "upload_response.json", {"status": r.status_code, "body": r.get_json(silent=True)})
        if r.status_code != 200:
            return dict(outcome, failed_step="upload", error=str(r.get_json(silent=True)))
        r = client.post(
            "/preprocess",
            json={
                "indicators": request["indicators"],
                "predictors": request["predictors"],
                "stratify": 0,
                "outputType": "Regressor",
            },
        )
        if r.status_code != 200:
            return dict(outcome, failed_step="preprocess", error=str(r.get_json(silent=True)))
        r = client.post("/process", json=request)
        body = r.get_json(silent=True) or {}
        if r.status_code not in (200, 202):
            return dict(outcome, failed_step="process", error=str(body))
        result = None
        for _ in range(2400):
            result = get_result(body["session_id"])
            if result is not None:
                break
            time.sleep(0.25)
        e1.dump(case_dir, "result.json", result)
        if result is None or "error" in result:
            return dict(outcome, failed_step="training", error=str((result or {}).get("error", "no result in 600 s")))
        sender_status, _sender = predict(client, "sender")
        query = []
        if options.get("share", True):
            query.append("share=1")
            if options.get("note"):
                query.append("note=" + options["note"].replace(" ", "+"))
            if options.get("plots"):
                query.append("plots=1")
            if options.get("sender_name"):
                query.append("sender=" + options["sender_name"].replace(" ", "+"))
        r = client.get("/export-bundle" + ("?" + "&".join(query) if query else ""))
        if r.status_code != 200:
            return dict(outcome, failed_step="export", error=str(r.get_json(silent=True)))
        model_file = r.data
    if options.get("file") == "byte":
        model_file = change_model_member(model_file)
    if options.get("file") == "record":
        model_file = change_record(model_file)
    if options.get("file") in ("card", "added", "own_record"):
        model_file = change_members(model_file, options["file"])
    if options.get("file") == "malformed":
        model_file = malformed_model(model_file)
    if options.get("file") == "outputs":
        model_file = malformed_model(model_file, outputs=True)
    if options.get("file") == "swapped":
        model_file = malformed_model(model_file, swapped=True)
    e1.save(case_dir, "model_file.zip", model_file)
    members = zipfile.ZipFile(io.BytesIO(model_file))
    e1.save(case_dir, "manifest.json", members.read("manifest.json"))
    outcome["members"] = sorted(members.namelist())
    outcome["sender_predict_status"] = sender_status

    # Recipient: the second installation. No training file is uploaded.
    os.environ["DIGITERRA_BUNDLE_KEY"] = SENDER_KEY if options.get("same_key") else RECIPIENT_KEY
    # Each case starts with an empty trusted list for the recipient.
    recipient_identity = case_dir / "identity_recipient"
    use_identity(case_dir.parent.parent / "identity_sender" if options.get("same_key") else recipient_identity)
    with app.test_client() as client:
        client.set_cookie("digiterra_session", uuid.uuid4().hex)

        def send(url, **form):
            return client.post(
                url,
                data={"bundle": (io.BytesIO(model_file), "model_file.zip"), **form},
                content_type="multipart/form-data",
            )

        r = send("/inspect-bundle")
        summary = (r.get_json(silent=True) or {}).get("summary") or {}
        e1.dump(case_dir, "inspect_response.json", {"status": r.status_code, "body": r.get_json(silent=True)})
        outcome["summary"] = {
            "origin": summary.get("origin"),
            "inputs": [(i.get("name"), i.get("kind")) for i in summary.get("inputs") or []],
            "targets": summary.get("targets"),
            "note": summary.get("note"),
            "training_rows_in_model": summary.get("training_rows_in_model"),
            "sender": summary.get("sender"),
            "members": summary.get("members"),
        }
        if options.get("trust"):
            r = send("/trust-sender", name="E7 sender")
            e1.dump(case_dir, "trust_response.json", {"status": r.status_code, "body": r.get_json(silent=True)})
            outcome["sender_after_trust"] = ((r.get_json(silent=True) or {}).get("summary") or {}).get("sender")
        accept = options.get("accept", True) and not options.get("same_key")
        r = send("/import-bundle", **({"accept_other": "1"} if accept else {}))
        e1.dump(case_dir, "import_response.json", {"status": r.status_code, "body": r.get_json(silent=True)})
        outcome["import_status"] = r.status_code
        if r.status_code != 200:
            outcome["refused_at"] = "import"
            outcome["recipient_predict_status"] = predict(client, "recipient")[0]
            return outcome
        r = client.get("/model-template.csv")
        e1.save(case_dir, "template.csv", r.data)
        outcome["template"] = r.data.decode("utf-8-sig").strip()
        status, _data = predict(client, "recipient")
        outcome["recipient_predict_status"] = status
        if status != 200:
            outcome["refused_at"] = "predict"
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--out", required=True, help="folder for the outputs of this run")
    args = parser.parse_args()
    repo, out = Path(args.repo).resolve(), Path(args.out).resolve()
    cases_dir = out / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)

    support = Path(tempfile.mkdtemp(prefix="digiterra_E7_support_"))
    os.environ["DIGITERRA_APP_SUPPORT_DIR"] = str(support)
    os.environ["DIGITERRA_OUTPUT_DIR"] = str(support / "user_visualizations")
    os.environ["DIGITERRA_ALLOW_BUNDLE_IMPORT"] = "1"
    os.environ["DIGITERRA_ALLOW_OTHER_BUNDLES"] = "1"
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
    (out / "E7_sites.csv").write_text(base_text, encoding="utf-8", newline="")
    (out / "E7_new_rows.csv").write_text(NEW_ROWS, encoding="utf-8", newline="")
    env = {
        "experiment": EXP,
        "started_utc": e1.utc(),
        "commit": git("rev-parse", "HEAD"),
        "working_tree_changed": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "E7_sites_md5": e1.md5(base_text.encode()),
        "E7_new_rows_md5": e1.md5(NEW_ROWS.encode()),
    }
    (out / "env.json").write_text(json.dumps(env, indent=1), encoding="utf-8")
    note(
        f"start. commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}, "
        f"python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}"
    )
    for edit in ("reorder", "extra", "missing", "text", "x110"):
        note(f"case file check: new rows edit {edit}: {new_rows_text(edit).splitlines()[:3]}")

    with open(out / "design.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "kind", "item", "base value", "case value"])
        for name, kind, item, base_value, case_value, _options in DESIGN:
            w.writerow([name, kind, item, base_value, case_value])

    outcomes = {}
    for name, _kind, _item, _b, _c, options in DESIGN:
        case_dir = cases_dir / name
        if (case_dir / "done.txt").exists():
            note(f"{name}: finished in an earlier start, skipped")
            outcomes[name] = json.loads((case_dir / "outcome.json").read_text(encoding="utf-8"))
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        outcome = run_case(app, get_result, case_dir, base_text, options)
        e1.dump(case_dir, "outcome.json", outcome)
        size = sum(p.stat().st_size for p in case_dir.iterdir())
        (case_dir / "done.txt").write_text(e1.utc(), encoding="utf-8")
        outcomes[name] = outcome
        note(
            f"{name}: saved {size} bytes, failed step {outcome['failed_step']}, refused at {outcome.get('refused_at')}"
        )

    def cells(name, who):
        path = cases_dir / name / f"{who}_predictions.csv"
        return prediction_cells(path.read_bytes()) if path.exists() else {}

    recipient = {name: cells(name, "recipient") for name, *_ in DESIGN}
    sender = {name: cells(name, "sender") for name, *_ in DESIGN}
    keys = sorted({k for v in recipient.values() for k in v})
    with open(out / "values.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "who"] + [n for n, *_ in DESIGN])
        for k in keys:
            w.writerow([k, "recipient"] + [recipient[n].get(k, "") for n, *_ in DESIGN])
            w.writerow([k, "sender"] + [sender[n].get(k, "") for n, *_ in DESIGN])

    def differing(a, b, skip=()):
        return sorted(k for k in set(a) | set(b) if k.split("[")[0] not in skip and a.get(k) != b.get(k))

    base = recipient["c000_base_a"]
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))

    check("base case finished with predictions", outcomes["c000_base_a"]["failed_step"] is None and len(base) >= 4)
    for other in ("c001_base_b", "c999_base_c"):
        d = differing(recipient[other], base)
        check(f"control: c000_base_a equals {other}", not d and recipient[other], f"{len(d)} values differ {d[:5]}")
    neg = differing(recipient["c900_rows_x110"], base)
    check("negative control: the x 1.10 edit changes values", len(neg) > 0, "no value differs")
    controls_ok = all(ok for _n, ok, _d in checks)

    s = outcomes["c000_base_a"].get("summary") or {}
    check(
        "base: the summary names a, b, c as numbers and target y, from another installation",
        [list(i) for i in s.get("inputs") or []] == [["a", "number"], ["b", "number"], ["c", "number"]]
        and s.get("targets") == ["y"]
        and s.get("origin") == "other",
        str(s),
    )
    check("base: the template is the header a,b,c", outcomes["c000_base_a"].get("template") == "a,b,c")
    check(
        "base: the shared file has four members",
        outcomes["c000_base_a"].get("members")
        == ["manifest.json", "model.skops", "model_card.html", "model_card.json"],
        str(outcomes["c000_base_a"].get("members")),
    )

    rows = []
    for name, kind, _item, _b, _c, options in DESIGN:
        o = outcomes[name]
        if kind in ("same", "model", "negative control", "base"):
            check(
                f"{name}: the run finishes and the recipient predicts",
                o["failed_step"] is None and o.get("recipient_predict_status") == 200,
                f"{o['failed_step']}: {o['error']} {o.get('refused_at')}",
            )
            d = differing(recipient[name], sender[name])
            check(
                f"{name}: recipient equals sender ({len(recipient[name])} cells)",
                not d and recipient[name],
                f"{len(d)} cells differ {d[:5]}",
            )
            skip = ("extra",) if options.get("rows") == "extra" else ()
            to_base = differing(recipient[name], base, skip)
            if kind == "same":
                check(f"{name}: recipient equals the base", not to_base, f"{len(to_base)} cells differ {to_base[:5]}")
            rows.append([name, kind, len(recipient[name]), len(d), len(to_base), ""])
        elif kind == "refuse":
            where = "predict" if options.get("rows") else "import"
            status = o.get("recipient_predict_status") if where == "predict" else o.get("import_status")
            check(
                f"{name}: refused at {where} with HTTP 400",
                o["failed_step"] is None and o.get("refused_at") == where and status == 400,
                f"refused at {o.get('refused_at')}, status {status}",
            )
            check(
                f"{name}: no prediction from the refused file",
                not recipient[name] and o.get("recipient_predict_status") != 200,
            )
            rows.append([name, kind, 0, "", "", f"refused at {o.get('refused_at')}"])
    check("c010_note: the summary carries the note", outcomes["c010_note"]["summary"].get("note") == NOTE[:80])
    check(
        "c011_plots: the file carries the graphics PDF",
        "visualizations.pdf" in (outcomes["c011_plots"].get("members") or []),
    )
    check(
        "c020_same_key: the summary states this installation",
        outcomes["c020_same_key"]["summary"].get("origin") == "this",
    )
    check(
        "c040_random_forest: the summary states no training rows in the model",
        outcomes["c040_random_forest"]["summary"].get("training_rows_in_model") is None,
    )
    held = outcomes["c041_svm"]["summary"].get("training_rows_in_model") or {}
    check("c041_svm: the summary states a count of training rows in the model", (held.get("rows") or 0) > 0, str(held))
    states = {name: ((outcomes[name].get("summary") or {}).get("sender") or {}) for name, *_ in DESIGN}
    code = states["c000_base_a"].get("code")
    check(
        "base: the summary states a sender code, and the sender is not on the trusted list",
        states["c000_base_a"].get("state") == "unknown" and bool(code),
        str(states["c000_base_a"]),
    )
    check(
        "every shared file of the sender states the same sender code",
        all(
            states[n].get("code") == code
            for n, k, *_ in DESIGN
            if n
            not in (
                "c012_model_zip",
                "c057_own_record_changed",
                "c058_malformed_model",
                "c059_model_swapped",
                "c060_forest_outputs",
            )
        ),
        str({n: states[n].get("code") for n in states}),
    )
    check(
        "c012_model_zip: the Model ZIP has no sender block",
        states["c012_model_zip"].get("state") == "none",
        str(states["c012_model_zip"]),
    )
    check(
        "c013_sender_name: the summary states the name",
        states["c013_sender_name"].get("name") == "Field lab",
        str(states["c013_sender_name"]),
    )
    check(
        "c020_same_key: the summary states the key of this installation", states["c020_same_key"].get("state") == "own"
    )
    after = outcomes["c021_sender_trusted"].get("sender_after_trust") or {}
    check(
        "c021_sender_trusted: unknown before the request, trusted after, same code",
        states["c021_sender_trusted"].get("state") == "unknown"
        and after == {"state": "trusted", "code": code, "name": "E7 sender"},
        str(after),
    )
    check(
        "c054_record_changed: the summary reports that the sender signature does not verify",
        states["c054_record_changed"].get("state") == "invalid",
        str(states["c054_record_changed"]),
    )
    listed = {n: outcomes[n]["summary"].get("members") or {} for n, *_ in DESIGN}
    check(
        "base: the summary states that each file of the zip agrees with the record",
        listed["c000_base_a"] == {"listed": True, "problem": None},
        str(listed["c000_base_a"]),
    )
    check(
        "c011_plots: the added graphics PDF is in the list of the record",
        listed["c011_plots"] == {"listed": True, "problem": None},
        str(listed["c011_plots"]),
    )
    check(
        "c055_card_replaced: the sender signature verifies, and the summary names model_card.html",
        states["c055_card_replaced"].get("state") == "unknown"
        and "model_card.html" in str(listed["c055_card_replaced"].get("problem")),
        f"{states['c055_card_replaced']} {listed['c055_card_replaced']}",
    )
    check(
        "c056_file_added: the sender signature verifies, and the summary names visualizations.pdf",
        states["c056_file_added"].get("state") == "unknown"
        and "visualizations.pdf" in str(listed["c056_file_added"].get("problem")),
        f"{states['c056_file_added']} {listed['c056_file_added']}",
    )
    check(
        "c057_own_record_changed: the summary does not state that this installation wrote the file unchanged",
        outcomes["c057_own_record_changed"]["summary"].get("origin") == "this_altered",
        str(outcomes["c057_own_record_changed"]["summary"].get("origin")),
    )
    refusal = json.loads((cases_dir / "c058_malformed_model" / "import_response.json").read_text(encoding="utf-8"))
    check(
        "c058_malformed_model: the refusal names the table of trees",
        "trees per round" in str((refusal.get("body") or {}).get("error")),
        str(refusal)[:300],
    )
    refusal = json.loads((cases_dir / "c059_model_swapped" / "import_response.json").read_text(encoding="utf-8"))
    check(
        "c059_model_swapped: the refusal names the model of the record and the model in the file",
        "states a LinearRegression model, and the model in the file is a RandomForestRegressor"
        in str((refusal.get("body") or {}).get("error")),
        str(refusal)[:300],
    )
    refusal = json.loads((cases_dir / "c060_forest_outputs" / "import_response.json").read_text(encoding="utf-8"))
    check(
        "c060_forest_outputs: the refusal names the output count",
        "output count differs" in str((refusal.get("body") or {}).get("error")),
        str(refusal)[:300],
    )
    with open(out / "comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "case",
                "kind",
                "compared cells",
                "cells that differ from the sender",
                "cells that differ from the base",
                "refusal",
            ]
        )
        w.writerows(rows)

    passed = sum(1 for _n, ok, _d in checks if ok)
    date = e1.utc()[:10]
    lines = [
        f"{EXP} RESULT {date} (UTC). Plan: scripts/oat/E7_PLAN.txt.",
        f"Program: commit {env['commit'][:7]}, working tree changed {env['working_tree_changed']}. "
        f"Python {env['python']}, scikit-learn {env['scikit_learn']}, {env['platform']}.",
        f"Data: E7_sites.csv md5 {env['E7_sites_md5']}, E7_new_rows.csv md5 {env['E7_new_rows_md5']}.",
        f"Cases: {len(DESIGN)}. Compared cells in the base case: {len(base)}.",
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

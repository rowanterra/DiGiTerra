"""User visualizations, download, and additional info."""

import datetime
import io
import json
import re
import uuid
import zipfile
from pathlib import Path

import pandas as pd
from flask import Blueprint, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

from core.constants import HTTP_BAD_REQUEST, HTTP_FORBIDDEN, HTTP_INTERNAL_SERVER_ERROR, HTTP_NOT_FOUND
from core.helpers import ensure_user_vis_dir
from core.model_change import run_of_session, serves_a_file_of_the_page, shows_model_of_the_page
from core.state import get_session_storage
from core.table_change import replaces_table
from python_scripts.app_prediction import PREDICTION_SOURCES_KEY
from python_scripts.helpers import _as_text_cell, excel_table
from python_scripts.reporting.results_zip import predictions_workbook
from python_scripts.reporting.workbook_style import style_workbook

bp = Blueprint("assets", __name__)
logger = __import__("logging").getLogger(__name__)


def _is_stale(vis_dir, filename: str) -> bool:
    """True for a file of an earlier run that could not be deleted when a later run finished."""
    from python_scripts.config import stale_outputs

    names = stale_outputs(vis_dir)
    return bool(names) and str(filename).replace("\\", "/").lstrip("/") in names


@bp.route("/user-visualizations/<path:filename>")
@serves_a_file_of_the_page
def user_visualizations(filename):
    """Serve user-generated visualization files."""
    vis_dir = ensure_user_vis_dir()
    if _is_stale(vis_dir, filename):
        return jsonify({"error": "File not found."}), HTTP_NOT_FOUND
    response = send_from_directory(str(vis_dir), filename)
    if response.status_code == 200:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response


@bp.route("/download/<path:filename>")
@serves_a_file_of_the_page
def download_visualization(filename):
    """Serve a file from user visualizations for download. Path traversal is blocked."""
    vis_dir = ensure_user_vis_dir()
    # A name with a null byte, or a name longer than the file system takes, raised an
    # error in the path functions and the answer was 500 (2026-12-24).
    try:
        file_path = (vis_dir / filename).resolve()
        base_resolved = vis_dir.resolve()
        file_path.relative_to(base_resolved)
        found = file_path.is_file()
    except (ValueError, OSError):
        return jsonify({"error": "File not found."}), HTTP_NOT_FOUND
    if not found or _is_stale(vis_dir, file_path.relative_to(base_resolved).as_posix()):
        return jsonify({"error": "File not found."}), HTTP_NOT_FOUND
    requested_name = request.args.get("download_name", filename)
    download_name = secure_filename(requested_name) or filename
    return send_file(file_path, as_attachment=True, download_name=download_name)


_PREDICTION_COPY = re.compile(r"^predictions_[0-9a-f]{16}\.csv$")


@bp.route("/download/predictions.xlsx")
@shows_model_of_the_page
def download_predictions_xlsx():
    """Serve the predictions of this session as a workbook.

    `file` names the copy of one response (`results_file` of /predict), so the workbook
    has the rows of that response after a later prediction. Without `file` the workbook
    has the newest prediction of the session. The workbook is built in memory for each
    request, so two requests do not write one file. 404 when the CSV does not exist.
    """
    vis_dir = ensure_user_vis_dir()
    requested = request.args.get("file", "")
    if requested and not _PREDICTION_COPY.match(requested):
        return jsonify({"error": "File not found."}), HTTP_NOT_FOUND
    csv_path = vis_dir / (requested or "predictions.csv")
    if not csv_path.is_file() or _is_stale(vis_dir, csv_path.name):
        message = "File not found." if requested else "No predictions have been written for this session."
        return jsonify({"error": message}), HTTP_NOT_FOUND
    sources = get_session_storage().get(PREDICTION_SOURCES_KEY) or {}
    source = sources.get(requested or next(reversed(sources), None))
    try:
        buffer = io.BytesIO(predictions_workbook(csv_path, source))
    except Exception as e:
        logger.error("Error writing predictions workbook: %s", str(e))
        return jsonify({"error": "The predictions workbook could not be written."}), HTTP_INTERNAL_SERVER_ERROR
    return send_file(
        buffer,
        as_attachment=True,
        download_name="predictions.xlsx",
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@bp.route("/downloadAdditionalInfo", methods=["POST"])
def download_additional_info():
    """Generate and download additional information Excel file."""
    try:
        data = request.json or {}
        table_data = data.get("table_data", [])
        sheet_name = data.get("sheet_name", "Additional Information")
        if not table_data:
            return jsonify({"error": "No table data provided"}), HTTP_BAD_REQUEST

        # A cell that starts with = + - @ is a formula to a spreadsheet; a leading
        # apostrophe keeps it as text (review of 2026-09-24).
        # A signed number such as "-5" stays as written.
        table_data = [[_as_text_cell(v) for v in row] for row in table_data]
        if len(table_data[0]) == 2:
            df = pd.DataFrame(table_data, columns=["Property", "Value"])
        elif len(table_data[0]) == 3:
            df = pd.DataFrame(table_data, columns=["Metric", "Mean", "Std"])
        else:
            return jsonify({"error": "Invalid table data format"}), HTTP_BAD_REQUEST
        filename = f"additional_info_{uuid.uuid4().hex[:8]}.xlsx"
        file_path = ensure_user_vis_dir() / filename
        with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
            excel_table(df).to_excel(writer, sheet_name=sheet_name, index=False)
            style_workbook(writer.book)
        return jsonify({"filename": filename})
    except Exception as e:
        logger.error("Error generating additional info Excel: %s", str(e))
        return jsonify({"error": "The workbook could not be written."}), HTTP_INTERNAL_SERVER_ERROR


# Session files that a shared model file may contain when the sender asks for them.
SHARE_PLOT_FILES = ["visualizations.pdf"]


def _flag_arg(name: str) -> bool:
    return str(request.args.get(name, "")).strip().lower() in {"1", "true", "yes", "on"}


@bp.route("/export-bundle")
@shows_model_of_the_page
def export_bundle():
    """Zip the run manifest, model card, and fitted objects for this session.

    With share=1 the file is written for another person: the record contains the
    sender's note and states whether the model keeps training rows, and the results
    workbook and the graphics PDF stay out unless plots=1 asks for the PDF.
    """
    from python_scripts.reporting.bundle import RESULTS_WORKBOOK_NAME, write_bundle

    if request.method == "HEAD":
        # The page asks first whether the session still has its model. No file is written for that.
        return ""
    store = get_session_storage()
    vis_dir = ensure_user_vis_dir()
    share = None
    extra = [RESULTS_WORKBOOK_NAME, "visualizations.pdf"]
    if _flag_arg("share"):
        share = {"note": request.args.get("note", ""), "sender_name": request.args.get("sender", "")}
        extra = list(SHARE_PLOT_FILES) if _flag_arg("plots") else []
    try:
        path = write_bundle(store, vis_dir, extra_files=extra, share=share)
    except (FileNotFoundError, ValueError) as e:
        return jsonify({"error": str(e)}), HTTP_NOT_FOUND
    except Exception as e:
        logger.error("Bundle export failed: %s", e, exc_info=True)
        return jsonify({"error": "The bundle could not be written."}), HTTP_INTERNAL_SERVER_ERROR
    model_name = secure_filename(str(store.get("model_name") or "model")) or "model"
    kind = "shared_model" if share is not None else "bundle"
    return send_file(path, as_attachment=True, download_name=f"digiterra_{model_name}_{kind}.zip")


@bp.route("/share-info")
@shows_model_of_the_page
def share_info():
    """The contents of a shared file of this session's model."""
    from python_scripts.reporting.artifact import training_rows_held
    from python_scripts.reporting.bundle import MANIFEST_NAME, fitted_objects, opening_needs, share_reveals

    store = get_session_storage()
    vis_dir = ensure_user_vis_dir()
    if store.get("model") is None or not (vis_dir / MANIFEST_NAME).is_file():
        return jsonify({"error": "No trained model in this session."}), HTTP_NOT_FOUND
    held = training_rows_held(fitted_objects(store))
    manifest = json.loads((vis_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    from python_scripts.reporting import sender_identity

    return jsonify(
        {
            "sender_code": (sender_identity.own_identity() or {}).get("code"),
            "needs": opening_needs(manifest),
            "model": (manifest.get("model") or {}).get("name"),
            "file_name": (manifest.get("data") or {}).get("filename"),
            "training_rows_in_model": held,
            "training_rows": (manifest.get("applicability") or {}).get("n_train"),
            "reveals": share_reveals(manifest),
            "plots_available": (vis_dir / "visualizations.pdf").is_file(),
        }
    )


def _saved_upload(field: str = "bundle"):
    """Save the uploaded zip into the session folder. Returns (path, error response)."""
    if field not in request.files or request.files[field].filename == "":
        return None, (jsonify({"error": "No model file was uploaded."}), HTTP_BAD_REQUEST)
    upload = request.files[field]
    if not upload.filename.lower().endswith(".zip"):
        return None, (jsonify({"error": "A model file is a .zip file."}), HTTP_BAD_REQUEST)
    tmp = ensure_user_vis_dir() / f"import_{uuid.uuid4().hex[:8]}.zip"
    upload.save(tmp)
    return tmp, None


@bp.route("/inspect-bundle", methods=["POST"])
def inspect_bundle():
    """Read the run record of a model file and answer with its summary. The model is not read.

    The zip directory is checked against the size limits and the eight file names a
    bundle may contain, then manifest.json alone is read as JSON.
    """
    from python_scripts.reporting.bundle import (
        BundleError,
        import_allowed,
        member_check,
        model_summary,
        other_installations_allowed,
        read_manifest,
    )

    if not import_allowed():
        return jsonify({"error": "Bundle import is disabled on this deployment."}), HTTP_FORBIDDEN
    tmp, error = _saved_upload()
    if error:
        return error
    try:
        manifest = read_manifest(tmp)
        if not isinstance(manifest.get("model"), dict):
            raise BundleError("The run record names no model. The zip is not a DiGiTerra model file.")
        # The files of the zip are hashed and compared with the record. No file is parsed.
        summary = model_summary(manifest, member_check(tmp, manifest))
        return jsonify({"summary": summary, "other_allowed": other_installations_allowed()})
    except (BundleError, zipfile.BadZipFile) as e:
        return jsonify({"error": str(e)}), HTTP_BAD_REQUEST
    except Exception as e:
        logger.error("Bundle inspection failed: %s", e, exc_info=True)
        return jsonify({"error": "The model file could not be read."}), HTTP_BAD_REQUEST
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


@bp.route("/trust-sender", methods=["POST"])
def trust_sender():
    """Put the sender of an uploaded model file on the trusted list of this installation.

    The file is uploaded again, so the key comes from a record whose sender signature
    verifies here. The person compares the sender code with the sender by another
    route before this request; the request cannot check that.
    """
    from python_scripts.reporting import sender_identity
    from python_scripts.reporting.bundle import (
        BundleError,
        member_check,
        model_summary,
        other_installations_allowed,
        read_manifest,
        sender_check,
    )

    if not other_installations_allowed():
        return jsonify({"error": "This deployment does not open model files of another installation."}), HTTP_FORBIDDEN
    tmp, error = _saved_upload()
    if error:
        return error
    try:
        manifest = read_manifest(tmp)
        members = member_check(tmp, manifest)
        if members["problem"]:
            raise BundleError(
                f"{members['problem']} The zip was changed after the file was written. No sender was added."
            )
        state = sender_check(manifest)
        if state["state"] not in (sender_identity.UNKNOWN, sender_identity.TRUSTED):
            return jsonify({"error": "No sender was added because the file has no sender signature that verifies."}), (
                HTTP_BAD_REQUEST
            )
        name = sender_identity.clean_name(request.form.get("name")) or state["name"]
        sender_identity.trust(str(manifest["sender"]["public_key"]), name)
        return jsonify({"summary": model_summary(manifest, members), "other_allowed": True})
    except (BundleError, zipfile.BadZipFile, ValueError) as e:
        return jsonify({"error": str(e)}), HTTP_BAD_REQUEST
    except Exception as e:
        logger.error("Trust of a sender failed: %s", e, exc_info=True)
        return jsonify({"error": "The model file could not be read."}), HTTP_BAD_REQUEST
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass


@bp.route("/trusted-senders")
def trusted_senders():
    """The trusted list of this installation: sender code, name, and date added."""
    from python_scripts.reporting import sender_identity
    from python_scripts.reporting.bundle import other_installations_allowed

    if not other_installations_allowed():
        return jsonify({"senders": []})
    rows = [
        {"code": sender_identity.sender_code(key), "name": entry.get("name") or "", "added": entry.get("added")}
        for key, entry in sorted(sender_identity.trusted_senders().items())
    ]
    return jsonify({"senders": rows})


@bp.route("/forget-sender", methods=["POST"])
def forget_sender():
    """Remove the sender with the given code from the trusted list."""
    from python_scripts.reporting import sender_identity
    from python_scripts.reporting.bundle import other_installations_allowed

    if not other_installations_allowed():
        return jsonify({"error": "This deployment does not open model files of another installation."}), HTTP_FORBIDDEN
    code = str((request.get_json(silent=True) or {}).get("code") or "")
    for key in sender_identity.trusted_senders():
        if sender_identity.sender_code(key) == code:
            sender_identity.forget(key)
            return jsonify({"removed": True})
    return jsonify({"error": "No sender with this code is on the trusted list."}), HTTP_NOT_FOUND


@bp.route("/loaded-model")
def loaded_model():
    """Summary of the model that this session loaded from a file, for a page that was reloaded."""
    from python_scripts.reporting.bundle import model_summary

    store = get_session_storage()
    manifest = store.get("imported_manifest")
    has_model = store.get("model") is not None
    if not has_model or not isinstance(manifest, dict):
        return jsonify({"has_model": has_model, "loaded": False, "run": run_of_session(store) if has_model else None})
    summary = model_summary(manifest)
    summary["origin"] = (store.get("received") or {}).get("origin") or summary["origin"]
    return jsonify({"has_model": True, "loaded": True, "summary": summary, "run": run_of_session(store)})


@bp.route("/model-template.csv")
@shows_model_of_the_page
def model_template():
    """A CSV with the feature columns of the session's model as its header row and no data rows."""
    import csv
    import io

    store = get_session_storage()
    names = store.get("feature_order")
    if store.get("model") is None or not names:
        return jsonify({"error": "No model in this session."}), HTTP_NOT_FOUND
    # A model with past-value features reads the source columns of the file.
    from python_scripts.preprocessing.past_values import prediction_file_columns

    try:
        past = (store.get("inference_config") or {}).get("past_values")
        names = prediction_file_columns(past, list(names)) or names
    except (ValueError, TypeError, KeyError):
        pass
    buffer = io.StringIO()
    # A name that starts with = + - @ would be a formula in a spreadsheet program.
    csv.writer(buffer).writerow([_as_text_cell(str(n)) for n in names])
    model_name = secure_filename(str(store.get("model_name") or "model")) or "model"
    content = buffer.getvalue().encode("utf-8-sig")
    try:
        # The Save dialog of the desktop app copies a file of the session folder.
        (ensure_user_vis_dir() / "model_template.csv").write_bytes(content)
    except OSError as e:
        logger.warning("The template file was not written: %s", e)
    return send_file(
        io.BytesIO(content),
        as_attachment=True,
        download_name=f"digiterra_{model_name}_template.csv",
        mimetype="text/csv",
    )


@bp.route("/import-bundle", methods=["GET"])
def import_bundle_allowed():
    """Whether this deployment accepts a bundle, so the page can show or hide the form."""
    from python_scripts.reporting.bundle import import_allowed, other_installations_allowed

    return jsonify({"allowed": bool(import_allowed()), "other_allowed": bool(other_installations_allowed())})


@bp.route("/import-bundle", methods=["POST"])
@replaces_table
def import_bundle():
    """Load a bundle's fitted objects into this session so /predict can use them.

    Off unless DIGITERRA_ALLOW_BUNDLE_IMPORT is set. The current format is skops,
    which builds only the types the allowlist names, and the signature is checked
    before the artifact is read. A bundle in the older format holds a pickle, which
    runs code when it is read, and opens only where DIGITERRA_ALLOW_LEGACY_PICKLE
    says so. The desktop launcher sets the import flag.
    """
    from python_scripts.reporting.bundle import (
        OTHER_INSTALLATION,
        STORE_KEYS,
        BundleError,
        import_allowed,
        load_shared_bundle,
        model_summary,
        other_installations_allowed,
        package_drift,
    )

    if not import_allowed():
        return jsonify({"error": "Bundle import is disabled on this deployment."}), HTTP_FORBIDDEN
    # A run writes its model and its files into the session when it ends. A model opened
    # during the run left the page with the run and the predictions with the opened model,
    # so replaces_table refuses the request during a run and no run starts during the request.
    tmp, error = _saved_upload()
    if error:
        return error
    # A file of another installation opens only when the person asked for that on the page.
    accept_other = other_installations_allowed() and str(request.form.get("accept_other", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    try:
        manifest, objects, origin = load_shared_bundle(tmp, accept_other=accept_other)
    except (BundleError, zipfile.BadZipFile) as e:
        return jsonify({"error": str(e)}), HTTP_BAD_REQUEST
    except Exception as e:
        logger.error("Bundle import failed: %s", e, exc_info=True)
        return jsonify({"error": "The bundle could not be read."}), HTTP_BAD_REQUEST
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    vis_dir = ensure_user_vis_dir()
    store = get_session_storage()
    # Each answer value is built before the session changes. A record that stops this
    # code leaves the model and the result files of the session as they were.
    try:
        drift = package_drift(manifest)
        answer_summary = {**model_summary(manifest), "origin": origin}
        import tempfile

        from python_scripts.reporting.bundle import write_run_record as _trial_write

        with tempfile.TemporaryDirectory(prefix="dgt_record_") as scratch:
            _trial_write(Path(scratch), manifest)
    except Exception as e:
        logger.error("Bundle record refused: %s", e, exc_info=True)
        return jsonify(
            {"error": "The run record of the file could not be read. DiGiTerra did not load the model."}
        ), HTTP_BAD_REQUEST
    # The new name comes before the model, so a prediction that overlaps this request is refused.
    store["run_id"] = manifest.get("run_id")
    for key in STORE_KEYS:
        store[key] = objects.get(key)
    store["model_name"] = (manifest.get("model") or {}).get("name")
    store["imported_manifest"] = manifest
    # The model was trained on a table that this session does not have. A table of an
    # earlier upload stays for its own pages. Prediction reads the column kinds of the record.
    store["input_kinds"] = {
        str(i.get("name")): i.get("kind") for i in manifest.get("inputs") or [] if isinstance(i, dict)
    } or None
    store["received"] = (
        {
            "origin": OTHER_INSTALLATION,
            "key_id": (manifest.get("artifact") or {}).get("key_id"),
            "opened_at": datetime.datetime.now(datetime.UTC).replace(microsecond=0).isoformat(),
        }
        if origin == OTHER_INSTALLATION
        else None
    )
    # The files of the earlier run describe another model. The page drew the plots of
    # that run beside the loaded model's predictions, and an export wrote the earlier
    # run's record around the loaded model. The folder now has the loaded model's record.
    from python_scripts import config as _config
    from python_scripts.reporting.bundle import MODEL_BOUND_FILES, write_run_record

    _config.remove_run_outputs(vis_dir, also=MODEL_BOUND_FILES)
    write_run_record(vis_dir, manifest)
    # The session and the folder take the run name of the loaded record, so the three agree.
    _config.write_run_id(vis_dir, manifest.get("run_id"))
    return jsonify(
        {
            "model": manifest.get("model"),
            "data": manifest.get("data"),
            "created_at": manifest.get("created_at"),
            "package_drift": drift,
            "origin": origin,
            "summary": answer_summary,
            "run": run_of_session(store),
            "note": (
                "Installed package versions differ from the bundle for: " + ", ".join(drift) + "."
                if drift
                else "Installed package versions match the bundle."
            ),
        }
    )

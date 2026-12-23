"""User visualizations, download, and additional info."""

import io
import re
import uuid
import zipfile

import pandas as pd
from flask import Blueprint, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

from core.constants import HTTP_BAD_REQUEST, HTTP_FORBIDDEN, HTTP_INTERNAL_SERVER_ERROR, HTTP_NOT_FOUND
from core.helpers import ensure_user_vis_dir
from core.state import get_session_storage
from python_scripts.helpers import _as_text_cell, text_cells_as_text

bp = Blueprint("assets", __name__)
logger = __import__("logging").getLogger(__name__)


def _is_stale(vis_dir, filename: str) -> bool:
    """True for a file of an earlier run that could not be deleted when a later run finished."""
    from python_scripts.config import stale_outputs

    names = stale_outputs(vis_dir)
    return bool(names) and str(filename).replace("\\", "/").lstrip("/") in names


@bp.route("/user-visualizations/<path:filename>")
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
def download_visualization(filename):
    """Serve a file from user visualizations for download. Path traversal is blocked."""
    vis_dir = ensure_user_vis_dir()
    file_path = (vis_dir / filename).resolve()
    base_resolved = vis_dir.resolve()
    try:
        file_path.relative_to(base_resolved)
    except ValueError:
        return jsonify({"error": "File not found."}), HTTP_NOT_FOUND
    if not file_path.is_file() or _is_stale(vis_dir, file_path.relative_to(base_resolved).as_posix()):
        return jsonify({"error": "File not found."}), HTTP_NOT_FOUND
    requested_name = request.args.get("download_name", filename)
    download_name = secure_filename(requested_name) or filename
    return send_file(file_path, as_attachment=True, download_name=download_name)


_PREDICTION_COPY = re.compile(r"^predictions_[0-9a-f]{16}\.csv$")


@bp.route("/download/predictions.xlsx")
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
    buffer = io.BytesIO()
    try:
        frame = pd.read_csv(csv_path)
        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            text_cells_as_text(frame).to_excel(writer, sheet_name="Predictions", index=False)
    except Exception as e:
        logger.error("Error writing predictions workbook: %s", str(e))
        return jsonify({"error": "The predictions workbook could not be written."}), HTTP_INTERNAL_SERVER_ERROR
    buffer.seek(0)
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
            text_cells_as_text(df).to_excel(writer, sheet_name=sheet_name, index=False)
        return jsonify({"filename": filename})
    except Exception as e:
        logger.error("Error generating additional info Excel: %s", str(e))
        return jsonify({"error": "The workbook could not be written."}), HTTP_INTERNAL_SERVER_ERROR


@bp.route("/export-bundle")
def export_bundle():
    """Zip the run manifest, model card, and fitted objects for this session."""
    from python_scripts.reporting.bundle import write_bundle

    store = get_session_storage()
    vis_dir = ensure_user_vis_dir()
    try:
        path = write_bundle(store, vis_dir, extra_files=["model_results.xlsx", "visualizations.pdf"])
    except (FileNotFoundError, ValueError) as e:
        return jsonify({"error": str(e)}), HTTP_NOT_FOUND
    except Exception as e:
        logger.error("Bundle export failed: %s", e, exc_info=True)
        return jsonify({"error": "The bundle could not be written."}), HTTP_INTERNAL_SERVER_ERROR
    model_name = secure_filename(str(store.get("model_name") or "model")) or "model"
    return send_file(path, as_attachment=True, download_name=f"digiterra_{model_name}_bundle.zip")


@bp.route("/import-bundle", methods=["GET"])
def import_bundle_allowed():
    """Whether this deployment accepts a bundle, so the page can show or hide the form."""
    from python_scripts.reporting.bundle import import_allowed

    return jsonify({"allowed": bool(import_allowed())})


@bp.route("/import-bundle", methods=["POST"])
def import_bundle():
    """Load a bundle's fitted objects into this session so /predict can use them.

    Off unless DIGITERRA_ALLOW_BUNDLE_IMPORT is set. The current format is skops,
    which builds only the types the allowlist names, and the signature is checked
    before the artifact is read. A bundle in the older format holds a pickle, which
    runs code when it is read, and opens only where DIGITERRA_ALLOW_LEGACY_PICKLE
    says so. The desktop launcher sets the import flag.
    """
    from python_scripts.reporting.bundle import STORE_KEYS, BundleError, import_allowed, load_bundle, package_drift

    if not import_allowed():
        return jsonify({"error": "Bundle import is disabled on this deployment."}), HTTP_FORBIDDEN
    if "bundle" not in request.files or request.files["bundle"].filename == "":
        return jsonify({"error": "No bundle uploaded."}), HTTP_BAD_REQUEST
    upload = request.files["bundle"]
    if not upload.filename.lower().endswith(".zip"):
        return jsonify({"error": "A bundle is a .zip file."}), HTTP_BAD_REQUEST
    vis_dir = ensure_user_vis_dir()
    tmp = vis_dir / f"import_{uuid.uuid4().hex[:8]}.zip"
    upload.save(tmp)
    try:
        manifest, objects = load_bundle(tmp)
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
    store = get_session_storage()
    for key in STORE_KEYS:
        store[key] = objects.get(key)
    store["model_name"] = (manifest.get("model") or {}).get("name")
    store["imported_manifest"] = manifest
    # The files of the earlier run describe another model. The page drew the plots of
    # that run beside the loaded model's predictions, and an export wrote the earlier
    # run's record around the loaded model. The folder now has the loaded model's record.
    from python_scripts import config as _config
    from python_scripts.reporting.bundle import MODEL_BOUND_FILES, write_run_record

    _config.remove_run_outputs(vis_dir, also=MODEL_BOUND_FILES)
    write_run_record(vis_dir, manifest)
    # The session and the folder take the run name of the loaded record, so the three agree.
    store["run_id"] = manifest.get("run_id")
    _config.write_run_id(vis_dir, manifest.get("run_id"))
    drift = package_drift(manifest)
    return jsonify(
        {
            "model": manifest.get("model"),
            "data": manifest.get("data"),
            "created_at": manifest.get("created_at"),
            "package_drift": drift,
            "note": (
                "Installed package versions differ from the bundle for: " + ", ".join(drift) + "."
                if drift
                else "Installed package versions match the bundle."
            ),
        }
    )

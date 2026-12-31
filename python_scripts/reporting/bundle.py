"""Run manifest, model card, and portable model bundle.

A run's result lives in one browser session and dies with it. The manifest
records what was run, on which data, with which package versions, and what
came out, so a result can be cited and rerun. The model card renders the same
record as a page. The bundle is a zip of manifest, model card, and the fitted
objects, readable by scripts/score_bundle.py without the web app.

The artifact is written by python_scripts.reporting.artifact, which stores the
fitted objects as data with their types named and refuses to build a type outside
its allowlist, so loading one does not execute what the file says. Older bundles
carry a joblib pickle instead and are read only when DIGITERRA_ALLOW_LEGACY_PICKLE
is set. On top of that, every artifact is signed with HMAC-SHA256 under a key that
belongs to the installation (DIGITERRA_BUNDLE_KEY, or a key file generated once
in the app support directory). Import verifies the signature before anything is
unpickled: a bundle from another installation, or one altered after export, is
refused. Two installations that share a key can exchange bundles. Import is also
off unless DIGITERRA_ALLOW_BUNDLE_IMPORT is set; the desktop launcher sets it,
the server images do not.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import html
import json
import logging
import math
import os
import platform
import re
import secrets
import zipfile
from importlib import metadata
from pathlib import Path

import numpy as np

from python_scripts.preprocessing.guardrails import FINDING_TITLES
from python_scripts.reporting.artifact import ArtifactError, _describable, check_structure
from python_scripts.reporting.artifact import dumps as artifact_dumps
from python_scripts.reporting.artifact import loads as artifact_loads
from python_scripts.reporting.artifact import loads_legacy as artifact_loads_legacy
from python_scripts.reporting.artifact import serialized_size as artifact_serialized_size
from python_scripts.reporting.page_text import (
    OUTLIERS,
    SCALERS,
    SELECTION,
    TARGET_TRANSFORMS,
    TASKS,
    cleaning,
    number_signs,
    setting_value,
)

logger = logging.getLogger(__name__)

BUNDLE_FORMAT = "digiterra-bundle/3"
LEGACY_BUNDLE_FORMAT = "digiterra-bundle/1"
# Format 2 signed the fitted objects but not the run record, so an edited
# manifest.json still imported (probe of 2026-12-18). Format 3 also signs the record.
UNSIGNED_RECORD_FORMATS = ("digiterra-bundle/2", LEGACY_BUNDLE_FORMAT)
# A bundle is a small, known set of files. Anything else in the zip, or a part
# larger than these caps, is refused from the directory before a byte is
# inflated, because the signature can only be checked after model.joblib is read.
MAX_BUNDLE_MEMBERS = 32
MAX_BUNDLE_MEMBER_MB = float(os.environ.get("DIGITERRA_MAX_BUNDLE_MEMBER_MB", "512") or 512)
MAX_BUNDLE_TOTAL_MB = float(os.environ.get("DIGITERRA_MAX_BUNDLE_TOTAL_MB", "1024") or 1024)
MANIFEST_NAME = "manifest.json"
CARD_HTML_NAME = "model_card.html"
CARD_JSON_NAME = "model_card.json"
MODEL_NAME = "model.skops"
LEGACY_MODEL_NAME = "model.joblib"
BUNDLE_NAME = "model_bundle.zip"
TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "shap",
    "xgboost",
    "lightgbm",
    "catboost",
    "joblib",
    "torch",
)

# Keys of the training request with no reproducibility value, or that
# the manifest records under another name.
_REQUEST_SKIP = {"filename"}


def import_allowed() -> bool:
    return os.environ.get("DIGITERRA_ALLOW_BUNDLE_IMPORT", "").strip().lower() in {"1", "true", "yes", "on"}


def other_installations_allowed() -> bool:
    """Whether a bundle that another installation wrote may be opened on request.

    Off unless DIGITERRA_ALLOW_OTHER_BUNDLES is set. The desktop launcher sets it. A
    server that accepts bundles keeps the rule of one shared signing key unless its
    operator sets the variable.
    """
    return import_allowed() and os.environ.get("DIGITERRA_ALLOW_OTHER_BUNDLES", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Signing. The key never leaves the machine unless the user copies it.
KEY_FILE_NAME = "bundle_signing.key"


def _key_file() -> Path:
    from python_scripts import config

    return Path(config.APP_SUPPORT_DIR) / KEY_FILE_NAME


def signing_key(create: bool = True) -> bytes | None:
    """The installation's signing key: DIGITERRA_BUNDLE_KEY, else the key file.

    With create=True a missing key file is written with 32 random bytes (hex) and
    owner-only permissions. Returns None when there is no key and create=False.
    """
    env = os.environ.get("DIGITERRA_BUNDLE_KEY", "").strip()
    if env:
        return env.encode("utf-8")
    path = _key_file()
    try:
        if path.is_file():
            data = path.read_text(encoding="utf-8").strip()
            if data:
                return data.encode("utf-8")
        if not create:
            return None
        path.parent.mkdir(parents=True, exist_ok=True)
        token = secrets.token_hex(32)
        path.write_text(token, encoding="utf-8")
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return token.encode("utf-8")
    except OSError as e:
        logger.warning("Bundle signing key unavailable: %s", e)
        return None


def key_id(key: bytes) -> str:
    """A short public identifier for a key, so a mismatch can be explained."""
    return hashlib.sha256(b"digiterra-key-id:" + key).hexdigest()[:16]


def sign_bytes(data: bytes, key: bytes) -> str:
    return hmac.new(key, data, hashlib.sha256).hexdigest()


def record_bytes(manifest: dict) -> bytes:
    """The run record in the canonical form that is signed: sorted keys, no spaces,
    and without the record signature itself."""
    record = json.loads(json.dumps(manifest, default=str))
    artifact = record.get("artifact")
    if isinstance(artifact, dict):
        artifact.pop("record_signature", None)
    sender = record.get("sender")
    if isinstance(sender, dict):
        sender.pop("signature", None)
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def signature_valid(data: bytes, signature: str | None, key: bytes | None) -> bool:
    if not signature or key is None:
        return False
    return hmac.compare_digest(sign_bytes(data, key), signature)


def package_versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    try:
        out["digiterra"] = metadata.version("digiterra")
    except metadata.PackageNotFoundError:
        out["digiterra"] = _read_pyproject_version()
    return out


def _read_pyproject_version() -> str | None:
    try:
        import tomllib

        root = Path(__file__).resolve().parents[2]
        with open(root / "pyproject.toml", "rb") as f:
            return tomllib.load(f).get("project", {}).get("version")
    except Exception:
        return None


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return str(value)


_METRIC_KEYS = {
    "regression": [
        "trainscore",
        "valscore",
        "trainrmse",
        "valrmse",
        "trainmae",
        "valmae",
        "train_n",
        "test_n",
    ],
    "classification": [
        "accuracy",
        "precision",
        "recall",
        "f1score",
        "macro_precision",
        "macro_recall",
        "macro_f1score",
        "support",
    ],
    "cluster": [
        "best_k",
        "train_silhouette",
        "test_silhouette",
        "train_calinski_harabasz",
        "test_calinski_harabasz",
        "train_davies_bouldin",
        "test_davies_bouldin",
    ],
}

_METRIC_LABELS = {
    "trainscore": "R² (training)",
    "valscore": "R² (test)",
    "trainrmse": "RMSE (training)",
    "valrmse": "RMSE (test)",
    "trainmae": "MAE (training)",
    "valmae": "MAE (test)",
    "train_n": "Training rows",
    "test_n": "Test rows",
    "accuracy": "Accuracy",
    "precision": "Precision (weighted)",
    "recall": "Recall (weighted)",
    "f1score": "F1 (weighted)",
    "macro_precision": "Precision (macro)",
    "macro_recall": "Recall (macro)",
    "macro_f1score": "F1 (macro)",
    "support": "Test rows",
    "best_k": "Clusters",
    "train_silhouette": "Silhouette (training)",
    "test_silhouette": "Silhouette (test)",
    "train_calinski_harabasz": "Calinski-Harabasz (training)",
    "test_calinski_harabasz": "Calinski-Harabasz (test)",
    "train_davies_bouldin": "Davies-Bouldin (training)",
    "test_davies_bouldin": "Davies-Bouldin (test)",
}


def _applicability_record(store: dict) -> dict | None:
    """What the run recorded about the rows it was trained on.

    A reader of the card needs the detector, the threshold a new row is read
    against, and the range of each feature, since those are what decide whether a
    later prediction is reported as resting on data the model has seen.
    """
    app = store.get("applicability")
    if app is None:
        return None
    return {
        "detector": type(app.detector).__name__,
        "threshold": float(app.threshold),
        "percentile": float(app.percentile),
        "n_train": int(app.n_train),
        "feature_min": {k: float(v) for k, v in app.feature_min.items()},
        "feature_max": {k: float(v) for k, v in app.feature_max.items()},
    }


def _uncertainty_record(store: dict) -> dict | None:
    """What a reader needs to judge one prediction's interval or probability."""
    conformal = store.get("conformal")
    if conformal is None:
        model = store.get("model")
        has_proba = hasattr(model, "predict_proba") or hasattr(getattr(model, "best_estimator_", None), "predict_proba")
        return {"method": "class probabilities" if has_proba else "none", "per_row": bool(has_proba)}
    return {
        "method": "split conformal",
        "alpha": float(conformal.alpha),
        "coverage": 1.0 - float(conformal.alpha),
        "n_validation": int(conformal.n_validation),
        "half_width": {k: float(v) for k, v in conformal.half_width.items()},
        "scale": getattr(conformal, "scale", "linear"),
        "per_row": True,
    }


def data_record(store: dict) -> dict:
    """The file facts of the table in the store: name, rows, columns and SHA-256.

    A run reads this record when it reads the table. A file uploaded during the run
    replaces the record in the session, and the run record has to describe the table
    that the model was trained on.
    """
    return store.get("data_fingerprint") or {
        "note": "Uploaded before fingerprinting was in place; rows and columns recorded from memory.",
        "rows": int(len(store["data"])) if store.get("data") is not None else None,
        "columns": int(len(store["data"].columns)) if store.get("data") is not None else None,
    }


def _joins_sentence(data: dict) -> str | None:
    """The joins of the table as one paragraph, with the SHA-256 of each second file."""
    from python_scripts.preprocessing.join_tables import describe_join

    out = []
    for record in data.get("joins") or []:
        try:
            text = describe_join(record)
        except (KeyError, TypeError, ValueError):
            continue
        sha = (record.get("second_file") or {}).get("sha256")
        out.append(f"{text} SHA-256 of the second file: {sha}." if sha else text)
    return " ".join(out) or None


MAX_LISTED_LEVELS = 30


def _column_record(name: str, column) -> dict:
    """Kind of a column and its range or categories in the units of the file."""
    import pandas as pd

    values = column.dropna()
    numbers = values if pd.api.types.is_numeric_dtype(values) else pd.to_numeric(values, errors="coerce")
    if pd.api.types.is_bool_dtype(values):
        numbers = values.astype(float)
    finite = numbers[np.isfinite(numbers.astype(float))] if len(numbers) else numbers
    # A column of numbers with a few text cells (detection limits, codes) is a number column.
    if len(values) and len(finite) >= 0.5 * len(values):
        return {"name": name, "kind": "number", "min": float(finite.min()), "max": float(finite.max())}
    levels = sorted({str(v) for v in values})
    record = {"name": name, "kind": "category", "levels": levels[:MAX_LISTED_LEVELS], "level_count": len(levels)}
    if not levels:
        record = {"name": name, "kind": "empty"}
    return record


def input_record(store: dict) -> list[dict] | None:
    """One entry per feature column: number with its range in the file, or category with its values.

    The ranges are those of the whole model development file, in the units of the
    file. The applicability record has the ranges of the training rows on the scale
    that the model reads. A person who receives the model needs the first kind.
    """
    frame, names = store.get("data"), store.get("feature_order")
    if frame is None or not names or not hasattr(frame, "columns"):
        return None
    from python_scripts.helpers import text_category_columns, true_false_category_columns

    model = store.get("model")
    as_text = text_category_columns(model) | true_false_category_columns(model)
    out = []
    for name in names:
        if name not in frame.columns:
            out.append({"name": str(name), "kind": "unknown"})
            continue
        try:
            record = _column_record(str(name), frame[name])
            if str(name) in as_text and record.get("kind") == "number":
                # IDs such as 007 and 123, and True and False, read as numbers here. The model has categories.
                levels = sorted({str(v) for v in frame[name].dropna()})
                record = {
                    "name": str(name),
                    "kind": "category",
                    "levels": levels[:MAX_LISTED_LEVELS],
                    "level_count": len(levels),
                }
            out.append(record)
        except Exception as e:
            logger.debug("No input record for %s: %s", name, e)
            out.append({"name": str(name), "kind": "unknown"})
    return out


def output_record(store: dict, problem_type: str) -> list[dict] | None:
    """One entry per target: its range in the file (regression) or its classes."""
    frame, names = store.get("data"), store.get("predictor_names")
    if hasattr(names, "tolist"):
        names = names.tolist()
    if frame is None or not names or problem_type == "cluster" or not hasattr(frame, "columns"):
        return None
    out = []
    for name in names:
        if name not in frame.columns:
            out.append({"name": str(name), "kind": "unknown"})
            continue
        try:
            if problem_type == "classification":
                levels = sorted({str(v) for v in frame[name].dropna()})
                out.append(
                    {
                        "name": str(name),
                        "kind": "category",
                        "levels": levels[:MAX_LISTED_LEVELS],
                        "level_count": len(levels),
                    }
                )
            else:
                out.append(_column_record(str(name), frame[name]))
        except Exception as e:
            logger.debug("No output record for %s: %s", name, e)
            out.append({"name": str(name), "kind": "unknown"})
    return out


def build_manifest(
    store: dict, request: dict, result: dict, problem_type: str, model_name: str, data: dict | None = None
) -> dict:
    """Assemble the run record from the session store, the request, and the result."""
    metrics = {k: result.get(k) for k in _METRIC_KEYS.get(problem_type, []) if k in result}
    cv = result.get("cross_validation_summary")
    manifest = {
        "format": BUNDLE_FORMAT,
        "created_at": _dt.datetime.now(_dt.UTC).replace(microsecond=0).isoformat(),
        "data": data if data is not None else data_record(store),
        "model": {
            "name": model_name,
            "problem_type": problem_type,
            "estimator": type(store.get("model")).__name__ if store.get("model") is not None else None,
            "params": result.get("model_params"),
            "features": list(store.get("feature_order") or []),
            "targets": [str(t) for t in (store.get("predictor_names") or [])],
            "seed": store.get("seed"),
        },
        "request": {k: _json_safe(v) for k, v in request.items() if k not in _REQUEST_SKIP},
        "preprocessing": {
            "feature_scaler": store.get("feature_scaler"),
            "inference_config": store.get("inference_config"),
            "impute_fill_values": store.get("impute_fill_values"),
            "zero_fill_values": store.get("zero_fill_values"),
            "split_note": result.get("split_note"),
            "past_values_note": result.get("past_values_note"),
            "target_transform": result.get("target_transform") or "none",
            "detection_limits": store.get("detection_limits"),
            "feature_selection": result.get("feature_selection_info"),
            "outliers": result.get("outlier_info"),
        },
        "inputs": input_record(store),
        "outputs": output_record(store, problem_type),
        "applicability": _applicability_record(store),
        "uncertainty": _uncertainty_record(store),
        "metrics": metrics,
        "cross_validation": cv,
        "baseline": result.get("baseline"),
        "score_ranges": result.get("score_ranges"),
        "data_checks": result.get("data_checks"),
        "environment": {
            "packages": package_versions(),
            **platform_record(),
        },
    }
    return _json_safe(manifest)


def _rows(pairs) -> str:
    out = []
    for k, v in pairs:
        if v is None or v == "" or v == []:
            continue
        v = number_signs(v) if isinstance(v, str) else setting_value(v)
        out.append(f"<tr><th>{html.escape(str(k))}</th><td>{html.escape(str(v))}</td></tr>")
    return "\n".join(out)


def _utc_minute(value) -> str | None:
    """A time of the record as "2026-12-31 16:07 UTC". Text that is not a time stays as it is."""
    try:
        moment = _dt.datetime.fromisoformat(str(value))
    except ValueError:
        return None if value is None else str(value)
    if moment.tzinfo is not None:
        moment = moment.astimezone(_dt.UTC)
    return f"{moment:%Y-%m-%d %H:%M} UTC"


def _decimals(metrics: dict) -> int:
    """The decimal places of the run, read from its scores. A record keeps them as text such as "0.510"."""
    texts = [v for v in metrics.values() if isinstance(v, str) and re.fullmatch(r"-?\d+(\.\d+)?", v)]
    return max((len(v.partition(".")[2]) for v in texts), default=3) if texts else 3


def _score_text(value, digits: int) -> str:
    """A score of the baseline with the decimal places of the run."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = f"{value:.{digits}f}"
    return number_signs(str(value))


def _short(value: float) -> str:
    return number_signs(f"{value:.4g}")


def _width_text(value: float, digits: int) -> str:
    """The half-width of an interval. A width that the decimal places would show as 0 keeps four digits."""
    text = f"{value:.{digits}f}"
    return text if float(text) else _short(value)


def _preprocessing_rows(record: dict, problem_type: str | None) -> list[tuple]:
    """The settings of the run with the names of the forms. manifest.json has the whole record."""
    config = record.get("inference_config") or {}
    scaler, transform = record.get("feature_scaler"), record.get("target_transform")
    selection, outliers = record.get("feature_selection") or {}, record.get("outliers") or {}
    limits = record.get("detection_limits") or {}
    rows = [
        ("Scaling", SCALERS.get(str(scaler), scaler)),
        (
            "Target transform",
            TARGET_TRANSFORMS.get(str(transform), transform) if problem_type == "regression" else None,
        ),
        ("Units", config.get("units")),
        ("Text columns converted", config.get("encoded_columns")),
    ]
    if config:
        rows += cleaning(
            config.get("drop_missing"),
            config.get("impute_strategy"),
            config.get("drop_zero"),
            config.get("zero_handle"),
        )
    rows += [
        ("Values that fill blanks", record.get("impute_fill_values") or None),
        ("Values that replace zeros", record.get("zero_fill_values") or None),
        ("Detection limit rule", limits.get("rule")),
        ("Columns with detection limits", list(limits.get("columns") or {})),
        ("Codes for missing values", config.get("number_codes") or None),
        ("Units removed from numbers", config.get("read_as_number") or None),
        ("Feature selection", SELECTION.get(str(selection.get("method")), selection.get("method"))),
        ("Targets for feature selection", selection.get("targets")),
        ("Selected features", selection.get("selected_features")),
        ("Outlier method", OUTLIERS.get(str(outliers.get("method")), outliers.get("method"))),
        ("Outlier rows", _outlier_rows_text(outliers)),
        ("Split", record.get("split_note") or None),
    ]
    return rows


def _outlier_rows_text(outliers: dict) -> str | None:
    if outliers.get("n_outliers") is None:
        return None
    return f"{outliers['n_outliers']} {'capped' if outliers.get('action') == 'cap' else 'removed'}"


def _addon_library_text(model: dict, env: dict) -> str:
    """ " LightGBM 4.7.0," for a model of the boosting add-on, for the first line of the model card."""
    estimator = str((model or {}).get("estimator") or "")
    for label, package in (("LightGBM", "lightgbm"), ("CatBoost", "catboost")):
        if estimator.startswith(label) and (env or {}).get(package):
            return f" {label} {env[package]},"
    return ""


RELEASES_URL = "https://github.com/rowanterra/DiGiTerra/releases/latest"
# Libraries that a copy of DiGiTerra can lack, with the start of the class names of their models.
_ADDON_PACKAGES = (("LightGBM", "lightgbm"), ("CatBoost", "catboost"))


def opening_needs(manifest: dict) -> dict:
    """What a person needs to open a shared file: the version of DiGiTerra and an add-on library or None."""
    env = (manifest.get("environment") or {}).get("packages") or {}
    estimator = str((manifest.get("model") or {}).get("estimator") or "")
    addon = next((label for label, _ in _ADDON_PACKAGES if estimator.startswith(label)), None)
    return {"version": env.get("digiterra"), "addon": addon}


def _opening_html(manifest: dict, sender_code: str | None) -> str:
    """The first part of the model card in a shared file, for a person who has not opened the model yet."""
    needs = opening_needs(manifest)
    version = f" {html.escape(str(needs['version']))} or later" if needs["version"] else ""
    addon = f" The model also needs the {needs['addon']} library of the boosting add-on." if needs["addon"] else ""
    columns = _prediction_file_columns(manifest) or [str(i.get("name")) for i in _recorded_inputs(manifest)]
    code = (
        f"<li>Check that the summary shows the sender code <strong>{html.escape(sender_code)}</strong>. "
        "Then compare the code with the sender by phone or in person, because a forged file can state any code.</li>"
        if sender_code
        else "<li>This file has no sender code. Ask the sender whether the file is theirs.</li>"
    )
    link = f'<a href="{RELEASES_URL}">{RELEASES_URL}</a>'
    parts = [
        "<h2>How to open this model</h2>",
        f"<p>The .zip file opens in DiGiTerra{version}, which is free at {link}.{addon}</p>",
        "<ol>",
        "<li>Keep the .zip file as it is, without unpacking it.</li>",
        "<li>On the welcome screen of DiGiTerra, click <strong>Open a Shared Model</strong> and choose the file.</li>",
        code,
        "<li>Click <strong>Open This Model</strong>, then upload a file of new rows with these columns: ",
        f"{html.escape(', '.join(columns))}.</li>",
        "</ol>",
    ]
    return "\n".join(parts)


def render_model_card(manifest: dict, opening: str = "") -> str:
    """A single-file HTML page from the manifest. No script, no external assets.

    `opening` is the HTML of _opening_html, for the card in a shared file.
    """
    from core.citation import citation
    from core.disclaimer import DISCLAIMER
    from python_scripts.helpers import score_names
    from python_scripts.model_registry import page_name

    m = manifest
    model = m.get("model", {})
    data = m.get("data", {}) or {}
    metrics = m.get("metrics", {}) or {}
    checks = m.get("data_checks") or {}
    baseline = m.get("baseline") or {}
    env = (m.get("environment") or {}).get("packages", {}) or {}
    digits = _decimals(metrics)

    applicability = m.get("applicability") or {}
    if applicability:
        ranges = ", ".join(
            f"{html.escape(str(k))} {_short(applicability['feature_min'][k])} to "
            f"{_short(applicability['feature_max'][k])}"
            for k in list(applicability.get("feature_min", {}))[:12]
        )
        more = (
            "" if len(applicability.get("feature_min", {})) <= 12 else " Further features are listed in the manifest."
        )
        applicability_html = (
            f"<p>An {html.escape(applicability['detector'])} was fitted on the "
            f"{applicability['n_train']} training rows, on the same features the model reads. "
            f"A prediction row that scores below {_score_text(applicability['threshold'], 4)}, which is percentile "
            f"{applicability['percentile']:.0f} of the training rows' own scores, is reported as "
            "unlike the training data. The threshold is recorded here and is not recomputed from a new file, "
            "because a file of unusual rows would otherwise look ordinary against itself.</p>"
            f"<p>Each prediction also lists the features whose value falls outside the training range. "
            "The ranges below are on the scale that the model reads, which is after feature scaling "
            f"when the run used a scaler. {ranges}.{more}</p>"
        )
    else:
        applicability_html = (
            "<p>This run recorded no applicability measure, and a prediction has no statement of how far "
            "its row is from the training rows.</p>"
        )

    uncertainty = m.get("uncertainty") or {}
    if uncertainty.get("method") == "split conformal":
        widths = ", ".join(
            f"{html.escape(str(k))} ± {_width_text(v, digits)}" for k, v in uncertainty.get("half_width", {}).items()
        )
        if uncertainty.get("scale") == "log10":
            widths = ", ".join(
                f"{html.escape(str(k))} × or ÷ {10.0**v:.4g}" for k, v in uncertainty.get("half_width", {}).items()
            )
            measure = (
                "The model was fitted to the base 10 logarithm of the target, and the interval is a factor of the "
                f"prediction. The factor is 10 to the quantile of the absolute residuals of the logarithm on the "
                f"{uncertainty['n_validation']} test rows: {widths}."
            )
        else:
            measure = (
                "The half-width is the quantile of the absolute "
                f"residuals on the {uncertainty['n_validation']} test rows, in target units: {widths}."
            )
        uncertainty_html = (
            f"<p>Each prediction carries a {uncertainty['coverage'] * 100:.0f}% interval from split "
            f"conformal, with alpha {uncertainty['alpha']:.2f}. {measure}</p>"
            "<p>Split conformal assumes that new rows are exchangeable with the test rows. Where the rows "
            "are not exchangeable, the stated coverage does not apply. The novelty score under Applicability "
            "cannot verify that assumption. A row that the score marks as unlike the training rows is outside "
            "the data on which the interval was measured.</p>"
        )
    elif uncertainty.get("method") == "class probabilities":
        uncertainty_html = (
            "<p>Each prediction carries the probability of each class and the highest of them, which is what "
            "this estimator reports per row.</p>"
        )
    else:
        uncertainty_html = (
            "<p>This estimator reports no probability, and an interval is defined for a regression target "
            "and not for a class. A prediction from this run has no per-row measure of uncertainty.</p>"
        )

    title = f"{page_name(model['name']) if model.get('name') else 'Model'} on {data.get('filename', 'uploaded data')}"
    if checks.get("forced"):
        title += " (less valid for conclusion making)"
    findings_html = ""
    blocking = checks.get("blocking") or []
    warnings = checks.get("warnings") or []
    if blocking:
        findings_html += "<p class='block'><strong>Less valid for conclusion making.</strong> "
        findings_html += "A problem in the data blocked this run and the override trained it anyway. "
        findings_html += html.escape(" ".join(f["message"] for f in blocking))
        if checks.get("override_reason"):
            findings_html += " Reason given: " + html.escape(str(checks["override_reason"]))
        findings_html += "</p>"
    if warnings:
        findings_html += (
            "<p class='warn'><strong>Data warning"
            + ("s" if len(warnings) > 1 else "")
            + ".</strong> "
            + html.escape(" ".join(f["message"] for f in warnings))
        )
        findings_html += "</p>"
    if not blocking and not warnings and checks:
        findings_html = f"<p>None for {checks.get('n_rows')} rows and {checks.get('n_features')} features.</p>"

    for note in checks.get("notes") or []:
        findings_html += f"<p>{html.escape(str(note.get('title')))}: {html.escape(str(note.get('message')))}</p>"

    repairs = checks.get("repairs") or []
    if repairs:
        findings_html += "<p class='warn'><strong>Values changed by DiGiTerra.</strong> " + html.escape(
            " ".join(str(r) for r in repairs)
        )
        findings_html += "</p>"

    baseline_html = ""
    if baseline.get("metric"):
        verdict = {
            True: "The model scores higher than the baseline.",
            False: "The model does not score higher than the baseline.",
            None: "",
        }[baseline.get("model_beats_baseline")]
        if baseline.get("verdict") and baseline.get("model_beats_baseline") is False:
            verdict = html.escape(str(baseline["verdict"]))
        baseline_html = (
            f"<p>{html.escape(str(baseline.get('description')))} scores "
            f"{html.escape(_score_text(baseline.get('baseline_value'), digits))} "
            f"{html.escape(str(baseline.get('metric')))} on the "
            f"test set; the model scores {html.escape(_score_text(baseline.get('model_value'), digits))}. {verdict}</p>"
        )
    last_value = baseline.get("last_value") or {}
    if last_value.get("sentence"):
        baseline_html += f"<p><strong>Repeating the last value.</strong> {html.escape(str(last_value['sentence']))}</p>"
    past_note = (m.get("preprocessing") or {}).get("past_values_note")
    if past_note:
        baseline_html += f"<p><strong>Past values.</strong> {html.escape(str(past_note))}</p>"

    from python_scripts.preprocessing.holdout_rows import score_range_text

    ranges_text = score_range_text(m.get("score_ranges"), digits)
    ranges_html = f"<p>{html.escape(ranges_text)}</p>" if ranges_text else ""

    metric_rows = _rows(
        (_METRIC_LABELS.get(k, k), "not defined" if str(v).strip().lower() == "nan" else v) for k, v in metrics.items()
    )
    cv = m.get("cross_validation")
    cv_html = ""
    if isinstance(cv, list) and cv:
        cv_names = score_names([r for r in cv if isinstance(r, dict) and "Metric" in r])
        cv_html = "<h2>Cross-validation</h2><table>" + _rows(
            (
                cv_names.get(str(r.get("Metric", r.get("metric", "")))) or str(r.get("Metric", r.get("metric", ""))),
                _score_text(r.get("Mean", r.get("mean")), 0)
                if r.get("Std", r.get("std")) == ""
                else f"{_score_text(r.get('Mean', r.get('mean')), digits)} ± "
                f"{_score_text(r.get('Std', r.get('std')), digits)}",
            )
            for r in cv
            if isinstance(r, dict)
        )
        cv_html += "</table>"

    intended = (
        "This card describes one training run of one estimator on one file. The scores are from a single "
        "train/test split at the seed shown; they are not a claim about other data, other sites, or "
        "other time periods. Predictions on rows outside the training ranges are extrapolations."
    )

    reproduce = (
        "Retraining with the same file, seed, and package versions reproduces this run on the same type of "
        "machine. The fitted model in the bundle predicts the same values on any machine."
    )
    if any(k in str(model.get("estimator") or "") for k in TREE_FAMILY):
        reproduce += (
            " This is a tree model: retraining on another processor type (x86_64 or arm64) can resolve "
            "tied splits differently and change the metrics."
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model card: {html.escape(title)}</title>
<style>
body {{ font-family: Arial, Helvetica, sans-serif; color: #2b2f2c; background: #fbfaf7; margin: 0; }}
main {{ max-width: 860px; margin: 0 auto; padding: 32px 24px 64px; }}
h1 {{ font-size: 1.5em; margin: 0 0 4px; color: #24503d; }}
h2 {{ font-size: 1.1em; margin: 28px 0 8px; color: #24503d; border-bottom: 1px solid #d7dbd4; padding-bottom: 4px; }}
p {{ line-height: 1.5; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.95em; }}
th, td {{ text-align: left; vertical-align: top; padding: 5px 8px; border-bottom: 1px solid #d7dbd4; }}
th {{ width: 34%; font-weight: normal; }}
td {{ overflow-wrap: anywhere; }}
.meta {{ margin: 0 0 20px; }}
.small {{ font-size: 0.85em; }}
.warn {{ border-left: 3px solid #b07a1a; background: #fbf5e8; padding: 8px 12px; }}
.block {{ border-left: 3px solid #8a2a2a; background: #f8ecec; padding: 8px 12px; }}
</style>
</head>
<body>
<main>
<h1>{html.escape(title)}</h1>
<p class="meta">Created {html.escape(str(_utc_minute(m.get("created_at"))))}.
DiGiTerra {html.escape(str(env.get("digiterra")))},
scikit-learn {html.escape(str(env.get("scikit-learn")))},{html.escape(_addon_library_text(model, env))}
Python {html.escape(str(env.get("python")))}.</p>
{opening}
<h2>Data</h2>
<table>
{
        _rows(
            [
                ("File", data.get("filename")),
                ("SHA-256", data.get("sha256")),
                ("Bytes", data.get("bytes")),
                ("Rows", data.get("rows")),
                ("Columns", data.get("columns")),
                ("Joined files", _joins_sentence(data)),
                ("Uploaded", _utc_minute(data.get("uploaded_at"))),
                ("Note", data.get("note")),
            ]
        )
    }
</table>

<h2>Model</h2>
<table>
{
        _rows(
            [
                ("Name", page_name(model["name"]) if model.get("name") else None),
                ("Task", TASKS.get(str(model.get("problem_type")), model.get("problem_type"))),
                ("Estimator", model.get("estimator")),
                ("Seed", model.get("seed")),
                ("Features", ", ".join(model.get("features") or [])),
                ("Targets", ", ".join(model.get("targets") or [])),
                ("Hyperparameters", model.get("params")),
            ]
        )
    }
</table>

<h2>Preprocessing and split</h2>
<table>
{_rows(_preprocessing_rows(m.get("preprocessing") or {}, model.get("problem_type")))}
</table>

<h2>Data warnings</h2>
{findings_html or "<p>No checks of the data were recorded for this run.</p>"}

<h2>Performance</h2>
<table>
{metric_rows}
</table>
{ranges_html}
{baseline_html}
{cv_html}

<h2>Applicability</h2>
{applicability_html}

<h2>Uncertainty</h2>
{uncertainty_html}

<h2>Intended use and limits</h2>
<p>{intended}</p>

<h2>Environment</h2>
<table>
{_rows(env.items())}
<tr><th>Platform</th><td>{html.escape(str((m.get("environment") or {}).get("platform")))}</td></tr>
</table>
<p>{html.escape(reproduce)}</p>

<h2>Citation and disclaimer</h2>
<p class="small">{html.escape(citation()["text"])}</p>
<p class="small">Disclaimer: {html.escape(DISCLAIMER)}</p>
</main>
</body>
</html>
"""


def write_run_record(vis_dir: Path, manifest: dict) -> dict[str, Path]:
    """Write manifest.json, model_card.json, and model_card.html into the session directory."""
    vis_dir = Path(vis_dir)
    vis_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "manifest": vis_dir / MANIFEST_NAME,
        "card_json": vis_dir / CARD_JSON_NAME,
        "card_html": vis_dir / CARD_HTML_NAME,
    }
    with open(paths["manifest"], "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    with open(paths["card_json"], "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)
    with open(paths["card_html"], "w", encoding="utf-8") as f:
        f.write(render_model_card(manifest))
    return paths


STORE_KEYS = (
    "model",
    "X_scaler",
    "y_scaler",
    "feature_order",
    "predictor_names",
    "model_type",
    "inference_config",
    "impute_fill_values",
    "zero_fill_values",
    "seed",
    "y_train_mean",
    "y_train_std",
    "training_visualization",
    "applicability",
    "conformal",
)


# Files in the session folder that describe one model and that no run record lists.
# The first rows are written after a run, the next rows at prediction, and the last
# rows by a run. A model loaded from a bundle removes each of them.
MODEL_BOUND_FILES = (
    MANIFEST_NAME,
    CARD_JSON_NAME,
    CARD_HTML_NAME,
    BUNDLE_NAME,
    "predictions.csv",
    "predictor_spread.png",
    "feature_map.png",
    "training_feature_map.json",
    "training_plot_data.json",
    "training_predictor_spread.json",
    "training_target_summary.json",
    "model_performance.xlsx",
    "model_results.xlsx",
    "visualizations.pdf",
    "shap_summary.png",
    "shap_summary_advanced.png",
    "file_model_ranges.png",
    "file_model_predictions.png",
    "file_model_measured.png",
)


def fitted_objects(store: dict) -> dict:
    return {k: store.get(k) for k in STORE_KEYS}


def serialized_size(store: dict) -> int:
    """Bytes the session's fitted objects take when written, without holding them."""
    return artifact_serialized_size(fitted_objects(store))


MIXED_RUN_MESSAGE = (
    "The model, the run record, and the result files of this session are not from one run. "
    "A run did not finish writing. Train the model again, then export the bundle."
)


def _check_one_run(store: dict, vis_dir: Path, manifest: dict) -> None:
    """Refuse a session whose model, record and result files name different runs.

    A run names itself in the folder before its files move, in the session with the
    model, and in the record. A server that stops between these steps, or a record that
    could not be written, leaves names that differ. A session from an earlier version
    has no name in any of the three places and is exported as before.
    """
    from python_scripts.config import read_run_id

    names = {store.get("run_id"), manifest.get("run_id"), read_run_id(vis_dir)}
    if len(names) > 1:
        raise ValueError(MIXED_RUN_MESSAGE)


MAX_SHARE_NOTE = 600
# The contents of a shared model file, as the Share This Model dialog lists them.
SHARE_REVEALS = [
    "Fitted model, with its settings and its coefficients, trees, or weights",
    "Model development file: name, size, row and column counts, SHA-256 hash, and time of the upload",
    "Names of the feature and target columns",
    "Lowest and highest value of each number column, and the values of each category column",
    "Mean and spread of each feature, which the scaler keeps",
    "Scores, data warnings, and the baseline with the mean or the class counts of the target",
    "Settings, seed, and time of the run, with the package versions and the operating system of this computer",
    "Model card (model_card.html): steps to open the model, sender code, and columns that new rows need",
]


def _named(names) -> str:
    return ", ".join(f"'{n}'" for n in names)


def share_reveals(manifest: dict) -> list[str]:
    """The list of the Share This Model dialog for one run record.

    SHARE_REVEALS applies to each run. The lines after it apply to a run whose
    record has the item: a joined file, past-value columns, a column that the split
    or the scores name, detection limits, and fill values.
    """
    lines = list(SHARE_REVEALS)
    data = manifest.get("data") if isinstance(manifest.get("data"), dict) else {}
    for record in data.get("joins") or []:
        if not isinstance(record, dict):
            continue
        second = record.get("second_file") if isinstance(record.get("second_file"), dict) else {}
        columns = [str(c) for c in (record.get("first_columns") or []) + (record.get("second_columns") or [])]
        added = [str(c) for c in record.get("added_columns") or []]
        line = (
            f"Second file of the join: name ('{second.get('filename') or 'not recorded'}'), size, "
            "row and column counts, and SHA-256 hash"
        )
        lines.append(line)
        lines.append(
            f"Matching columns of the join ({_named(dict.fromkeys(columns))}), its row counts, "
            f"and the names of the added columns{f' ({_named(added)})' if added else ''}"
        )
    prep = manifest.get("preprocessing") if isinstance(manifest.get("preprocessing"), dict) else {}
    config_ = prep.get("inference_config") if isinstance(prep.get("inference_config"), dict) else {}
    past = config_.get("past_values") if isinstance(config_.get("past_values"), dict) else {}
    spec = past.get("spec") if isinstance(past.get("spec"), dict) else {}
    if spec:
        site = spec.get("site_column")
        lines.append(
            f"Past-value settings: time column ('{spec.get('time_column')}')"
            + (f", site column ('{site}') and number of sites" if site else "")
            + f", source columns ({_named(spec.get('columns') or [])}), and time between readings"
        )
    request = manifest.get("request") if isinstance(manifest.get("request"), dict) else {}
    named = {k: v for k, v in request.items() if k.endswith("Column") and isinstance(v, str) and v and not v.isdigit()}
    if named:
        lines.append(f"Columns that the split and the scores use: {_named(dict.fromkeys(named.values()))}")
    limits = prep.get("detection_limits") if isinstance(prep.get("detection_limits"), dict) else {}
    if limits.get("columns"):
        lines.append("For each column with a detection limit, the limit")
    if prep.get("impute_fill_values") or prep.get("zero_fill_values"):
        lines.append("For each column whose blanks or zeros the run filled, the fill value")
    return lines


# Hashes of the files in the zip, in the run record. The record is signed, so the
# two signatures cover each listed file. manifest.json is the record itself, and
# model_card.json is a copy of the record that the reader compares with the record.
MEMBERS_KEY = "members"
_UNLISTED_MEMBERS = (MANIFEST_NAME, CARD_JSON_NAME)


def write_bundle(store: dict, vis_dir: Path, extra_files: list[str] | None = None, share: dict | None = None) -> Path:
    """Zip manifest, model card, fitted objects, and any listed session files.

    `share` marks a file written for another person: {"note": text of the sender}.
    The record then states the note and whether the model keeps training rows. The
    caller decides which session files go in; a shared file has none by default.
    """
    vis_dir = Path(vis_dir)
    manifest_path = vis_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError("This session has no manifest. Train a model, then export the bundle.")
    if store.get("model") is None:
        raise ValueError("No trained model in this session.")

    try:
        model_bytes = artifact_dumps(fitted_objects(store))
        written_kind = type(_describable(fitted_objects(store)).get("model")).__name__
    except ArtifactError as e:
        raise ValueError(str(e)) from e
    from python_scripts.reporting.artifact import untrusted_types

    refused = untrusted_types(model_bytes)
    if refused:
        # A file with such a type is refused by each copy, the copy of the writer too.
        raise ValueError(
            "This model has a type that a model file cannot contain: " + ", ".join(refused[:3]) + ". "
            "The file was not written because no copy of DiGiTerra opens such a file."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _check_one_run(store, vis_dir, manifest)
    key = signing_key(create=True)
    manifest["artifact"] = {
        "file": MODEL_NAME,
        "sha256": sha256_bytes(model_bytes),
        "bytes": len(model_bytes),
        # The class of the model in the file. For a hyperparameter search this is the
        # class of the best estimator, and model.estimator names the search.
        "estimator": written_kind,
        "serializer": f"skops {metadata.version('skops')}",
        "signature": sign_bytes(model_bytes, key) if key else None,
        "signature_algorithm": "HMAC-SHA256" if key else None,
        "key_id": key_id(key) if key else None,
    }
    manifest["format"] = BUNDLE_FORMAT
    manifest.pop("share", None)
    manifest.pop("received", None)
    manifest.pop("sender", None)
    if share is not None:
        from python_scripts.reporting.artifact import training_rows_held

        manifest["share"] = {
            "note": str(share.get("note") or "").strip()[:MAX_SHARE_NOTE],
            "training_rows_in_model": training_rows_held(fitted_objects(store)),
            "files": sorted(n for n in (extra_files or []) if (vis_dir / n).is_file()),
        }
    if store.get("received"):
        manifest["received"] = store["received"]
    # The record is signed after it is complete, so a change to any field of it
    # (seed, data hash, metrics, versions) fails the check on import.
    manifest = json.loads(json.dumps(manifest, default=str))
    # The page of the model card is written from the record before the hashes and the
    # signatures are added, because the hash of the page is one of the hashes.
    from python_scripts.config import stale_outputs

    stale = set(stale_outputs(vis_dir))
    extras = {}
    for name in extra_files or []:
        p = vis_dir / name
        if p.is_file() and name not in stale and name not in (MODEL_NAME, CARD_HTML_NAME, *_UNLISTED_MEMBERS):
            extras[name] = p.read_bytes()
    opening = ""
    if share is not None:
        from python_scripts.reporting import sender_identity

        opening = _opening_html(manifest, (sender_identity.own_identity() or {}).get("code"))
    card_html = render_model_card(manifest, opening).encode("utf-8")
    manifest[MEMBERS_KEY] = {
        MODEL_NAME: manifest["artifact"]["sha256"],
        CARD_HTML_NAME: sha256_bytes(card_html),
        **{name: sha256_bytes(content) for name, content in sorted(extras.items())},
    }
    if share is not None:
        # The sender signature covers the same bytes as the record signature. Another
        # installation can check it, because the key in the file is a public key.
        manifest["sender"] = {
            "algorithm": sender_identity.ALGORITHM,
            "public_key": (sender_identity.own_identity() or {}).get("public_key"),
            "name": sender_identity.clean_name(share.get("sender_name")),
        }
        block = sender_identity.sender_block(record_bytes(manifest), manifest["sender"]["name"])
        if block is None:
            manifest.pop("sender")
        else:
            manifest["sender"] = block
    manifest["artifact"]["record_signature"] = sign_bytes(record_bytes(manifest), key) if key else None
    text = json.dumps(manifest, indent=2, default=str)
    manifest_path.write_text(text, encoding="utf-8")
    (vis_dir / CARD_JSON_NAME).write_text(text, encoding="utf-8")
    (vis_dir / CARD_HTML_NAME).write_bytes(card_html)

    out = vis_dir / BUNDLE_NAME
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(manifest_path, MANIFEST_NAME)
        z.write(vis_dir / CARD_JSON_NAME, CARD_JSON_NAME)
        z.writestr(CARD_HTML_NAME, card_html)
        z.writestr(MODEL_NAME, model_bytes)
        for name, content in extras.items():
            z.writestr(name, content)
    return out


class BundleError(ValueError):
    pass


# The results workbook of a run, as the trainers write it. The export asked for
# "model_results.xlsx" up to version 0.3.0, a name that no run writes, so those
# Model ZIP files have no workbook. The old name stays allowed in a zip.
RESULTS_WORKBOOK_NAME = "model_performance.xlsx"

# Files a bundle may hold. write_bundle adds the run's workbook and plot pages;
# anything outside this set means the zip was not written by DiGiTerra.
ALLOWED_BUNDLE_NAMES = {
    MANIFEST_NAME,
    CARD_JSON_NAME,
    CARD_HTML_NAME,
    MODEL_NAME,
    LEGACY_MODEL_NAME,
    RESULTS_WORKBOOK_NAME,
    "model_results.xlsx",
    "visualizations.pdf",
}
# A manifest is a few kilobytes of JSON; nothing legitimate approaches this.
MAX_MANIFEST_BYTES = 4 << 20


def preflight_bundle(bundle_path):
    """Refuse an oversized or unexpected bundle zip before any member is inflated."""
    from core.helpers import ZipTooLarge, preflight_zip

    if hasattr(bundle_path, "seek"):
        bundle_path.seek(0)
    try:
        preflight_zip(
            bundle_path,
            max_total_bytes=int(MAX_BUNDLE_TOTAL_MB * 1024 * 1024),
            max_member_bytes=int(MAX_BUNDLE_MEMBER_MB * 1024 * 1024),
            max_members=MAX_BUNDLE_MEMBERS,
            allowed_names=ALLOWED_BUNDLE_NAMES,
            label="bundle",
        )
    except ZipTooLarge as e:
        raise BundleError(str(e)) from e
    except zipfile.BadZipFile as e:
        raise BundleError("The file is not a readable zip.") from e


def read_manifest(bundle_path: str | Path) -> dict:
    from core.helpers import ZipTooLarge, read_zip_member_bounded

    preflight_bundle(bundle_path)
    if hasattr(bundle_path, "seek"):
        bundle_path.seek(0)
    with zipfile.ZipFile(bundle_path) as z:
        try:
            raw = read_zip_member_bounded(z, MANIFEST_NAME, MAX_MANIFEST_BYTES, label="bundle")
        except KeyError as e:
            raise BundleError("The zip has no manifest.json file. The zip is not a DiGiTerra bundle.") from e
        except ZipTooLarge as e:
            raise BundleError(str(e)) from e
        try:
            manifest = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise BundleError("manifest.json is not readable JSON; it is not a DiGiTerra bundle.") from e
    fmt = manifest.get("format") if isinstance(manifest, dict) else None
    if fmt not in (BUNDLE_FORMAT, *UNSIGNED_RECORD_FORMATS):
        raise BundleError(f"Unsupported bundle format {fmt!r}; expected {BUNDLE_FORMAT}.")
    return manifest


def _desktop_profile() -> bool:
    """True inside the desktop app. The command-line tools have no request."""
    from flask import has_request_context

    return has_request_context() and os.environ.get("DIGITERRA_PROFILE", "").strip().lower() != "server"


def _other_installation_advice() -> str:
    """What the user can do about a bundle signed by another installation."""
    if _desktop_profile():
        return (
            "Load a bundle that this copy of DiGiTerra exported on this computer. "
            "A bundle from another computer opens only when both computers have the same signing key."
        )
    return "Load a bundle exported by this installation, or by one that shares its DIGITERRA_BUNDLE_KEY."


def _unsigned_record_advice() -> str:
    """The command-line route applies where there is a command line."""
    if _desktop_profile():
        return ""
    return " A trusted file can still be scored from the command line with --trust-unsigned."


def _recorded_inputs(manifest: dict) -> list[dict]:
    """The feature columns of a record. A record from before 0.4 has names only."""
    inputs = manifest.get("inputs")
    if isinstance(inputs, list) and inputs:
        return [i for i in inputs if isinstance(i, dict) and i.get("name") is not None]
    return [{"name": str(n), "kind": "unknown"} for n in (manifest.get("model") or {}).get("features") or []]


def _prediction_file_columns(manifest: dict) -> list[str] | None:
    """The columns of a prediction file when the model has past-value features, else None."""
    from python_scripts.preprocessing.past_values import prediction_file_columns

    config_ = (manifest.get("preprocessing") or {}).get("inference_config") or {}
    features = [str(i.get("name")) for i in _recorded_inputs(manifest)]
    try:
        return prediction_file_columns(config_.get("past_values"), features)
    except (ValueError, TypeError, KeyError):
        # The record of another installation can state anything.
        return None


# model.estimator of a record names these classes while the file has another class:
# the best estimator of a search, or the prediction state of a Birch model.
_REPLACED_AT_EXPORT = ("SearchCV", "Birch")


def recorded_estimator(manifest: dict) -> str | None:
    """The class that the record states for the model in the file, or None when it states none.

    A record from 2026-12-24 on has artifact.estimator. An earlier record has
    model.estimator alone, which names the search or the Birch model in place of
    the class in the file, and no comparison is possible for those two.
    """
    meta = manifest.get("artifact") if isinstance(manifest.get("artifact"), dict) else {}
    model = manifest.get("model") if isinstance(manifest.get("model"), dict) else {}
    if isinstance(meta.get("estimator"), str) and meta["estimator"]:
        return meta["estimator"]
    name = model.get("estimator")
    if not isinstance(name, str) or not name or name.endswith(_REPLACED_AT_EXPORT):
        return None
    return name


# The kinds of the parts of a run record. A part of another kind is the mark of an
# edited record, and code that reads the record would stop at it.
_RECORD_DICTS = (
    "data",
    "model",
    "request",
    "preprocessing",
    "applicability",
    "uncertainty",
    "interval",
    "metrics",
    "baseline",
    "score_ranges",
    "data_checks",
    "environment",
    "artifact",
    "share",
    "members",
    "sender",
)
_RECORD_LISTS = ("inputs", "outputs", "cross_validation")


def finite(value):
    """`value` with None in place of each NaN and infinity, which JSON for a browser cannot state."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(v) for v in value]
    return value


def record_problem(manifest) -> str | None:
    """Why the run record of a file is not in the form that DiGiTerra writes, or None.

    The check runs before the session takes the model, so a record that the page
    code cannot read leaves the session as it was.
    """
    if not isinstance(manifest, dict):
        return "The run record of the file is not a JSON object."
    for names, kind, word in ((_RECORD_DICTS, dict, "an object"), (_RECORD_LISTS, list, "a list")):
        for name in names:
            if manifest.get(name) is not None and not isinstance(manifest[name], kind):
                return f"The part {name} of the run record is not {word}."
    # A record of the first format has no model part.
    for name in ("model", "artifact") if manifest.get("format") == BUNDLE_FORMAT else ("artifact",):
        if not isinstance(manifest.get(name), dict):
            return f"The run record of the file has no part {name}."
    for name in _RECORD_LISTS:
        for row in manifest.get(name) or []:
            if not isinstance(row, dict):
                return f"A row of the part {name} of the run record is not an object."
            for bound in ("min", "max"):
                edge = row.get(bound)
                if edge is not None and (isinstance(edge, bool) or not isinstance(edge, (int, float))):
                    return f"The {bound} of {str(row.get('name'))[:60]!r} in the run record is not a number."
    try:
        render_model_card(manifest)
        model_summary(manifest)
        package_drift(manifest)
    except RecursionError:
        return "The run record of the file is nested too deeply."
    except Exception as e:  # noqa: BLE001 - any stop of the code that reads the record is a refusal
        logger.info("Run record refused: %s: %s", type(e).__name__, e)
        return "A part of the run record of the file is not in the form that DiGiTerra writes."
    return None


def model_summary(manifest: dict, members: dict | None = None) -> dict:
    """What a person who receives a model reads before the model is used. No NaN is in it."""
    return finite(_model_summary(manifest, members))


def _finding_rows(findings, unnamed: str) -> list[dict]:
    """The name and the text of each finding. The record of an earlier version has the code and no name."""
    return [
        {"title": FINDING_TITLES.get(str(f.get("code")), unnamed), "message": str(f.get("message"))}
        for f in findings or []
        if isinstance(f, dict)
    ]


def _model_summary(manifest: dict, members: dict | None = None) -> dict:
    """What a person who receives a model reads before the model is used.

    Every value comes from the run record. The record of a bundle from another
    installation is a statement of whoever wrote the file, and the page says so.
    """
    model = manifest.get("model") or {}
    data = manifest.get("data") or {}
    checks = manifest.get("data_checks") or {}
    env = (manifest.get("environment") or {}).get("packages") or {}
    config_ = (manifest.get("preprocessing") or {}).get("inference_config") or {}
    share = manifest.get("share") if isinstance(manifest.get("share"), dict) else {}
    held = share.get("training_rows_in_model") if isinstance(share.get("training_rows_in_model"), dict) else None
    metrics = manifest.get("metrics") or {}
    return _json_safe(
        {
            "name": model.get("name"),
            "estimator": recorded_estimator(manifest) or model.get("estimator"),
            "problem_type": model.get("problem_type"),
            "targets": model.get("targets") or [],
            "outputs": manifest.get("outputs"),
            "units": str(config_.get("units") or ""),
            "inputs": _recorded_inputs(manifest),
            "file_columns": _prediction_file_columns(manifest),
            "target_transform": (manifest.get("preprocessing") or {}).get("target_transform") or "none",
            "blanks": config_.get("drop_missing"),
            "detection_limit_rule": config_.get("detection_limit_rule"),
            "metrics": [{"label": _METRIC_LABELS.get(k, k), "key": k, "value": v} for k, v in metrics.items()],
            "baseline": manifest.get("baseline"),
            "uncertainty": manifest.get("uncertainty"),
            "training_rows": (manifest.get("applicability") or {}).get("n_train"),
            "file_rows": data.get("rows"),
            "file_name": data.get("filename"),
            "forced": bool(checks.get("forced")),
            "blocking": [str(f.get("message")) for f in checks.get("blocking") or [] if isinstance(f, dict)],
            "warnings": [str(f.get("message")) for f in checks.get("warnings") or [] if isinstance(f, dict)],
            "warning_rows": _finding_rows(checks.get("warnings"), "Warning"),
            "note_rows": _finding_rows(checks.get("notes"), "Note"),
            "created_at": manifest.get("created_at"),
            "digiterra": env.get("digiterra"),
            "note": str(share.get("note") or "")[:MAX_SHARE_NOTE],
            "shared": bool(share),
            "training_rows_in_model": held,
            "files": [n for n in share.get("files") or [] if isinstance(n, str)],
            "package_drift": package_drift(manifest),
            "platform_note": platform_change(manifest),
            "origin": bundle_origin(manifest),
            "key_id": (manifest.get("artifact") or {}).get("key_id"),
            "sender": sender_check(manifest),
            # member_check of the zip, when the caller has the zip.
            "members": members
            if members is not None
            else {"listed": isinstance(manifest.get(MEMBERS_KEY), dict), "problem": None},
        }
    )


OTHER_INSTALLATION = "other"
THIS_INSTALLATION = "this"
# The record names the key of this installation, and the record signature does not verify.
THIS_INSTALLATION_ALTERED = "this_altered"


def _member_hash(z: zipfile.ZipFile, name: str) -> str:
    digest = hashlib.sha256()
    left = int(MAX_BUNDLE_MEMBER_MB * 1024 * 1024)
    with z.open(name) as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            left -= len(chunk)
            if left < 0:
                raise BundleError(f"{name} in the bundle is larger than {MAX_BUNDLE_MEMBER_MB:g} MB.")
            digest.update(chunk)
    return digest.hexdigest()


def member_check(bundle_path, manifest: dict) -> dict:
    """Compare the files in the zip with the hashes in the run record.

    Returns {"listed": bool, "problem": text or None}. `listed` is False for a file
    of an earlier version, whose record has the hash of the model alone. For such a
    file the model is compared, and the other files cannot be compared.

    The comparison shows that the zip agrees with its record. Whether the record
    is unchanged is the question of the two signatures.
    """
    if hasattr(bundle_path, "seek"):
        bundle_path.seek(0)
    listed = manifest.get(MEMBERS_KEY)
    artifact = manifest.get("artifact") if isinstance(manifest.get("artifact"), dict) else {}
    with zipfile.ZipFile(bundle_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        if len(names) != len(set(names)):
            return {"listed": isinstance(listed, dict), "problem": "The zip has two files with one name."}
        if not isinstance(listed, dict):
            expected = artifact.get("sha256")
            if MODEL_NAME in names and expected and _member_hash(z, MODEL_NAME) != expected:
                return {"listed": False, "problem": f"{MODEL_NAME} does not match the hash in the run record."}
            return {"listed": False, "problem": None}
        if listed.get(MODEL_NAME) != artifact.get("sha256"):
            return {"listed": True, "problem": "The run record states two hashes for the model."}
        for name in names:
            if name == MANIFEST_NAME:
                continue
            if name == CARD_JSON_NAME:
                try:
                    same = json.loads(z.read(name)) == manifest
                except (ValueError, UnicodeDecodeError):
                    same = False
                if not same:
                    return {"listed": True, "problem": f"{name} differs from the run record."}
                continue
            if name not in listed:
                return {"listed": True, "problem": f"{name} is not in the list of files of the run record."}
            if _member_hash(z, name) != listed[name]:
                return {"listed": True, "problem": f"{name} does not match the hash in the run record."}
        missing = sorted(set(listed) - set(names))
        if missing:
            return {
                "listed": True,
                "problem": f"{missing[0]} is in the list of files of the run record and not in the zip.",
            }
    return {"listed": True, "problem": None}


def sender_check(manifest: dict) -> dict:
    """The sender check of a record: {"state", "code", "name"} (sender_identity.check)."""
    from python_scripts.reporting import sender_identity

    return sender_identity.check(manifest.get("sender"), record_bytes(manifest))


def bundle_origin(manifest: dict) -> str:
    """Whether this installation wrote the record, by the key id and the record signature.

    A record that names the key of this installation and does not match its
    signature was changed after the export, or names the key falsely.
    """
    key = signing_key(create=False)
    meta = manifest.get("artifact") if isinstance(manifest.get("artifact"), dict) else {}
    theirs = meta.get("key_id")
    if not (key and theirs and theirs == key_id(key)):
        return OTHER_INSTALLATION
    if signature_valid(record_bytes(manifest), meta.get("record_signature"), key):
        return THIS_INSTALLATION
    return THIS_INSTALLATION_ALTERED


def load_shared_bundle(bundle_path: str | Path, *, accept_other: bool = False) -> tuple[dict, dict, str]:
    """Return (manifest, fitted objects, origin) for the web import.

    A bundle of this installation is verified as load_bundle verifies it. With
    accept_other, a bundle that another installation signed is read too: its
    signature cannot be checked here, because the key is a secret of that
    installation. Such a file is read only in the current format, through the type
    allowlist, with the hash of the model file checked and the structure of the
    fitted objects checked. The older pickle format is never read from another
    installation.
    """
    result: dict = {}
    manifest, objects = load_bundle(bundle_path, _accept_other=accept_other, _result=result)
    return manifest, objects, result.get("origin", THIS_INSTALLATION)


def load_bundle(
    bundle_path: str | Path,
    *,
    force: bool = False,
    trust_unsigned: bool = False,
    _accept_other: bool = False,
    _result: dict | None = None,
) -> tuple[dict, dict]:
    """Return (manifest, fitted objects) after checking the signature.

    The artifact is unpickled only when its HMAC-SHA256 signature verifies under
    this installation's key. `force` skips the DIGITERRA_ALLOW_BUNDLE_IMPORT
    deployment switch (command-line tools); `trust_unsigned` skips the signature
    check and exists for the command line only, where the person running it has
    chosen to trust the file.
    """
    if not (force or import_allowed()):
        raise BundleError(
            "Bundle import is disabled on this deployment. Set DIGITERRA_ALLOW_BUNDLE_IMPORT=1 to enable it "
            "where the bundles come from a trusted source."
        )
    from core.helpers import ZipTooLarge, read_zip_member_bounded

    # read_manifest preflights the directory; the streaming read below enforces the
    # same cap on the bytes that actually arrive, since a directory can lie.
    manifest = read_manifest(bundle_path)
    if hasattr(bundle_path, "seek"):
        bundle_path.seek(0)
    with zipfile.ZipFile(bundle_path) as z:
        names = set(z.namelist())
        member = MODEL_NAME if MODEL_NAME in names else LEGACY_MODEL_NAME
        if member not in names:
            raise BundleError(f"The bundle has no {MODEL_NAME}.")
        try:
            model_bytes = read_zip_member_bounded(z, member, int(MAX_BUNDLE_MEMBER_MB * 1024 * 1024), label="bundle")
        except ZipTooLarge as e:
            raise BundleError(str(e)) from e
    artifact_meta = manifest.get("artifact") or {}
    expected = artifact_meta.get("sha256")
    actual = sha256_bytes(model_bytes)
    if expected and expected != actual:
        raise BundleError(f"{member} does not match the hash in the manifest. The bundle was altered.")
    sender = sender_check(manifest)
    if sender["state"] == "invalid":
        raise BundleError(
            "DiGiTerra did not load the model, because the sender signature does not verify. "
            "The run record or the model was changed after the sender wrote the file."
        )
    other = False
    if not trust_unsigned:
        key = signing_key(create=False)
        theirs = artifact_meta.get("key_id") or "none"
        mine = key_id(key) if key else "none"
        if (
            _accept_other
            and (theirs != mine or theirs == "none")
            and member == MODEL_NAME
            and manifest.get("format") == BUNDLE_FORMAT
            and expected
        ):
            # Another installation wrote the file. The person chose to open it.
            other = True
        elif not signature_valid(model_bytes, artifact_meta.get("signature"), key):
            theirs = artifact_meta.get("key_id") or "none"
            mine = key_id(key) if key else "none"
            # The signature is checked here, before artifact_loads reads the member,
            # so a bundle that fails is refused with its artifact still unread. The
            # code-execution warning belongs to the legacy pickle alone: the current
            # format is skops, which builds only the types the allowlist names.
            risk = " Its artifact is a pickle, which runs code when it is read." if member == LEGACY_MODEL_NAME else ""
            if theirs == mine and theirs != "none":
                # The key is this installation's, so the contents changed after the export.
                raise BundleError(
                    f"The model in the bundle does not match its signature. The model was changed after "
                    f"this installation exported the bundle. DiGiTerra refused the bundle before it read "
                    f"the artifact.{risk} Export the bundle again from the trained model."
                )
            raise BundleError(
                "The bundle's signature does not verify under this installation's key "
                f"(bundle key {theirs}, this key {mine}). DiGiTerra refused the bundle before it read "
                f"the artifact.{risk} " + _other_installation_advice()
            )
        fmt = manifest.get("format")
        if other:
            pass
        elif fmt == LEGACY_BUNDLE_FORMAT and member == LEGACY_MODEL_NAME:
            # Format 1 is a pickle, refused below unless DIGITERRA_ALLOW_LEGACY_PICKLE
            # is set; an operator who sets it has chosen to trust those files whole.
            pass
        elif fmt in UNSIGNED_RECORD_FORMATS:
            raise BundleError(
                "The bundle was exported by an earlier DiGiTerra that did not sign the run record, and an edit to "
                "manifest.json could not be detected. Train the model again and export a new bundle."
                + _unsigned_record_advice()
            )
        elif not signature_valid(record_bytes(manifest), artifact_meta.get("record_signature"), key):
            raise BundleError(
                "The bundle's run record (manifest.json) does not match its signature. The record was altered "
                "after export. DiGiTerra refused the bundle before it read the artifact."
            )
    problem = record_problem(manifest)
    if problem:
        raise BundleError(f"{problem} DiGiTerra did not load the model.")
    if other and member == MODEL_NAME:
        # No signature of this file can be checked here. The model is read and asked
        # for predictions in a separate process first, so a fault ends that process.
        from python_scripts.reporting.trial import trial_problem

        problem = trial_problem(model_bytes)
        if problem:
            raise BundleError(problem if "did not load" in problem else f"{problem} DiGiTerra did not load the model.")
    # After the signatures: each file of the zip is compared with the hashes in the record.
    # trust_unsigned is the choice of the operator to trust the file whole.
    checked = {"problem": None} if trust_unsigned else member_check(bundle_path, manifest)
    if checked["problem"]:
        raise BundleError(
            f"{checked['problem']} The zip was changed after the file was written. DiGiTerra did not load the model."
        )
    try:
        objects = artifact_loads(model_bytes) if member == MODEL_NAME else artifact_loads_legacy(model_bytes)
        if member == MODEL_NAME:
            check_structure(objects)
    except ArtifactError as e:
        raise BundleError(str(e)) from e
    stated = recorded_estimator(manifest)
    loaded_kind = type(objects.get("model")).__name__
    if member == MODEL_NAME:
        # Without a class in the record, the comparison below has nothing to compare.
        named = (manifest.get("model") or {}).get("estimator")
        written = (manifest.get("artifact") or {}).get("estimator")
        if not isinstance(named, str) or not named or (other and (not isinstance(written, str) or not written)):
            raise BundleError(
                "DiGiTerra did not load the model, because the run record does not state the class of the model. "
                "Files from an earlier build have no such statement. The sender can share the file again "
                "from the current build."
            )
    run_kind = (manifest.get("model") or {}).get("estimator") if isinstance(manifest.get("model"), dict) else None
    if isinstance(run_kind, str) and run_kind and not run_kind.endswith(_REPLACED_AT_EXPORT) and stated:
        # The model card prints model.estimator, so the two names of the record must agree.
        stated = stated if run_kind == stated else f"{run_kind} and a {stated}"
    if member == MODEL_NAME and stated and stated != loaded_kind:
        raise BundleError(
            f"The run record states a {stated} model, and the model in the file is a {loaded_kind}. "
            "DiGiTerra did not load the model."
        )
    if _result is not None:
        _result["origin"] = OTHER_INSTALLATION if other else THIS_INSTALLATION
        _result["sender"] = sender
    # After the signature checks, which read the record as written.
    return finite(manifest), objects


# ---------------------------------------------------------------------------
# Platform. A tree grown to full depth meets exact ties: two candidate splits with
# the same improvement, or a node whose zero impurity is computed as a rounding
# residue near machine epsilon. scikit-learn's compiled splitter decides these by
# the last bits of the arithmetic, which differ between processor types, so a
# retrained RF, ExtraTrees or Bagging model can differ between an x86_64 and an
# arm64 machine with the same data, seed and package versions. Each machine
# repeats its own result. A fitted model read from a bundle is not retrained and
# is not affected. docs/tree_platform_difference_2026-09-25 holds the evidence.

_MACHINE_ALIASES = {"aarch64": "arm64", "amd64": "x86_64", "x64": "x86_64"}
_SYSTEM_ALIASES = {"macos": "Darwin", "darwin": "Darwin", "linux": "Linux", "windows": "Windows"}
TREE_FAMILY = ("Tree", "Forest", "Bagging", "Boost", "LightGBM")


def _norm_machine(value: str | None) -> str | None:
    if not value:
        return None
    return _MACHINE_ALIASES.get(value.lower(), value.lower())


def platform_record() -> dict[str, str]:
    """The operating system and processor type of this run, and the full platform string."""
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": _norm_machine(platform.machine()) or "",
    }


def _recorded_platform(manifest: dict) -> tuple[str | None, str | None]:
    """System and machine from a manifest; bundles before 2026-09-25 carry only the platform string."""
    env = manifest.get("environment") or {}
    system, machine = env.get("system"), _norm_machine(env.get("machine"))
    text = str(env.get("platform") or "")
    if not system and text:
        system = _SYSTEM_ALIASES.get(text.split("-", 1)[0].lower())
    if not machine and text:
        tokens = text.lower().split("-")
        for t in ("arm64", "aarch64", "x86_64", "amd64"):
            if t in tokens:
                machine = _norm_machine(t)
                break
    return system or None, machine or None


def platform_change(manifest: dict) -> str | None:
    """A sentence naming the recorded and current platform when the system or processor differs, else None."""
    system, machine = _recorded_platform(manifest)
    now = platform_record()
    changed = []
    if system and system != now["system"]:
        changed.append(f"system {system} to {now['system']}")
    if machine and machine != now["machine"]:
        changed.append(f"processor {machine} to {now['machine']}")
    if not changed:
        return None
    estimator = str((manifest.get("model") or {}).get("estimator") or "")
    note = "The bundle was trained on another platform (" + ", ".join(changed) + ")."
    if any(k in estimator for k in TREE_FAMILY):
        note += (
            f" {estimator} is a tree model. Retraining a tree model on another processor type can resolve"
            " tied splits differently, and rerun metrics can differ with the same data, seed, and versions"
            " (docs/tree_platform_difference_2026-09-25). The fitted model in the bundle predicts as recorded."
        )
    else:
        note += " Rerun metrics can differ in the last digits."
    return note


def package_drift(manifest: dict) -> list[str]:
    """Names of tracked packages whose installed version differs from the manifest."""
    recorded = (manifest.get("environment") or {}).get("packages") or {}
    now = package_versions()
    return [k for k, v in recorded.items() if v is not None and now.get(k) != v]

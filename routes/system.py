"""Computer check routes: the launch line and the estimate for one run."""

from flask import Blueprint, jsonify, request

from core.helpers import ensure_user_vis_dir
from core.jobs import job_n_jobs
from core.state import get_session_storage
from python_scripts.system_check import computer_summary, run_estimate

bp = Blueprint("system", __name__)

_SUMMARY = None


def _computer():
    """RAM and cores do not change while the app runs; free disk and free memory
    are read again on each estimate."""
    global _SUMMARY
    try:
        out_dir = ensure_user_vis_dir()
    except Exception:
        out_dir = None
    _SUMMARY = computer_summary(out_dir)
    return _SUMMARY


@bp.route("/system-check")
def system_check():
    # The version goes with the summary, so a bug report from the page can state it.
    from python_scripts.reporting.bundle import package_versions

    return jsonify(dict(_computer(), version=package_versions().get("digiterra")))


def _int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@bp.route("/system-check/run", methods=["POST"])
def system_check_run():
    body = request.get_json(silent=True) or {}
    store = get_session_storage()
    df = store.get("data")
    if df is None:
        return jsonify({"status": "none", "line": ""})
    rows = len(df)
    plan = store.get("last_preprocess_request") or {}
    indicators = plan.get("indicators") or []
    features = len(indicators) if indicators else max(1, df.shape[1] - 1)
    search = (body.get("search") or "").lower() or None
    if search in ("none", "manual"):
        search = None
    estimate = run_estimate(
        rows=rows,
        features=features,
        model=body.get("model") or None,
        mode=(body.get("mode") or "simple").lower(),
        search=search,
        iterations=_int(body.get("iterations")),
        search_folds=_int(body.get("search_folds")),
        cv_folds=_int(body.get("cv_folds")),
        intensity=body.get("intensity") or None,
        trees=_int(body.get("trees")),
        workers=job_n_jobs(),
        computer=_computer(),
    )
    return jsonify(estimate)

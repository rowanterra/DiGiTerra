"""Model training (process) route."""

import logging
import os
import threading
import uuid

from flask import Blueprint, g, jsonify, request

from core import jobs, queue
from core.constants import HTTP_ACCEPTED, HTTP_BAD_REQUEST, HTTP_CONFLICT, HTTP_TOO_MANY_REQUESTS
from core.files import error_text
from core.state import forget_session, get_session_id, get_session_storage
from core.table_change import page_has_an_earlier_table, table_of_another_tab_answer
from python_scripts import config
from python_scripts.app_model_training import run_model_training, validate_training_request
from python_scripts.preprocessing.progress_tracker import (
    STOPPED_MESSAGE,
    get_result,
    get_tracker,
    peek_tracker,
    set_result,
)
from python_scripts.preprocessing.search_workers import end_workers_of

bp = Blueprint("modeling", __name__)
logger = logging.getLogger(__name__)


def _report_unreported_failure(session_id: str, error: BaseException) -> None:
    """Give the page an error when the training function ended without a result.

    The training function reports its own errors. This covers an error raised outside
    that handling, so that the progress stream ends in every case.
    """
    from python_scripts.preprocessing.progress_tracker import get_result, get_tracker, set_result

    try:
        if get_result(session_id) is None:
            text = error_text(error)
            set_result(session_id, {"error": text, "session_id": session_id})
            get_tracker(session_id).fail(text)
    except Exception:  # noqa: BLE001 - the original error is raised again by the caller
        pass


def _run_model_training(session_id: str, data: dict, storage_session_id: str, job_id: str | None = None):
    """Run model training in a background thread.

    A new thread starts with default context variables, so the output scope has to
    be set here or the run would write into the shared base directory.
    """
    config.set_session_scope(storage_session_id)
    try:
        run_model_training(session_id, data, storage_session_id, get_storage=get_session_storage)
        if job_id:
            queue.finish(job_id, queue.DONE)
    except BaseException as e:
        _report_unreported_failure(session_id, e)
        if job_id:
            queue.finish(job_id, queue.FAILED, error_text(e)[:500])
        raise
    finally:
        jobs.release(storage_session_id, session_id)
        # A slot has come free, so the next waiting run can start.
        if queue.queue_enabled():
            _start_next_waiting()


WAITING_RUN_ENDED_MESSAGE = (
    "The table or the settings of this session changed while the run waited, and the run did not start. "
    "Start the run again."
)


def _start_next_waiting() -> None:
    """Take the oldest waiting run, if a slot is free, and start it."""
    claimed = None
    try:
        queue.requeue_lost()
        # A session that has a run in flight cannot start its waiting run. The search goes
        # on to the waiting run of another session, so one session does not hold the others.
        busy: set[str] = set()
        while True:
            claimed = None
            pending = queue.claim(worker=f"pid-{os.getpid()}", skip_sessions=tuple(busy))
            if pending is None:
                return
            claimed = pending
            try:
                jobs.acquire(pending["session_id"], pending["id"])
            except jobs.TableChanging:
                # The table or the settings of the session changed while the run waited.
                # The request of the run names the earlier table, so the run ends with a sentence.
                queue.finish(pending["id"], queue.FAILED, WAITING_RUN_ENDED_MESSAGE)
                get_tracker(pending["id"], pending["session_id"])
                set_result(pending["id"], {"error": WAITING_RUN_ENDED_MESSAGE, "session_id": pending["id"]})
                continue
            except jobs.SlotUnavailable:
                # No slot after all: put it back at the front of the line.
                queue.finish(pending["id"], queue.QUEUED)
                if jobs.active_training(pending["session_id"]) is None:
                    return
                busy.add(pending["session_id"])
                continue
            break
        get_tracker(pending["id"], pending["session_id"])
        threading.Thread(
            target=_run_model_training,
            args=(pending["id"], pending["request"], pending["session_id"], pending["id"]),
            daemon=True,
        ).start()
    except Exception as e:
        logger.warning("A waiting run could not be started: %s", e)
        if claimed is not None:
            queue.finish(claimed["id"], queue.FAILED, error_text(e)[:500])


@bp.route("/process", methods=["POST"])
def process_columns():
    """Start model training with progress tracking. Returns session_id for SSE."""
    if not request.json:
        return jsonify({"error": "No data provided"}), HTTP_BAD_REQUEST
    if page_has_an_earlier_table():
        return table_of_another_tab_answer()
    store = get_session_storage()
    last_preprocess = store.get("last_preprocess_request")
    if not last_preprocess:
        return jsonify({"error": "Run Model Preprocessing before Modeling."}), HTTP_BAD_REQUEST
    req_indicators = request.json.get("indicators")
    req_predictors = request.json.get("predictors")
    if req_indicators != last_preprocess.get("indicators") or req_predictors != last_preprocess.get("predictors"):
        return jsonify(
            {"error": "Selections changed since preprocessing. Re-run Model Preprocessing before Modeling."}
        ), HTTP_BAD_REQUEST

    data = request.json
    # Check the request before a thread exists, so a bad or oversized value costs
    # a parse rather than a training run.
    try:
        validate_training_request(data)
    except ValueError as e:
        return jsonify({"error": str(e)}), HTTP_BAD_REQUEST

    session_id = str(uuid.uuid4())
    storage_session_id = get_session_id()
    jobs.let_an_ended_run_free_its_slot(storage_session_id, lambda run: get_result(run) is not None)
    # One run per session, and a fixed number across the process.
    try:
        jobs.acquire(storage_session_id, session_id)
    except jobs.TableChanging as e:
        # A file of the session is being read. The run is not put in the queue, because
        # the request names the columns of the earlier table.
        return jsonify({"error": e.reason}), HTTP_CONFLICT
    except jobs.SlotUnavailable as e:
        # Where runs wait for each other, a full slot means the run is queued
        # rather than lost. Where they do not, the answer is still no.
        if not queue.queue_enabled():
            return jsonify({"error": e.reason, "stopped_run": e.stopped_run}), HTTP_TOO_MANY_REQUESTS
        try:
            queued = queue.enqueue(session_id, storage_session_id, data)
        except queue.QueueFull as full:
            return jsonify({"error": str(full)}), HTTP_TOO_MANY_REQUESTS
        if jobs.table_is_changing(storage_session_id):
            # A request that changes the table began after the check in acquire.
            queue.cancel(session_id)
            return jsonify({"error": jobs.FILE_BEING_READ_MESSAGE}), HTTP_CONFLICT
        # No request changes the table while a run waits, so the comparison holds until the run starts.
        if page_has_an_earlier_table():
            queue.cancel(session_id)
            return table_of_another_tab_answer()
        get_tracker(session_id, storage_session_id)
        return jsonify(
            {
                "session_id": session_id,
                "status": "queued",
                "position": queued["position"],
                "message": f"{e.reason} This run is waiting. The run starts when a slot is free.",
            }
        ), HTTP_ACCEPTED

    # No request changes the table while this run has the slot, so the comparison holds
    # until the run ends. Before the slot, a file could arrive after the comparison.
    if page_has_an_earlier_table():
        jobs.release(storage_session_id, session_id)
        return table_of_another_tab_answer()

    get_tracker(session_id, storage_session_id)
    try:
        threading.Thread(
            target=_run_model_training,
            args=(session_id, data, storage_session_id),
            daemon=True,
        ).start()
    except Exception:
        jobs.release(storage_session_id, session_id)
        raise
    return jsonify({"session_id": session_id, "status": "processing"}), HTTP_ACCEPTED


def stop_session_run(storage_session_id: str) -> dict:
    """Stop the run in flight for this browser session, if there is one.

    The run's thread ends at its next progress update and writes nothing into the
    session. The session's slot is free at once, so a new run can start.
    """
    # A run that waits in the queue has no thread yet. Without this step the page was
    # told that nothing ran, and the waiting run started later.
    waiting = queue.cancel_waiting(storage_session_id) if queue.queue_enabled() else 0
    answer = _stop_run_in_flight(storage_session_id)
    if waiting:
        answer["stopped"] = True
        answer["waiting_cancelled"] = waiting
    return answer


def _stop_run_in_flight(storage_session_id: str) -> dict:
    run_id = jobs.active_training(storage_session_id)
    if run_id is None:
        return {"stopped": False, "running": False}
    tracker = peek_tracker(run_id)
    if tracker is None or (tracker.owner_session_id and tracker.owner_session_id != storage_session_id):
        return {"stopped": False, "running": False}
    if not tracker.cancel():
        # The run is already writing its results; it ends on its own in a moment.
        return {"stopped": False, "running": True, "session_id": run_id}
    set_result(run_id, {"error": STOPPED_MESSAGE, "cancelled": True, "session_id": run_id})
    end_workers_of(run_id)
    jobs.release_stopped(storage_session_id, run_id)
    logger.info("Run %s stopped at the user's request.", run_id)
    return {"stopped": True, "running": False, "session_id": run_id}


@bp.route("/run-slot")
def run_slot():
    """Whether a new run would find a free training slot. The page asks after a refusal."""
    return jsonify({"free": jobs.a_slot_is_free()})


@bp.route("/stop-run", methods=["POST"])
def stop_run():
    """Stop this session's run. Answers 200 whether or not a run was in flight."""
    return jsonify(stop_session_run(get_session_id()))


@bp.route("/restart-session", methods=["POST"])
def restart_session():
    """Stop the run and start a new session with no data and no model.

    The old session leaves memory. A session folder on disk is kept.
    """
    old = get_session_id()
    answer = stop_session_run(old)
    forget_session(old)
    new_id = uuid.uuid4().hex
    g.session_id = new_id
    g.new_session_id = new_id
    return jsonify({"restarted": True, "stopped": answer["stopped"]})


@bp.route("/run-history", methods=["GET"])
def run_history():
    """The finished runs of this session, oldest first."""
    from python_scripts.reporting.run_history import HISTORY_KEY, page_entries

    return jsonify({"runs": page_entries(get_session_storage().get(HISTORY_KEY))})


@bp.route("/run-history/clear", methods=["POST"])
def clear_run_history():
    """Empty the list of runs of this session and remove its CSV file. The model stays."""
    from core.helpers import ensure_user_vis_dir
    from python_scripts.reporting.run_history import HISTORY_FILE, HISTORY_KEY

    store = get_session_storage()
    store[HISTORY_KEY] = []
    try:
        (ensure_user_vis_dir() / HISTORY_FILE).unlink(missing_ok=True)
    except OSError as e:
        logger.warning("Run history file not removed: %s", e)
    return jsonify({"cleared": True, "runs": []})


@bp.route("/queue/<job_id>")
def queue_status(job_id):
    """Where a waiting run stands, for a page that was told its run is queued."""
    job = queue.get(job_id)
    if job is None:
        return jsonify({"error": "Unknown run."}), HTTP_BAD_REQUEST
    if job["session_id"] != get_session_id():
        return jsonify({"error": "Unknown run."}), HTTP_BAD_REQUEST
    return jsonify(
        {
            "id": job["id"],
            "state": job["state"],
            "position": queue.position(job_id),
            "detail": job.get("detail"),
        }
    )

"""Progress tracking for model training pipeline."""

import threading
import time

STOPPED_MESSAGE = "The run was stopped."

# The stages that fit the model of a hyperparameter search. The learning curve is part of the graphics.
STAGES_THAT_SEARCH = ("model_training", "hyperparameter_search", "cross_validation")
SLOW_SEARCH_SECONDS = 30


class RunCancelled(BaseException):
    """Raised inside a run that the user stopped.

    A BaseException, so that an `except Exception` around a plot or a workbook in
    the pipelines does not swallow the stop.
    """


class ProgressTracker:
    """Thread-safe progress tracker for model training."""

    def __init__(self, session_id: str, owner_session_id: str | None = None):
        self.session_id = session_id
        # The browser session that started the run. The progress route answers
        # only that session, so a leaked training id does not expose another
        # user's live progress or final result.
        self.owner_session_id = owner_session_id
        self.lock = threading.Lock()
        self.stages = {
            "data_preprocessing": {"status": "pending", "progress": 0, "message": "Preparing data..."},
            "outlier_handling": {"status": "pending", "progress": 0, "message": "Not selected"},
            "feature_selection": {"status": "pending", "progress": 0, "message": "Not selected"},
            "hyperparameter_search": {"status": "pending", "progress": 0, "message": "Not selected"},
            "model_training": {"status": "pending", "progress": 0, "message": "Waiting..."},
            "cross_validation": {"status": "pending", "progress": 0, "message": "Not selected"},
            "visualization": {"status": "pending", "progress": 0, "message": "Waiting..."},
        }
        self.overall_progress = 0
        self.current_stage = None
        self.start_time = None
        self.estimated_time_remaining = None
        self.failed = False
        self.error = None
        # Set by cancel(). The run stops at its next progress update and writes nothing
        # into the session. committed is set when the run starts to write its results,
        # after which a stop comes too late.
        self.cancelled = False
        self.committed = False
        # When the stage, its progress, or its message last changed. One long fit sends
        # no update until it returns, and the page shows the time since this moment.
        self.last_change_time = None
        # Progress of the visualization stage when the graphics of the pipeline are done.
        # Below 100 when a learning curve follows them.
        self.graphics_end = 100.0
        # A sentence for a run whose searches can be slow for a reason that a person can change,
        # and the time from which it counts. See note_a_slow_search.
        self.slow_search_note = ""
        self.slow_search_since = 0.0

    def start(self):
        """Mark the start of processing."""
        with self.lock:
            self.start_time = time.time()
            self.overall_progress = 0

    def cancel(self) -> bool:
        """Stop the run. False when the run has already started to write its results."""
        with self.lock:
            if self.committed:
                return False
            self.cancelled = True
            self.failed = True
            self.error = STOPPED_MESSAGE
            self.overall_progress = 100
            self.estimated_time_remaining = 0
            return True

    def checkpoint(self) -> None:
        """Raise RunCancelled in the run's thread when the user stopped the run."""
        if self.cancelled:
            raise RunCancelled(STOPPED_MESSAGE)

    def begin_commit(self) -> None:
        """Mark the point after which the run writes its results; a stopped run ends here."""
        with self.lock:
            if self.cancelled:
                raise RunCancelled(STOPPED_MESSAGE)
            self.committed = True

    def note_a_slow_search(self, sentence: str) -> None:
        """Add a sentence to the messages of the steps that search, from half a minute after this call.

        The search runs also for the comparison model, in the folds of cross-validation and in the
        learning curve, which send no update until they end.
        """
        with self.lock:
            self.slow_search_note = sentence
            self.slow_search_since = time.time()

    def _stages_with_note(self) -> dict:
        stages = {name: dict(entry) for name, entry in self.stages.items()}
        entry = stages.get(self.current_stage)
        if not self.slow_search_note or entry is None or entry["status"] != "running":
            return stages
        searches = self.current_stage in STAGES_THAT_SEARCH or entry["message"].startswith("Learning curve")
        if searches and time.time() - self.slow_search_since >= SLOW_SEARCH_SECONDS:
            entry["message"] += " " + self.slow_search_note
        return stages

    def finish_graphics(self) -> None:
        """State that the graphics of the pipeline are done."""
        if self.graphics_end >= 100:
            self.update_stage("visualization", "completed", 100, "Visualizations generated")
        else:
            self.update_stage("visualization", "running", self.graphics_end, "Waiting for the learning curve...")

    def update_stage(self, stage: str, status: str, progress: float, message: str = None):
        """Update a specific stage's progress."""
        self.checkpoint()
        with self.lock:
            if stage in self.stages:
                entry = self.stages[stage]
                before = (self.current_stage, entry["status"], entry["progress"], entry["message"])
                entry["status"] = status
                entry["progress"] = max(0, min(100, progress))
                if message:
                    entry["message"] = message
                self.current_stage = stage
                if before != (stage, entry["status"], entry["progress"], entry["message"]):
                    self.last_change_time = time.time()
                self._update_overall_progress()

    def set_stage_enabled(self, stage: str, enabled: bool):
        """Mark a stage as enabled or disabled."""
        with self.lock:
            if stage in self.stages:
                if not enabled:
                    self.stages[stage]["status"] = "skipped"
                    self.stages[stage]["progress"] = 100
                    self.stages[stage]["message"] = "Not selected"
                else:
                    self.stages[stage]["status"] = "pending"
                    self.stages[stage]["progress"] = 0
                    # Update message based on stage type when enabling
                    if stage == "cross_validation":
                        self.stages[stage]["message"] = "Waiting..."
                    elif stage == "outlier_handling":
                        self.stages[stage]["message"] = "Waiting..."
                    elif stage == "feature_selection":
                        self.stages[stage]["message"] = "Waiting..."
                    elif stage == "hyperparameter_search":
                        self.stages[stage]["message"] = "Waiting..."

    def _update_overall_progress(self):
        """Calculate overall progress based on enabled stages."""
        enabled_stages = [s for s in self.stages.values() if s["status"] != "skipped"]
        if not enabled_stages:
            self.overall_progress = 100
            return

        total_weight = len(enabled_stages)
        total_progress = sum(s["progress"] for s in enabled_stages)
        self.overall_progress = total_progress / total_weight if total_weight > 0 else 0

        # Estimate time remaining - improved to account for pending stages
        if self.start_time and self.overall_progress > 0:
            elapsed = time.time() - self.start_time
            if self.overall_progress < 100:
                # Count pending stages that haven't started
                pending_stages = [s for s in enabled_stages if s["status"] == "pending"]

                # If there are pending stages, don't estimate time remaining
                # This prevents misleading "1s away" estimates when long operations (like hyperparameter search) are
                # still running
                if pending_stages:
                    # Don't estimate when stages are still pending - it's too unreliable
                    self.estimated_time_remaining = None
                else:
                    # All stages are either completed or running - safe to estimate
                    estimated_total = elapsed / (self.overall_progress / 100)
                    self.estimated_time_remaining = max(0, estimated_total - elapsed)
            else:
                self.estimated_time_remaining = 0
        else:
            self.estimated_time_remaining = None

    def get_progress(self) -> dict:
        """Get current progress state."""
        with self.lock:
            return {
                "session_id": self.session_id,
                "failed": self.failed,
                "cancelled": self.cancelled,
                "error": self.error,
                "overall_progress": round(self.overall_progress, 1),
                "current_stage": self.current_stage,
                "stages": self._stages_with_note(),
                "estimated_time_remaining": self.estimated_time_remaining,
                "elapsed_time": time.time() - self.start_time if self.start_time else 0,
                "seconds_in_step": time.time() - self.last_change_time if self.last_change_time else 0,
            }

    def fail(self, message: str):
        """Mark the run as failed and drive overall progress to the terminal value.

        The progress stream ends only when overall progress reaches the completion
        threshold. A failed run left below the threshold keeps the stream open until the
        one-hour timeout and the error never reaches the client.
        """
        with self.lock:
            if self.cancelled:
                return
            self.failed = True
            self.error = message
            stage = self.current_stage or "model_training"
            if stage in self.stages:
                self.stages[stage]["status"] = "failed"
                self.stages[stage]["message"] = f"Error: {message}"
            self.overall_progress = 100
            self.estimated_time_remaining = 0

    def complete(self):
        """Mark all stages as complete."""
        with self.lock:
            for stage in self.stages:
                if self.stages[stage]["status"] != "skipped":
                    self.stages[stage]["status"] = "completed"
                    self.stages[stage]["progress"] = 100
            self.overall_progress = 100
            self.estimated_time_remaining = 0


class GraphicsProgress:
    """Progress of the visualization stage, from the graphics that are finished.

    parts: (name, weight) for each graphic, in drawing order. A weight is the share of the
    drawing time that the graphic takes in an ordinary run. begin(name) states that every
    earlier part is finished or was not needed. within(done, total) counts the steps of the
    current part. The value rises with finished work alone; no clock changes it.

    Each update can end a stopped run. The PDF file is closed first, because Windows does
    not remove an open file. The figures are closed by drawing() of plot_style.
    """

    def __init__(self, tracker, parts, pdf_pages=None, start: float = 0.0, end: float = 100.0):
        self._tracker = tracker
        self._parts = list(parts)
        self._names = [name for name, _weight in self._parts]
        self._total = sum(weight for _name, weight in self._parts) or 1
        self._pdf_pages = pdf_pages
        self._start = start
        self._end = end
        self._current = 0

    def begin(self, name: str) -> None:
        self._current = self._names.index(name)
        self._report(0.0, "")

    def within(self, done: int, total: int, unit: str = "") -> None:
        if total > 0:
            self._report(min(1.0, done / total), f": {unit} {done} of {total}" if unit else "")

    def _report(self, share: float, detail: str) -> None:
        if self._tracker is None:
            return
        name, weight = self._parts[self._current]
        before = sum(w for _n, w in self._parts[: self._current])
        value = self._start + (self._end - self._start) * (before + weight * share) / self._total
        try:
            self._tracker.update_stage("visualization", "running", round(value, 1), f"{name}{detail}")
        except RunCancelled:
            if self._pdf_pages is not None:
                getattr(self._pdf_pages, "close_file", self._pdf_pages.close)()
            raise


# Global progress trackers (session_id -> ProgressTracker)
_progress_trackers: dict[str, ProgressTracker] = {}
_tracker_lock = threading.Lock()

# Global results storage (session_id -> result dict)
_results: dict[str, dict] = {}
_results_lock = threading.Lock()


# A run that is never polled would otherwise keep its tracker and result forever.
MAX_TRACKED_SESSIONS = 256


def get_tracker(session_id: str, owner_session_id: str | None = None) -> ProgressTracker:
    """Get or create a progress tracker for a session."""
    with _tracker_lock:
        if session_id not in _progress_trackers:
            while len(_progress_trackers) >= MAX_TRACKED_SESSIONS:
                oldest = next(iter(_progress_trackers))
                del _progress_trackers[oldest]
                with _results_lock:
                    _results.pop(oldest, None)
            _progress_trackers[session_id] = ProgressTracker(session_id, owner_session_id=owner_session_id)
        elif owner_session_id and _progress_trackers[session_id].owner_session_id is None:
            _progress_trackers[session_id].owner_session_id = owner_session_id
        return _progress_trackers[session_id]


def peek_tracker(session_id: str) -> ProgressTracker | None:
    """Return an existing tracker, or None. Never creates one.

    The progress endpoint takes a session id from the URL. Creating a tracker on
    demand there lets any request open a stream that runs until its timeout, which
    on a single-worker server blocks every other request.
    """
    with _tracker_lock:
        return _progress_trackers.get(session_id)


def remove_tracker(session_id: str):
    """Remove a progress tracker and its result (cleanup)."""
    with _tracker_lock:
        if session_id in _progress_trackers:
            del _progress_trackers[session_id]
    with _results_lock:
        if session_id in _results:
            del _results[session_id]


# How long a delivered result stays. A page whose connection dropped with the last message
# connects again within this time and gets the result.
KEEP_DELIVERED_RESULT_SECONDS = 120


def remove_tracker_later(session_id: str) -> None:
    """Remove a tracker and its result some time after the result was sent to the page."""
    timer = threading.Timer(KEEP_DELIVERED_RESULT_SECONDS, remove_tracker, args=(session_id,))
    timer.daemon = True
    timer.start()


def active_owner_sessions() -> set:
    """Browser sessions with a run that has not finished or failed.

    The output sweep asks for this so a job longer than the stale-session age
    does not have its directory removed underneath it.
    """
    with _tracker_lock:
        trackers = list(_progress_trackers.values())
    active = set()
    for t in trackers:
        if t.owner_session_id and not t.failed and t.overall_progress < 100:
            active.add(str(t.owner_session_id))
    return active


def set_result(session_id: str, result: dict):
    """Store the final result for a session."""
    with _results_lock:
        _results[session_id] = result


def get_result(session_id: str) -> dict | None:
    """Get the final result for a session."""
    with _results_lock:
        return _results.get(session_id)

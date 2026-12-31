"""The worker processes of a hyperparameter search end with the run that the user stopped.

A search fits its settings in worker processes of joblib. The run's thread waits for them, so a
stopped run went on with every fit that was left. All runs shared the workers, and the next search
waited behind those fits, which for an SVM without a scaler can be hours (2026-12-28).

Each run has workers of its own here, and Stop ends them. The workers of a finished run stay for
the next run, since their start takes a few seconds, and they end by themselves when idle.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextvars import ContextVar

from joblib import register_parallel_backend
from joblib.parallel import LokyBackend

from python_scripts.preprocessing.progress_tracker import STOPPED_MESSAGE, RunCancelled

logger = logging.getLogger(__name__)

IDLE_WORKER_SECONDS = 300


class _Run:
    """A run, the function that answers True once the user stopped it, and its workers."""

    def __init__(self, is_stopped: Callable[[], bool]):
        self.is_stopped = is_stopped
        self.workers = None


_lock = threading.Lock()
_runs: dict[str, _Run] = {}
_idle: list = []
# Set when the application closes, which ends every run.
_closing = threading.Event()
_RUN: ContextVar[_Run | None] = ContextVar("digiterra_run_of_the_thread", default=None)


def run_starts(run_id: str, is_stopped: Callable[[], bool]) -> None:
    """Name the run of this thread, and the function that answers True once the user stopped it."""
    run = _Run(is_stopped)
    _RUN.set(run)
    with _lock:
        _runs[run_id] = run


def run_ends(run_id: str) -> None:
    """Keep the workers of a finished run for the next one, and end those of a stopped run."""
    _RUN.set(None)
    with _lock:
        run = _runs.pop(run_id, None)
        if run is None or run.workers is None:
            return
        workers, run.workers = run.workers, None
        if not run.is_stopped() and not _closing.is_set() and not _idle and _usable(workers):
            _idle.append(workers)
            return
    _end(workers)


def end_workers_of(run_id: str) -> None:
    """End the worker processes of a run that the user stopped. Its search then raises an error."""
    with _lock:
        run = _runs.get(run_id)
        workers = run.workers if run is not None else None
    if workers is not None:
        _end(workers)


def close() -> None:
    """End all workers as the application closes. Python waits for their fits otherwise, which can take hours."""
    _closing.set()
    with _lock:
        every = [run.workers for run in _runs.values() if run.workers is not None] + _idle
        _idle.clear()
    for workers in every:
        _end(workers)


def raise_if_stopped() -> None:
    """Raise RunCancelled in the thread of a run that the user stopped."""
    run = _RUN.get()
    if run is not None and (_closing.is_set() or run.is_stopped()):
        raise RunCancelled(STOPPED_MESSAGE)


def _usable(workers) -> bool:
    return not (workers._flags.broken or workers._flags.shutdown)


def _end(workers) -> None:
    try:
        workers.terminate(kill_workers=True)
    except Exception as error:
        logger.warning("The worker processes of a search could not be ended: %s", error)


# joblib gives its process backends a start method of multiprocessing, which loky does not use. On Linux
# it is "fork", and each worker was then a copy of the server with its table, its port and its locks.
_NOT_FOR_LOKY = ("context", "idle_worker_timeout")


def _new_workers(count: int, env: dict, temp_folder=None, **options):
    """Workers as joblib makes them, without the one instance that joblib shares."""
    from joblib._memmapping_reducer import TemporaryResourcesManager, get_memmapping_reducers
    from joblib.executor import MemmappingExecutor
    from joblib.externals.loky.process_executor import ProcessPoolExecutor

    class Workers(MemmappingExecutor):
        def submit(self, task, *args, **kwargs):
            # The method of joblib gives a task to its shared workers when these have ended.
            with self._submit_resize_lock:
                return ProcessPoolExecutor.submit(self, task, *args, **kwargs)

    folder = TemporaryResourcesManager(temp_folder)
    to_worker, from_worker = get_memmapping_reducers(
        unlink_on_gc_collect=True, temp_folder_resolver=folder.resolve_temp_folder_name, **options
    )
    workers = Workers(
        threading.RLock(),
        max_workers=count,
        timeout=IDLE_WORKER_SECONDS,
        job_reducers=to_worker,
        result_reducers=from_worker,
        env=env,
    )
    workers._temp_folder_manager = folder
    return workers


def _workers_of(run: _Run, count: int, env: dict, options: dict):
    unfit = []
    with _lock:
        # Under the lock, so that a stop at this moment finds the workers or is found here.
        raise_if_stopped()
        workers = run.workers
        if workers is None and _idle:
            workers = _idle.pop()
        if workers is None or not _usable(workers) or workers._max_workers != count:
            if workers is not None:
                unfit.append(workers)
            workers = _new_workers(count, env, **options)
        run.workers = workers
    for old in unfit:
        _end(old)
    return workers


class WorkersOfTheRun(LokyBackend):
    """The process workers of joblib, one group for each run. A stopped run gets no further work.

    A Bayesian search asks for the workers once for each of its steps.
    """

    def configure(self, n_jobs=1, parallel=None, prefer=None, require=None, **options):
        raise_if_stopped()
        run, count = _RUN.get(), self.effective_n_jobs(n_jobs)
        if run is not None and count > 1:
            try:
                # The settings for the workers come from joblib, whose inner parts can change with a version.
                mine = {k: v for k, v in {**self.backend_kwargs, **options}.items() if k not in _NOT_FOR_LOKY}
                workers = _workers_of(run, count, self._prepare_worker_env(n_jobs=count), mine)
                workers._temp_folder_manager.register_new_context(parallel._id)
            except Exception as error:
                logger.warning("The run uses the shared worker processes of joblib: %s", error)
            else:
                self._workers, self.parallel = workers, parallel
                return count
        return super().configure(n_jobs=n_jobs, parallel=parallel, prefer=prefer, require=require, **options)


register_parallel_backend("loky", WorkersOfTheRun)


class ScoreUnlessStopped:
    """A score for a search in one process, which ends a stopped run after the fit in progress.

    The built application has no worker processes, and its search went on to the last fit.
    """

    def __init__(self, scoring):
        self.scoring = scoring

    def __call__(self, estimator, X, y=None):
        from sklearn.metrics import check_scoring

        raise_if_stopped()
        return check_scoring(estimator, scoring=self.scoring)(estimator, X, y)

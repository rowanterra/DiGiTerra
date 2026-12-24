"""Trial prediction of a model file from another installation, in a separate process.

The index check of `artifact.check_structure` is a list of known cases. A malformed
array that the list does not name can end the process inside compiled prediction
code. The trial reads the model and asks each fitted object for predictions on test
rows in a child process. A fault then ends the child, and the application refuses
the file.

The trial reaches the faults that its rows reach. A fault that only other rows
reach is not found.
"""

from __future__ import annotations

import os

TRIAL_ROWS = 64
MAX_TRIAL_CELLS = 4_000_000
TRIAL_TIMEOUT_S = float(os.environ.get("DIGITERRA_TRIAL_TIMEOUT_SECONDS", "120") or 120)
_METHODS = ("transform", "predict", "predict_proba", "decision_function", "score_samples")


_MEMORY_PROBLEM = "A trial prediction with the model asked for more memory than the computer has."


def trial_enabled() -> bool:
    return os.environ.get("DIGITERRA_TRIAL_PREDICTION", "1").strip().lower() not in {"0", "false", "no", "off"}


def _estimators(objects) -> list:
    """Each object under `objects` that states a feature count and has a prediction method."""
    import numpy as np

    found, seen, stack = [], set(), [objects]
    while stack and len(seen) < 200_000:
        obj = stack.pop()
        if obj is None or isinstance(obj, (str, bytes, int, float, bool, complex, np.generic)) or id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                stack.extend(obj.ravel().tolist())
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend(obj)
        else:
            attributes = getattr(obj, "__dict__", None)
            if isinstance(attributes, dict):
                width = attributes.get("n_features_in_")
                if isinstance(width, (int, np.integer)) and not isinstance(width, bool):
                    found.append(obj)
                stack.extend(attributes.values())
    return found


def _rows(width: int):
    import numpy as np

    rng = np.random.default_rng(0)
    return np.vstack(
        [
            rng.normal(size=(TRIAL_ROWS, width)),
            rng.normal(size=(TRIAL_ROWS, width)) * 1e3,
            np.zeros((TRIAL_ROWS, width)),
            rng.integers(0, 6, size=(TRIAL_ROWS, width)).astype(float),
        ]
    )


def trial_prediction(model_bytes: bytes) -> dict:
    """Read the model and call each prediction method. Runs in the child process.

    Returns {"problem": text or None, "calls": count}. A refusal by a check or by the
    Python code of a method is an answer. A fault in compiled code ends the process,
    and the parent reads that as the result.
    """
    import warnings

    from python_scripts.reporting import artifact

    warnings.filterwarnings("ignore")
    try:
        objects = artifact.loads(model_bytes)
        artifact.check_structure(objects)
    except artifact.ArtifactError as e:
        return {"problem": str(e), "calls": 0}
    except MemoryError:
        return {"problem": _MEMORY_PROBLEM, "calls": 0}
    calls = 0
    for estimator in _estimators(objects):
        width = int(estimator.n_features_in_)
        if width < 1 or width * TRIAL_ROWS * 4 > MAX_TRIAL_CELLS:
            continue
        table = _rows(width)
        for name in _METHODS:
            method = getattr(estimator, name, None)
            if not callable(method):
                continue
            try:
                method(table)
            except MemoryError:
                # The app would ask the same model for one row and take what memory it can get.
                return {"problem": _MEMORY_PROBLEM, "calls": calls}
            except Exception:  # noqa: BLE001, S112 - a Python error is a refusal by the method, not a fault
                continue
            calls += 1
    return {"problem": None, "calls": calls}


def trial_problem(model_bytes: bytes) -> str | None:
    """Run the trial in a child process. Returns the reason to refuse the file, or None."""
    from core.worker import WorkerError, WorkerMemoryExceeded, WorkerTimeout, run_isolated

    if not trial_enabled():
        return None
    try:
        result = run_isolated(trial_prediction, model_bytes, memory_mb=0, timeout_s=TRIAL_TIMEOUT_S)
    except WorkerTimeout:
        return f"A trial prediction with the model ran past {TRIAL_TIMEOUT_S:.0f} seconds."
    except WorkerMemoryExceeded:
        return _MEMORY_PROBLEM
    except WorkerError:
        return "A trial prediction with the model ended the test process."
    return result.get("problem")

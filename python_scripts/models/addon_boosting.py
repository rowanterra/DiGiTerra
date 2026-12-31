"""LightGBM and CatBoost models of the boosting add-on (requirements/boost.txt).

LightGBM or CatBoost trains the trees. The estimator then copies the trees into
number arrays, checks that predictions computed from the arrays equal the predictions
of the library on the training rows, and keeps only the arrays. Predictions are computed from the arrays
with NumPy. The library runs in a worker process (addon_fit_worker.py) and is not
imported into the DiGiTerra process.

Reason: a model file can come from another person. A file in the format of LightGBM
or CatBoost is read by compiled code of that library, and LightGBM through 4.7.0
writes outside its memory for a crafted text model (advisory GHSA-fhjh-xqqj-cjf5,
no fixed version on 2026-12-23). A model file of DiGiTerra contains the arrays below
and one DiGiTerra type name, never passes through the model reader of either
library, and opens on an installation that has neither library. An index outside
its array produces an error message from `tree_arrays_problem`, not a crash.

Limits: numeric features only, one target column, trees of the default kind of each
library (LightGBM without linear leaves, CatBoost symmetric trees).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_array, check_is_fitted

from python_scripts.models.addon_fit_worker import OWNER_FILE, remove_fit_folder

logger = logging.getLogger(__name__)

INSTALL_COMMAND = "pip install -r requirements/boost.txt"

# Largest difference allowed between the predictions of the arrays and the predictions
# of the library on the training rows, as a part of 1 + the largest raw prediction.
AGREEMENT_TOLERANCE = 1e-9
# Objectives whose prediction is the sum of the leaf values with no link function.
LIGHTGBM_OBJECTIVES = ("regression", "regression_l1", "huber")

_MISSING_NONE, _MISSING_ZERO, _MISSING_NAN = 0, 1, 2
_LIGHTGBM_ZERO = 1e-35
_CATBOOST_MAX_DEPTH = 16


class AddonNotInstalled(ImportError):
    """The library of a boosting add-on model is not installed or does not load."""


def library_installed(name: str) -> bool:
    """True when the package is present. The package is not imported."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "addon_fit_worker.py")


# The run's thread sets a function here that answers True once the user stopped the run.
# A fit inside a joblib worker process has no such function and ends as any other fit does.
_STOP_CHECK: ContextVar = ContextVar("addon_fit_stop_check", default=None)
_POLL_SECONDS = 0.1


class AddonWorkerLost(RuntimeError):
    """The worker process ended without a result, or did not load its library in time."""


def _start_limit_seconds() -> float:
    """Seconds the worker has to load NumPy and its library (300 unless the environment sets it)."""
    try:
        return max(1.0, float(os.environ.get("DIGITERRA_ADDON_START_SECONDS", "") or 300))
    except ValueError:
        return 300.0


def set_stop_check(check) -> None:
    """Name the function that answers True when the run of this thread was stopped."""
    _STOP_CHECK.set(check)


def _worker_python() -> tuple[str, dict | None]:
    """The Python program of the worker, and its environment variables or None for those of this process.

    In a virtual environment on Windows, sys.executable is a launcher that starts the real
    Python as a second process. Ending the launcher left the second process at work, with a
    file of the job folder open. The real Python is started here, with the variable that
    names the virtual environment, as the multiprocessing module does.
    """
    real = getattr(sys, "_base_executable", None)
    if os.name != "nt" or not real or os.path.normcase(real) == os.path.normcase(sys.executable):
        return sys.executable, None
    return real, dict(os.environ, __PYVENV_LAUNCHER__=sys.executable)


def _start_worker(folder: str):
    """Run the fit worker on a job folder and return its exit code and error text.

    The worker gets the id of this process and ends when this process ends for any
    reason, so the worker does not outlast DiGiTerra. A stopped
    run ends the worker here, which frees the core and the training slot at once.
    """
    stopped = _STOP_CHECK.get()
    log_path = os.path.join(folder, "stderr.txt")
    python, environment = _worker_python()
    with open(log_path, "w", encoding="utf-8") as log:
        process = subprocess.Popen(  # noqa: S603 - the command is this Python and a file of this package
            [python, _WORKER, folder, "--parent", str(os.getpid())],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=log,
            # No console window when DiGiTerra itself runs without a console on Windows.
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        began = time.monotonic()
        started_path, loaded = os.path.join(folder, "started.txt"), False
        try:
            while process.poll() is None:
                loaded = loaded or os.path.exists(started_path)
                if not loaded and time.monotonic() - began > _start_limit_seconds():
                    raise AddonWorkerLost(
                        f"The fit worker did not load its library within {int(_start_limit_seconds())} seconds "
                        "and was ended. DiGiTerra itself is still running. A fit has no time limit, and this "
                        "limit applies only to the start of the worker. The environment variable "
                        "DIGITERRA_ADDON_START_SECONDS sets another limit."
                    )
                if stopped is not None and stopped():
                    from python_scripts.preprocessing.progress_tracker import STOPPED_MESSAGE, RunCancelled

                    raise RunCancelled(STOPPED_MESSAGE)
                time.sleep(_POLL_SECONDS)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
    with open(log_path, encoding="utf-8", errors="replace") as log:
        return SimpleNamespace(returncode=process.returncode, stderr=log.read())


FIT_FOLDER_PREFIX = "digiterra_addon_fit_"
# A folder with no readable owner is removed by its age.
_ABANDONED_FIT_SECONDS = 7 * 24 * 3600


def remove_abandoned_fit_folders(temporary: str | None = None, now: float | None = None) -> int:
    """Remove the fit folders of copies of DiGiTerra that have ended. Returns the number removed.

    The worker removes its folder when DiGiTerra ends. Windows does not delete a file that
    a process has open, so a folder with the error file of the worker stayed there.
    """
    from python_scripts.config import _process_is_running

    removed = 0
    for folder in Path(temporary or tempfile.gettempdir()).glob(FIT_FOLDER_PREFIX + "*"):
        try:
            if folder.is_symlink() or not folder.is_dir():
                continue
            try:
                abandoned = not _process_is_running(int((folder / OWNER_FILE).read_text(encoding="utf-8")))
            except (OSError, ValueError, OverflowError):
                age = (time.time() if now is None else now) - folder.stat().st_mtime
                abandoned = age > _ABANDONED_FIT_SECONDS
            if abandoned:
                removed += remove_fit_folder(str(folder), seconds=0)
        except OSError:
            continue
    return removed


def _fit_in_worker(kind: str, label: str, job: dict, X, y, sample_weight=None, check=None) -> tuple[dict, dict]:
    """Fit with LightGBM or CatBoost in a process of its own and return the export and the arrays.

    The library is not imported into this process. On macOS, LightGBM, scikit-learn and
    PyTorch each load an OpenMP library, and a LightGBM fit in a process that had run a
    network ended the process (python_scripts/models/addon_fit_worker.py has the record).
    """
    if not library_installed(kind):
        raise AddonNotInstalled(
            f"{label} is not installed. Install the boosting add-on from the project folder: {INSTALL_COMMAND}"
        )
    folder = tempfile.mkdtemp(prefix=FIT_FOLDER_PREFIX)
    try:
        with open(os.path.join(folder, OWNER_FILE), "w", encoding="utf-8") as f:
            f.write(str(os.getpid()))
        arrays = {"X": np.asarray(X, dtype=np.float64), "y": np.asarray(y)}
        if sample_weight is not None:
            arrays["weight"] = np.asarray(sample_weight, dtype=np.float64)
        if check is not None:
            arrays["check"] = np.asarray(check, dtype=np.float64)
        np.savez(os.path.join(folder, "data.npz"), **arrays)
        with open(os.path.join(folder, "job.json"), "w", encoding="utf-8") as f:
            json.dump(dict(job, kind=kind), f)
        result_path = os.path.join(folder, "out.json")
        # A worker that was ended from outside leaves no result. One more start
        # separates that case from a fit that ends the worker every time.
        for _attempt in range(2):
            done = _start_worker(folder)
            if os.path.exists(result_path):
                break
            logger.warning("The %s fit worker ended without a result (exit code %s).", label, done.returncode)
        if not os.path.exists(result_path):
            tail = (done.stderr or "").strip().splitlines()[-3:]
            raise AddonWorkerLost(
                f"The {label} fit ended without a result (exit code {done.returncode}), also on a second start. "
                f"DiGiTerra itself is still running. {' '.join(tail)}".strip()
            )
        with open(result_path, encoding="utf-8") as f:
            out = json.load(f)
        if "error" in out:
            if out.get("error_kind") == "missing":
                raise AddonNotInstalled(
                    f"{label} is not installed. Install the boosting add-on from the project folder: {INSTALL_COMMAND}"
                )
            if out.get("error_kind") == "load":
                raise AddonNotInstalled(
                    f"{label} is installed and did not load: {out['error']}. On macOS, LightGBM needs the OpenMP "
                    "library (brew install libomp). On Windows, LightGBM needs the Microsoft Visual C++ "
                    "Redistributable."
                )
            raise ValueError(out["error"])
        with np.load(os.path.join(folder, "out.npz"), allow_pickle=False) as data:
            returned = {name: data[name] for name in data.files}
    finally:
        if not remove_fit_folder(folder):
            logger.info("The folder of a fit is still in use. The next start of DiGiTerra removes it: %s", folder)
    return out, returned


def addon_status() -> dict:
    """Presence and version of each library, for the page and the system check."""
    from importlib import metadata

    out = {}
    for name, label in (("lightgbm", "LightGBM"), ("catboost", "CatBoost")):
        installed = library_installed(name)
        version = None
        if installed:
            try:
                version = metadata.version(name)
            except metadata.PackageNotFoundError:
                version = None
        out[name] = {"label": label, "installed": installed, "version": version}
    return out


# ---------------------------------------------------------------------------
# Trees as arrays


def _lightgbm_arrays(model_text: str) -> tuple[dict, dict]:
    """Read the text that LightGBM writes for its own trained model into arrays.

    The text is the output of the library in this process, not a file from outside.
    """
    header: dict[str, str] = {}
    trees: list[dict[str, str]] = []
    current = header
    for line in model_text.splitlines():
        line = line.strip()
        if line == "end of trees":
            break
        if line.startswith("Tree="):
            current = {}
            trees.append(current)
            continue
        if "=" in line:
            key, value = line.split("=", 1)
            current[key] = value
    features, thresholds, lefts, rights, default_left, missing = [], [], [], [], [], []
    leaf_values, node_start, leaf_start = [], [0], [0]
    for tree in trees:
        if int(tree.get("is_linear", "0")) != 0:
            raise ValueError("LightGBM trees with linear leaves are not supported.")
        if int(tree.get("num_cat", "0")) != 0:
            raise ValueError("LightGBM trees with categorical splits are not supported.")
        n_leaves = int(tree["num_leaves"])
        leaves = np.array(tree["leaf_value"].split(), dtype=np.float64)
        if len(leaves) != n_leaves:
            raise ValueError("The LightGBM model text has a tree whose leaf count differs from its leaf values.")
        leaf_values.append(leaves)
        leaf_start.append(leaf_start[-1] + n_leaves)
        if n_leaves > 1:
            decision = np.array(tree["decision_type"].split(), dtype=np.int64)
            features.append(np.array(tree["split_feature"].split(), dtype=np.int32))
            thresholds.append(np.array(tree["threshold"].split(), dtype=np.float64))
            lefts.append(np.array(tree["left_child"].split(), dtype=np.int32))
            rights.append(np.array(tree["right_child"].split(), dtype=np.int32))
            default_left.append((decision & 2) != 0)
            missing.append(((decision >> 2) & 3).astype(np.int8))
        node_start.append(node_start[-1] + max(n_leaves - 1, 0))

    def joined(parts, dtype):
        return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype=dtype)

    arrays = {
        "node_start": np.array(node_start, dtype=np.int64),
        "leaf_start": np.array(leaf_start, dtype=np.int64),
        "feature": joined(features, np.int32),
        "threshold": joined(thresholds, np.float64),
        "left": joined(lefts, np.int32),
        "right": joined(rights, np.int32),
        "default_left": joined(default_left, np.bool_),
        "missing": joined(missing, np.int8),
        "leaf_value": joined(leaf_values, np.float64),
    }
    return arrays, header


def _catboost_arrays(exported_text: str) -> tuple[dict, dict]:
    """Read the JSON export that CatBoost wrote for its own trained model into arrays."""
    exported = json.loads(exported_text)
    if "oblivious_trees" not in exported:
        raise ValueError("Only CatBoost models with symmetric trees are supported.")
    info = exported.get("features_info", {})
    if info.get("categorical_features") or info.get("text_features") or info.get("embedding_features"):
        raise ValueError("CatBoost models with categorical, text, or embedding features are not supported.")
    floats = info.get("float_features", [])
    width = 1 + max((int(f["flat_feature_index"]) for f in floats), default=-1)
    nan_true = np.zeros(width, dtype=np.bool_)
    position = {}
    for f in floats:
        position[int(f["feature_index"])] = int(f["flat_feature_index"])
        nan_true[int(f["flat_feature_index"])] = f.get("nan_value_treatment") == "AsTrue"
    scale, bias = exported["scale_and_bias"]
    bias = np.atleast_1d(np.array(bias, dtype=np.float64))
    n_outputs = len(bias)
    features, borders, leaf_values, split_start, leaf_start = [], [], [], [0], [0]
    for tree in exported["oblivious_trees"]:
        splits = tree.get("splits", [])
        for split in splits:
            if split.get("split_type") != "FloatFeature":
                raise ValueError("CatBoost splits on other than numeric features are not supported.")
            features.append(position[int(split["float_feature_index"])])
            borders.append(float(split["border"]))
        values = np.array(tree["leaf_values"], dtype=np.float64).reshape(-1, n_outputs)
        if values.shape[0] != 2 ** len(splits):
            raise ValueError("The CatBoost export has a tree whose leaf count does not match its depth.")
        leaf_values.append(values)
        split_start.append(split_start[-1] + len(splits))
        leaf_start.append(leaf_start[-1] + values.shape[0])
    arrays = {
        "split_start": np.array(split_start, dtype=np.int64),
        "leaf_start": np.array(leaf_start, dtype=np.int64),
        "feature": np.array(features, dtype=np.int32),
        "border": np.array(borders, dtype=np.float32),
        "nan_true": nan_true,
        "leaf_value": np.concatenate(leaf_values) if leaf_values else np.zeros((0, n_outputs)),
        "scale": np.array([float(scale)], dtype=np.float64),
        "bias": bias,
    }
    return arrays, exported.get("model_info", {})


_LIGHTGBM_FIELDS = (
    "node_start",
    "leaf_start",
    "feature",
    "threshold",
    "left",
    "right",
    "default_left",
    "missing",
    "leaf_value",
)
_CATBOOST_FIELDS = ("split_start", "leaf_start", "feature", "border", "nan_true", "leaf_value", "scale", "bias")


def _offsets_problem(offsets, total: int) -> bool:
    return (
        offsets.ndim != 1
        or len(offsets) < 1
        or int(offsets[0]) != 0
        or int(offsets[-1]) != total
        or bool(np.any(np.diff(offsets) < 0))
    )


def tree_arrays_problem(kind: str, trees, n_features: int, n_outputs: int) -> str | None:
    """Describe the first fault in the tree arrays of a model, or return None.

    The file of a model from another person can contain any numbers. The checks here
    make every index of the prediction code point inside its array, make every path
    through a tree end, and refuse values that are not finite.
    """
    fields = _LIGHTGBM_FIELDS if kind == "lightgbm" else _CATBOOST_FIELDS if kind == "catboost" else None
    if fields is None:
        return "a boosting model of an unknown kind"
    if not isinstance(trees, dict) or set(trees) != set(fields):
        return "a boosting model without its tree arrays"
    for name in fields:
        value = trees[name]
        if not isinstance(value, np.ndarray) or value.dtype.kind not in "biuf":
            return "a boosting model whose tree arrays are not number arrays"
    if n_features < 1 or n_outputs < 1:
        return "a boosting model without features or outputs"
    leaf_start = trees["leaf_start"].astype(np.int64)
    if kind == "lightgbm":
        node_start = trees["node_start"].astype(np.int64)
        n_nodes = len(trees["feature"])
        per_node = ("threshold", "left", "right", "default_left", "missing")
        if any(trees[name].ndim != 1 or len(trees[name]) != n_nodes for name in per_node):
            return "a boosting model whose node arrays differ in length"
        if trees["leaf_value"].ndim != 1 or trees["feature"].ndim != 1:
            return "a boosting model whose tree arrays have the wrong shape"
        if _offsets_problem(node_start, n_nodes) or _offsets_problem(leaf_start, len(trees["leaf_value"])):
            return "a boosting model whose tree offsets do not match its arrays"
        if len(node_start) != len(leaf_start) or len(node_start) < 2:
            return "a boosting model without trees"
        if (len(node_start) - 1) % n_outputs != 0:
            return "a boosting model whose tree count does not match its outputs"
        nodes_of_tree = np.diff(node_start)
        leaves_of_tree = np.diff(leaf_start)
        if np.any(leaves_of_tree != nodes_of_tree + 1):
            return "a boosting tree whose leaf count does not match its nodes"
        feature = trees["feature"].astype(np.int64)
        if np.any((feature < 0) | (feature >= n_features)):
            return "a boosting tree that reads a feature the model does not have"
        tree_of_node = np.repeat(np.arange(len(nodes_of_tree)), nodes_of_tree)
        local = np.arange(n_nodes) - node_start[tree_of_node]
        for name in ("left", "right"):
            child = trees[name].astype(np.int64)
            inner = child >= 0
            # LightGBM numbers a node after its parent. The rule also excludes a loop of nodes.
            if np.any(inner & ((child <= local) | (child >= nodes_of_tree[tree_of_node]))):
                return "a boosting tree with a child index outside the node array"
            if np.any(~inner & (~child >= leaves_of_tree[tree_of_node])):
                return "a boosting tree with a leaf index outside the leaf array"
        if np.any((trees["missing"] < 0) | (trees["missing"] > 2)):
            return "a boosting tree with an unknown rule for missing values"
        if not np.all(np.isfinite(trees["threshold"])) or not np.all(np.isfinite(trees["leaf_value"])):
            return "a boosting tree with a value that is not a finite number"
        return None
    split_start = trees["split_start"].astype(np.int64)
    values = trees["leaf_value"]
    if values.ndim != 2 or values.shape[1] != n_outputs:
        return "a boosting model whose leaf values do not match its outputs"
    if trees["feature"].ndim != 1 or trees["border"].ndim != 1 or len(trees["feature"]) != len(trees["border"]):
        return "a boosting model whose split arrays differ in length"
    if _offsets_problem(split_start, len(trees["feature"])) or _offsets_problem(leaf_start, values.shape[0]):
        return "a boosting model whose tree offsets do not match its arrays"
    if len(split_start) != len(leaf_start) or len(split_start) < 2:
        return "a boosting model without trees"
    depth = np.diff(split_start)
    if np.any(depth > _CATBOOST_MAX_DEPTH):
        return "a boosting tree deeper than CatBoost builds"
    if np.any(np.diff(leaf_start) != 2**depth):
        return "a boosting tree whose leaf count does not match its depth"
    feature = trees["feature"].astype(np.int64)
    if np.any((feature < 0) | (feature >= n_features)):
        return "a boosting tree that reads a feature the model does not have"
    if trees["nan_true"].ndim != 1 or len(trees["nan_true"]) > n_features:
        return "a boosting model whose missing-value rules do not match its features"
    if trees["scale"].shape != (1,) or trees["bias"].shape != (n_outputs,):
        return "a boosting model whose scale and bias do not match its outputs"
    for name in ("border", "leaf_value", "scale", "bias"):
        if not np.all(np.isfinite(trees[name])):
            return "a boosting tree with a value that is not a finite number"
    return None


def _raw_lightgbm(trees: dict, X: np.ndarray, n_outputs: int) -> np.ndarray:
    n = X.shape[0]
    out = np.zeros((n, n_outputs), dtype=np.float64)
    node_start, leaf_start = trees["node_start"], trees["leaf_start"]
    for t in range(len(node_start) - 1):
        a, b = int(node_start[t]), int(node_start[t + 1])
        first_leaf = int(leaf_start[t])
        if b == a:
            out[:, t % n_outputs] += trees["leaf_value"][first_leaf]
            continue
        feature, threshold = trees["feature"][a:b], trees["threshold"][a:b]
        left, right = trees["left"][a:b], trees["right"][a:b]
        default_left, missing = trees["default_left"][a:b], trees["missing"][a:b]
        rows = np.arange(n)
        node = np.zeros(n, dtype=np.int64)
        leaf = np.zeros(n, dtype=np.int64)
        # A path visits a node once, so b - a steps reach a leaf for every row.
        for _ in range(b - a):
            if rows.size == 0:
                break
            x = X[rows, feature[node]]
            rule = missing[node]
            blank = np.isnan(x)
            x = np.where(blank & (rule != _MISSING_NAN), 0.0, x)
            use_default = ((rule == _MISSING_ZERO) & (np.abs(x) <= _LIGHTGBM_ZERO)) | ((rule == _MISSING_NAN) & blank)
            go_left = np.where(use_default, default_left[node], x <= threshold[node])
            child = np.where(go_left, left[node], right[node]).astype(np.int64)
            ended = child < 0
            leaf[rows[ended]] = ~child[ended]
            rows, node = rows[~ended], child[~ended]
        if rows.size:
            raise ValueError("A tree of the boosting model does not end in a leaf.")
        out[:, t % n_outputs] += trees["leaf_value"][first_leaf + leaf]
    return out


def _raw_catboost(trees: dict, X: np.ndarray, n_outputs: int) -> np.ndarray:
    n = X.shape[0]
    # CatBoost compares the features as 32-bit numbers.
    X32 = X.astype(np.float32)
    out = np.zeros((n, n_outputs), dtype=np.float64)
    split_start, leaf_start = trees["split_start"], trees["leaf_start"]
    feature, border, nan_true = trees["feature"], trees["border"], trees["nan_true"]
    for t in range(len(split_start) - 1):
        a, b = int(split_start[t]), int(split_start[t + 1])
        index = np.zeros(n, dtype=np.int64)
        for i in range(b - a):
            f = int(feature[a + i])
            x = X32[:, f]
            above = x > border[a + i]
            if f < len(nan_true) and nan_true[f]:
                above |= np.isnan(x)
            index |= above.astype(np.int64) << i
        out += trees["leaf_value"][int(leaf_start[t]) + index]
    return out * trees["scale"][0] + trees["bias"]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    e = np.exp(z[~positive])
    out[~positive] = e / (1.0 + e)
    return out


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Estimators


class _ArrayTreeModel(BaseEstimator):
    """Shared part: checks, raw predictions from the arrays, agreement with the library."""

    _kind = ""
    _library_label = ""

    def _features(self, X, reset: bool) -> np.ndarray:
        X = check_array(X, dtype=np.float64, ensure_all_finite="allow-nan")
        if reset:
            self.n_features_in_ = int(X.shape[1])
        elif X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"The data has {X.shape[1]} feature columns, and the model was trained with {self.n_features_in_}."
            )
        return X

    def _target(self, y) -> np.ndarray:
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError(f"{self._library_label} takes one target column.")
        return y

    def _checked(self, fit, *args, **kwargs) -> None:
        """Run a fit. Rows in `_check_rows` are also predicted by the library in the worker.

        The tests set `_check_rows` to compare the arrays with the library on rows that the
        fit did not use, without a load of the library into the test process.
        """
        rows = self.__dict__.pop("_check_rows", None)
        raw = fit(*args, check=None if rows is None else self._features(rows, reset=False), **kwargs)
        if rows is not None:
            self._check_raw = raw

    def tree_problem(self) -> str | None:
        """The first fault in the stored tree arrays, or None. Read after a model file is loaded."""
        for name in ("trees_", "n_features_in_", "n_outputs_", "link_", "link_scale_"):
            if not hasattr(self, name):
                return "a boosting model without its fitted values"
        try:
            n_features, n_outputs = int(self.n_features_in_), int(self.n_outputs_)
            scale = float(self.link_scale_)
        except (TypeError, ValueError):
            return "a boosting model whose sizes are not numbers"
        if self.link_ not in ("identity", "sigmoid", "softmax") or not np.isfinite(scale):
            return "a boosting model with an unknown output rule"
        if (self.link_ == "softmax") != (n_outputs > 1):
            return "a boosting model whose output rule does not match its outputs"
        return tree_arrays_problem(self._kind, self.trees_, n_features, n_outputs)

    def _raw(self, X: np.ndarray) -> np.ndarray:
        problem = self.tree_problem()
        if problem:
            raise ValueError(f"The model contains {problem}. DiGiTerra did not compute predictions.")
        if self._kind == "lightgbm":
            return _raw_lightgbm(self.trees_, X, int(self.n_outputs_))
        return _raw_catboost(self.trees_, X, int(self.n_outputs_))

    def _keep(self, trees: dict, n_outputs: int, link: str, link_scale: float, library_raw, X, importances) -> None:
        self.trees_ = trees
        self.n_outputs_ = int(n_outputs)
        self.link_ = link
        self.link_scale_ = float(link_scale)
        own = self._raw(X)
        library_raw = np.asarray(library_raw, dtype=np.float64).reshape(own.shape)
        difference = float(np.max(np.abs(own - library_raw))) if own.size else 0.0
        largest = float(np.max(np.abs(library_raw))) if own.size else 0.0
        limit = AGREEMENT_TOLERANCE * (1.0 + largest)
        if not difference <= limit:
            raise RuntimeError(
                f"Predictions from the stored trees differ from the predictions of {self._library_label} "
                f"on the training rows (largest difference {difference:.3g}). "
                f"DiGiTerra did not keep the model. Report this with the "
                f"version of {self._library_label}."
            )
        self.agreement_ = difference
        importances = np.asarray(importances, dtype=np.float64)
        total = float(importances.sum())
        self.feature_importances_ = importances / total if total > 0 else importances

    # -- LightGBM -----------------------------------------------------------

    def _fit_lightgbm(self, X, y, classifier: bool, sample_weight=None, check=None):
        settings = dict(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            subsample=self.subsample,
            subsample_freq=self.subsample_freq,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            min_split_gain=self.min_split_gain,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        job = {"classifier": classifier, "settings": settings}
        if not classifier:
            if self.objective not in LIGHTGBM_OBJECTIVES:
                raise ValueError(
                    f"The LightGBM objective {self.objective!r} is not supported. "
                    f"Use one of: {', '.join(LIGHTGBM_OBJECTIVES)}."
                )
            job["objective"] = self.objective
        # The worker adds deterministic and force_row_wise, so the trees do not depend on the core count.
        out, returned = _fit_in_worker("lightgbm", "LightGBM", job, X, y, sample_weight, check)
        trees, header = _lightgbm_arrays(out["model"])
        n_outputs = int(header.get("num_tree_per_iteration", "1"))
        objective = header.get("objective", "").split()
        name = objective[0] if objective else ""
        link, link_scale = "identity", 1.0
        if name == "binary":
            link = "sigmoid"
            for part in objective[1:]:
                if part.startswith("sigmoid:"):
                    link_scale = float(part.split(":", 1)[1])
        elif name == "multiclass":
            link = "softmax"
        elif name not in LIGHTGBM_OBJECTIVES:
            raise ValueError(f"The LightGBM objective {name!r} is not supported.")
        self.library_ = f"lightgbm {out['version']}"
        self._keep(trees, n_outputs, link, link_scale, returned["raw"], X, returned["importances"])
        return returned.get("check_raw")

    # -- CatBoost -----------------------------------------------------------

    def _fit_catboost(self, X, y, classifier: bool, n_classes: int = 0, sample_weight=None, check=None):
        typed = dict(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg,
            random_strength=self.random_strength,
            border_count=self.border_count,
            random_seed=self.random_state,
            thread_count=self.n_jobs,
        )
        # A blank value is not sent, so CatBoost applies its own default. CatBoost sets the
        # learning rate from the data only while learning_rate and l2_leaf_reg are both blank.
        settings = {name: value for name, value in typed.items() if value is not None}
        if classifier:
            loss = "Logloss" if n_classes == 2 else "MultiClass"
        else:
            loss = self.loss_function
            if loss not in ("RMSE", "MAE"):
                raise ValueError(f"The CatBoost loss function {loss!r} is not supported. Use RMSE or MAE.")
        job = {"classifier": classifier, "settings": settings, "loss": loss}
        out, returned = _fit_in_worker("catboost", "CatBoost", job, X, y, sample_weight, check)
        trees, _ = _catboost_arrays(out["model"])
        n_outputs = int(trees["bias"].shape[0])
        link = "identity" if not classifier else "sigmoid" if n_outputs == 1 else "softmax"
        self.library_ = f"catboost {out['version']}"
        self.learning_rate_ = out.get("learning_rate")
        self._keep(trees, n_outputs, link, 1.0, returned["raw"], X, returned["importances"])
        return returned.get("check_raw")


class _Regressor(RegressorMixin, _ArrayTreeModel):
    def predict(self, X):
        check_is_fitted(self, "trees_")
        return self._raw(self._features(X, reset=False))[:, 0]


class _Classifier(ClassifierMixin, _ArrayTreeModel):
    def _encode(self, y) -> np.ndarray:
        self.classes_, encoded = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError(f"{self._library_label} needs two or more classes in the training rows.")
        return encoded

    def predict_proba(self, X):
        check_is_fitted(self, "trees_")
        raw = self._raw(self._features(X, reset=False))
        if len(self.classes_) != (2 if self.link_ == "sigmoid" else raw.shape[1]):
            raise ValueError("The class labels of the model do not match its outputs.")
        if self.link_ == "sigmoid":
            p = _sigmoid(float(self.link_scale_) * raw[:, 0])
            return np.column_stack([1.0 - p, p])
        return _softmax(raw)

    def predict(self, X):
        return np.asarray(self.classes_)[np.argmax(self.predict_proba(X), axis=1)]


class LightGBMRegressorModel(_Regressor):
    """LightGBM regression. The parameters have the names and defaults of lightgbm.LGBMRegressor."""

    _kind = "lightgbm"
    _library_label = "LightGBM"

    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=1.0,
        subsample_freq=0,
        colsample_bytree=1.0,
        reg_alpha=0.0,
        reg_lambda=0.0,
        min_split_gain=0.0,
        objective="regression",
        n_jobs=1,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.min_split_gain = min_split_gain
        self.objective = objective
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X = self._features(X, reset=True)
        self._checked(
            self._fit_lightgbm, X, self._target(y).astype(np.float64), classifier=False, sample_weight=sample_weight
        )
        return self


class LightGBMClassifierModel(_Classifier):
    """LightGBM classification. The parameters have the names and defaults of lightgbm.LGBMClassifier."""

    _kind = "lightgbm"
    _library_label = "LightGBM"

    def __init__(
        self,
        n_estimators=100,
        learning_rate=0.1,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=20,
        subsample=1.0,
        subsample_freq=0,
        colsample_bytree=1.0,
        reg_alpha=0.0,
        reg_lambda=0.0,
        min_split_gain=0.0,
        n_jobs=1,
        random_state=None,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.max_depth = max_depth
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.subsample_freq = subsample_freq
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.min_split_gain = min_split_gain
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X = self._features(X, reset=True)
        self._checked(
            self._fit_lightgbm, X, self._encode(self._target(y)), classifier=True, sample_weight=sample_weight
        )
        return self


class CatBoostRegressorModel(_Regressor):
    """CatBoost regression. The parameters have the names and defaults of catboost.CatBoostRegressor.

    With learning_rate and l2_leaf_reg blank, CatBoost sets the learning rate from the
    row count and the iteration count, and l2_leaf_reg is 3. A value in either field
    turns that rule off: with l2_leaf_reg typed and learning_rate blank the rate is 0.03.
    The rate that the run used is kept as learning_rate_.
    """

    _kind = "catboost"
    _library_label = "CatBoost"

    def __init__(
        self,
        iterations=1000,
        learning_rate=None,
        depth=6,
        l2_leaf_reg=None,
        random_strength=1.0,
        border_count=254,
        loss_function="RMSE",
        n_jobs=1,
        random_state=None,
    ):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.border_count = border_count
        self.loss_function = loss_function
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X = self._features(X, reset=True)
        self._checked(
            self._fit_catboost, X, self._target(y).astype(np.float64), classifier=False, sample_weight=sample_weight
        )
        return self


class CatBoostClassifierModel(_Classifier):
    """CatBoost classification. The parameters have the names and defaults of catboost.CatBoostClassifier.

    The learning rate follows the rule in CatBoostRegressorModel.
    """

    _kind = "catboost"
    _library_label = "CatBoost"

    def __init__(
        self,
        iterations=1000,
        learning_rate=None,
        depth=6,
        l2_leaf_reg=None,
        random_strength=1.0,
        border_count=254,
        n_jobs=1,
        random_state=None,
    ):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_strength = random_strength
        self.border_count = border_count
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X = self._features(X, reset=True)
        encoded = self._encode(self._target(y))
        self._checked(
            self._fit_catboost, X, encoded, classifier=True, n_classes=len(self.classes_), sample_weight=sample_weight
        )
        return self


ADDON_CLASSES = (LightGBMRegressorModel, LightGBMClassifierModel, CatBoostRegressorModel, CatBoostClassifierModel)

# Registry name -> (library package, label on the page, task, class name).
ADDON_MODELS = {
    "LightGBM": ("lightgbm", "LightGBM", "regression", "LightGBMRegressorModel"),
    "CatBoost": ("catboost", "CatBoost", "regression", "CatBoostRegressorModel"),
    "LightGBM_classifier": ("lightgbm", "LightGBM", "classification", "LightGBMClassifierModel"),
    "CatBoost_classifier": ("catboost", "CatBoost", "classification", "CatBoostClassifierModel"),
}


def installed_addon_models() -> dict:
    """The add-on models whose library is present, as {registry name: (label, task, library)}."""
    return {
        name: (label, task, package)
        for name, (package, label, task, _) in ADDON_MODELS.items()
        if library_installed(package)
    }

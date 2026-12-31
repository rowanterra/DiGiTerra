"""TabICL 2, a pretrained model for tables (optional, requirements/nn.txt).

TabICL is not trained on the table of a run. The model was trained once, by its
authors, on synthetic tables. A prediction reads the training rows of the run
together with the new rows, so a fitted estimator keeps the training rows.

The state that a model file stores is the settings, the training rows as NumPy
arrays, and the name and SHA-256 of the weights file. No PyTorch type and no weight
is written. After a load the estimator reads the weights file again and prepares
the training rows again, which gives the predictions of the first fit.

The weights are two files of the Hugging Face repository jingang/TabICL (BSD 3-Clause),
about 110 MB each. The first run downloads the file of its task. The revision and the
SHA-256 of each file are fixed here, and a file with another hash is not read.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from python_scripts.nn import INSTALL_COMMAND, torch_installed

WEIGHTS_REPOSITORY = "jingang/TabICL"
WEIGHTS_REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
# task -> (file name, SHA-256, bytes)
WEIGHTS_FILES: dict[str, tuple[str, str, int]] = {
    "regression": (
        "tabicl-regressor-v2-20260212.ckpt",
        "0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a",
        114324594,
    ),
    "classification": (
        "tabicl-classifier-v2-20260212.ckpt",
        "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0",
        110368038,
    ),
}
# A folder that contains the two weights files. With the variable set, nothing is downloaded.
WEIGHTS_FOLDER_VARIABLE = "DIGITERRA_TABICL_WEIGHTS"
# "0" stops the download of a missing weights file.
DOWNLOAD_VARIABLE = "DIGITERRA_TABICL_DOWNLOAD"

# Most training rows, and most training cells (rows times feature columns after encoding), of a
# TabICL model in DiGiTerra. The prepared training rows stay in memory between predictions,
# which makes a prediction of a few rows take a fraction of a second. That memory grows with
# the rows and the columns: 5.6 GB was measured for 8,000 rows of 8 columns, and 7.0 GB for
# 5,000 rows of 40 columns. At the two limits the process stays near 5 GB. Without the
# prepared rows each prediction call took 84 seconds at 8,000 rows, and a run asks for many.
MAX_TRAINING_ROWS = 5000
MAX_TRAINING_CELLS = 100_000
MAX_ESTIMATORS = 32
# Rows of one call of the pretrained model. A longer table is predicted in parts, so the
# memory of a prediction does not grow with the number of rows asked for.
PREDICT_ROWS = 2000

# (path, size, modification time) of each weights file whose hash was checked in this process.
_CHECKED: set[tuple[str, int, int]] = set()


def tabicl_installed() -> bool:
    """True when the tabicl package and PyTorch are present. Neither is imported here."""
    if not torch_installed():
        return False
    try:
        return importlib.util.find_spec("tabicl") is not None
    except (ImportError, ValueError):
        return False


def require_tabicl():
    """Import tabicl, or stop with the install command in the message."""
    try:
        import tabicl
    except ImportError as e:
        raise RuntimeError(
            "This model is TabICL and needs the tabicl package and PyTorch, which are not installed. "
            f"Run `{INSTALL_COMMAND}` in the DiGiTerra environment, then start DiGiTerra again."
        ) from e
    return tabicl


def weights_url(task: str) -> str:
    name = WEIGHTS_FILES[task][0]
    return f"https://huggingface.co/{WEIGHTS_REPOSITORY}/resolve/{WEIGHTS_REVISION}/{name}"


def _missing_message(task: str, reason: str) -> str:
    name = WEIGHTS_FILES[task][0]
    return (
        f"The TabICL weights file {name} is not on this computer, and {reason}. "
        f"Download {weights_url(task)} on a computer with a connection, put the file in a folder, "
        f"and set {WEIGHTS_FOLDER_VARIABLE} to that folder."
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _locate(task: str) -> Path:
    name = WEIGHTS_FILES[task][0]
    folder = os.environ.get(WEIGHTS_FOLDER_VARIABLE, "").strip()
    if folder:
        path = Path(folder) / name
        if not path.is_file():
            raise RuntimeError(
                f"{WEIGHTS_FOLDER_VARIABLE} is set to {folder}, and that folder has no file {name}. "
                f"The file is at {weights_url(task)}."
            )
        return path
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(WEIGHTS_REPOSITORY, name, revision=WEIGHTS_REVISION, local_files_only=True))
    except Exception:  # not in the cache of this computer
        pass
    if os.environ.get(DOWNLOAD_VARIABLE, "").strip() == "0":
        raise RuntimeError(_missing_message(task, f"{DOWNLOAD_VARIABLE} is 0, and DiGiTerra does not download"))
    try:
        return Path(hf_hub_download(WEIGHTS_REPOSITORY, name, revision=WEIGHTS_REVISION))
    except Exception as e:
        raise RuntimeError(_missing_message(task, f"the download from huggingface.co failed ({e})")) from e


def weights_file(task: str) -> Path:
    """The weights file of a task, located or downloaded, with its SHA-256 checked."""
    name, expected, _size = WEIGHTS_FILES[task]
    path = _locate(task)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    if key not in _CHECKED:
        found = _sha256(path)
        if found != expected:
            raise RuntimeError(
                f"The TabICL weights file {path} does not have the expected content "
                f"(SHA-256 {found[:12]}, expected {expected[:12]}). The file is not read. "
                f"Delete the file and run again, or download {weights_url(task)}."
            )
        _CHECKED.add(key)
    return path


def weights_on_this_computer(task: str) -> bool:
    """True when the weights file of a task is present. Nothing is downloaded or hashed."""
    name = WEIGHTS_FILES[task][0]
    folder = os.environ.get(WEIGHTS_FOLDER_VARIABLE, "").strip()
    if folder:
        return (Path(folder) / name).is_file()
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download(WEIGHTS_REPOSITORY, name, revision=WEIGHTS_REVISION, local_files_only=True)
    except Exception:
        return False
    return True


def _as_matrix(X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X has {X.ndim} dimensions, and a table has 2.")
    if not np.isfinite(X).all():
        raise ValueError("X has a blank or a value that is not finite. Fill or remove such rows first.")
    return X


def _check_size(X: np.ndarray) -> None:
    rows, columns = X.shape
    if rows > MAX_TRAINING_ROWS or rows * columns > MAX_TRAINING_CELLS:
        raise ValueError(
            f"TabICL in DiGiTerra takes at most {MAX_TRAINING_ROWS:,} training rows and at most "
            f"{MAX_TRAINING_CELLS:,} training cells (rows times feature columns after encoding). "
            f"This run has {rows:,} training rows and {columns:,} feature columns, which is {rows * columns:,} cells. "
            "The memory and the time of TabICL grow with both numbers. "
            "Use fewer rows or columns, or a tree model such as Histogram Gradient Boosting."
        )


def _parts(X: np.ndarray):
    """X in parts of PREDICT_ROWS rows. A table with no row is one empty part."""
    if len(X) <= PREDICT_ROWS:
        return [X]
    return [X[start : start + PREDICT_ROWS] for start in range(0, len(X), PREDICT_ROWS)]


class _PretrainedTabICL(BaseEstimator):
    """Settings, the training rows, and the checks shared by the two TabICL estimators."""

    _task = "regression"

    def __init__(self, n_estimators=8, random_state=None):
        self.n_estimators = n_estimators
        self.random_state = random_state

    def _check_settings(self) -> None:
        n = self.n_estimators
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= MAX_ESTIMATORS:
            raise ValueError(f"n_estimators is a whole number from 1 to {MAX_ESTIMATORS}. The value is {n!r}.")

    def _store(self, X: np.ndarray, y: np.ndarray) -> None:
        self._check_settings()
        _check_size(X)
        require_tabicl()
        name, digest, _size = WEIGHTS_FILES[self._task]
        self.X_train_ = np.ascontiguousarray(X)
        self.y_train_ = np.ascontiguousarray(y)
        self.n_features_in_ = int(X.shape[1])
        self.weights_file_ = name
        self.weights_sha256_ = digest
        self._inner = None
        self._prepared()

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_inner", None)
        return state

    def _one(self, y_column: np.ndarray):
        tabicl = require_tabicl()
        cls = tabicl.TabICLRegressor if self._task == "regression" else tabicl.TabICLClassifier
        seed = 0 if self.random_state is None else int(self.random_state)
        inner = cls(
            n_estimators=int(self.n_estimators),
            model_path=str(weights_file(self._task)),
            allow_auto_download=False,
            checkpoint_version=WEIGHTS_FILES[self._task][0],
            device="cpu",
            kv_cache=True,
            random_state=seed,
            verbose=False,
        )
        return inner.fit(self.X_train_, y_column)

    def _prepared(self) -> list:
        """The TabICL estimators of the stored rows, one for each target column."""
        if getattr(self, "_inner", None) is None:
            self.check_stored_state()
            y = self.y_train_
            columns = [y] if y.ndim == 1 else [y[:, j] for j in range(y.shape[1])]
            self._inner = [self._one(column) for column in columns]
        return self._inner

    def check_stored_state(self) -> None:
        """Raise when the stored rows do not fit the stored settings. Used after a model file is read.

        The weights file is not read here, so a model file opens without a download.
        """
        check_is_fitted(self, "X_train_")
        require_tabicl()
        self._check_settings()
        X, y = self.X_train_, self.y_train_
        if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
            raise ValueError("The stored training rows are not arrays.")
        if X.ndim != 2 or X.dtype != np.float64 or X.shape[0] < 1 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"The stored training rows have shape {X.shape}, which does not fit the model.")
        if y.shape[0] != X.shape[0] or y.ndim not in (1, 2):
            raise ValueError(f"The stored targets have shape {y.shape} for {X.shape[0]} training rows.")
        if not np.isfinite(X).all():
            raise ValueError("The stored training rows have a value that is not finite.")
        _check_size(X)
        name, digest, _size = WEIGHTS_FILES[self._task]
        if self.weights_file_ != name or self.weights_sha256_ != digest:
            raise ValueError(
                f"The model was written with the weights file {self.weights_file_!r}, "
                f"and this version of DiGiTerra uses {name}."
            )
        self._check_targets()

    def _check_targets(self) -> None:
        raise NotImplementedError

    def _rows(self, X) -> np.ndarray:
        X = _as_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} columns, and the model was fitted to {self.n_features_in_}.")
        return X


class PretrainedTabICLRegressor(RegressorMixin, _PretrainedTabICL):
    """TabICL 2 for a number target. More than one target is one TabICL model for each target."""

    _task = "regression"

    def fit(self, X, y):
        X = _as_matrix(X)
        y = np.asarray(y, dtype=np.float64)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim not in (1, 2) or len(y) != len(X):
            raise ValueError(f"X has {len(X)} rows and y has shape {y.shape}.")
        if not np.isfinite(y).all():
            raise ValueError("y has a blank or a value that is not finite.")
        self._store(X, y)
        return self

    def _check_targets(self) -> None:
        y = self.y_train_
        if y.dtype != np.float64 or not np.isfinite(y).all():
            raise ValueError("The stored targets are not finite numbers.")

    def predict(self, X):
        check_is_fitted(self, "X_train_")
        X = self._rows(X)
        columns = [
            np.concatenate([np.asarray(inner.predict(part), dtype=np.float64) for part in _parts(X)])
            for inner in self._prepared()
        ]
        return columns[0] if self.y_train_.ndim == 1 else np.column_stack(columns)


class PretrainedTabICLClassifier(ClassifierMixin, _PretrainedTabICL):
    """TabICL 2 for a class target."""

    _task = "classification"

    def fit(self, X, y):
        X = _as_matrix(X)
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim != 1:
            raise ValueError("The TabICL classifier takes one target column.")
        if len(y) != len(X):
            raise ValueError(f"X has {len(X)} rows and y has {len(y)}.")
        self.classes_, codes = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("The target has one class, and a classifier needs two or more.")
        self._store(X, codes.astype(np.int64))
        return self

    def _check_targets(self) -> None:
        y = self.y_train_
        n_classes = len(self.classes_)
        if y.ndim != 1 or y.dtype != np.int64:
            raise ValueError("The stored class codes are not whole numbers in one column.")
        if n_classes < 2 or y.min() < 0 or y.max() >= n_classes or len(np.unique(y)) != n_classes:
            raise ValueError("The stored class codes do not fit the stored classes.")

    def predict_proba(self, X):
        check_is_fitted(self, "X_train_")
        X = self._rows(X)
        inner = self._prepared()[0]
        proba = np.concatenate([np.asarray(inner.predict_proba(part), dtype=np.float64) for part in _parts(X)])
        out = np.zeros((len(X), len(self.classes_)))
        out[:, np.asarray(inner.classes_, dtype=np.int64)] = proba
        return out

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


ESTIMATOR_TYPES = tuple(
    f"{cls.__module__}.{cls.__qualname__}" for cls in (PretrainedTabICLRegressor, PretrainedTabICLClassifier)
)

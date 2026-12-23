"""Saving and loading fitted objects without executing what the file says.

joblib writes a pickle, and loading a pickle runs the instructions inside it. A
signature over the bytes says a file was written by an installation that holds
the key; it says nothing about a file whose signer was compromised, and nothing
at all about a file from before signing existed.

skops writes the same objects as data with their types named, and refuses to
build a type the caller has not allowed. This module holds the allowlist: the
exact scikit-learn, numpy, scipy and pandas type names a census of every
registered estimator produced (artifact_allowlist.txt), plus the few types of
this project that a fitted preprocessor refers to. A file naming anything else is
refused before a single object is built, and the message names what it asked for.

Format v2 bundles carry model.skops and load through here. Format v1 bundles carry
model.joblib; they are read only when DIGITERRA_ALLOW_LEGACY_PICKLE is set, since
reading one runs its contents.
"""

from __future__ import annotations

import io
import logging
import os

logger = logging.getLogger(__name__)

ARTIFACT_NAME = "model.skops"
LEGACY_ARTIFACT_NAME = "model.joblib"

# The types a DiGiTerra artifact may name. The list is exact, not a prefix: it was
# taken from a census of every registered estimator written through this module
# (scripts/artifact_type_census.py writes artifact_allowlist.txt), plus the few
# types of this project that a fitted preprocessor refers to. A prefix test was
# what the review of 2026-09-24 defeated: "builtins." admitted builtins.eval, and
# the loader then handed skops the file's own type list as trusted, so a crafted
# file ran code on load. Now the file is read against this list and skops is given
# this list, never the file's.
_ALLOWLIST_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifact_allowlist.txt")

OWN_TRUSTED_TYPES = (
    "python_scripts.preprocessing.utilities.apply_group_map",
    "python_scripts.models.regression_models.train_radius_neighbors_regressor.RadiusNeighborsWithFallback",
    "python_scripts.preprocessing.applicability.Applicability",
    "python_scripts.preprocessing.uncertainty.Conformal",
    "python_scripts.reporting.birch_centroids.BirchCentroids",
    "python_scripts.models.regression_models.train_polynomial.PolynomialRegression",
    "python_scripts.preprocessing.target_transform.LogTarget",
)

# The optional networks (requirements-nn.txt). Their state is settings and NumPy arrays;
# no PyTorch type is written, and check_stored_state compares the arrays with the settings.
NN_TRUSTED_TYPES = (
    "python_scripts.nn.estimators.TorchMLPRegressor",
    "python_scripts.nn.estimators.TorchMLPClassifier",
    "python_scripts.nn.estimators.TorchResNetRegressor",
    "python_scripts.nn.estimators.TorchResNetClassifier",
)


def _read_allowlist() -> frozenset[str]:
    names = set(OWN_TRUSTED_TYPES) | set(NN_TRUSTED_TYPES)
    try:
        with open(_ALLOWLIST_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    names.add(line)
    except OSError as e:
        logger.error("Artifact allowlist not read (%s); only the project's own types load", e)
    return frozenset(names)


TRUSTED_TYPES: frozenset[str] = _read_allowlist()

# Names that never load whatever a census says: each is a way to run code.
_NEVER = (
    "builtins.eval",
    "builtins.exec",
    "builtins.__import__",
    "builtins.compile",
    "builtins.open",
    "os.",
    "subprocess.",
)


# Estimators skops cannot describe as data. A bundle of one of these cannot be
# written without a pickle, so the export says so rather than falling back to one.
# Checked by scripts/check_artifact_roundtrip.py, which names any that appear.
# Birch was here until 2026-09-25; it is now written as BirchCentroids (below).
UNSUPPORTED_ESTIMATORS: tuple[str, ...] = ()


class ArtifactError(ValueError):
    """The file asks for something outside the allowlist, or is not readable."""


def legacy_pickle_allowed() -> bool:
    return os.environ.get("DIGITERRA_ALLOW_LEGACY_PICKLE", "").strip().lower() in {"1", "true", "yes", "on"}


def _is_trusted(name: str) -> bool:
    if any(name == n or name.startswith(n) for n in _NEVER):
        return False
    return name in TRUSTED_TYPES


def dumps(objects: dict) -> bytes:
    """Serialize the fitted objects. Raises ArtifactError when they cannot be."""
    import skops.io as sio

    objects = _describable(objects)
    try:
        return sio.dumps(objects)
    except Exception as e:  # a type skops cannot describe as data
        model_name = type(objects.get("model")).__name__ if isinstance(objects, dict) else "the model"
        if model_name in UNSUPPORTED_ESTIMATORS:
            raise ArtifactError(
                f"A {model_name} model cannot be written in a format that does not execute on load, so this run "
                "cannot be exported as a bundle. Its results, model card and manifest are unaffected."
            ) from e
        raise ArtifactError(f"The fitted objects could not be written without a pickle: {e}") from e


def _describable(objects: dict) -> dict:
    """Replace a model that skops refuses, or that would not load again, with what predicts.

    A fitted Birch becomes its data-only prediction state. A fitted hyperparameter
    search becomes its best estimator, which the search refitted on the training rows
    and which gives the predictions of the search. The search object also holds a
    scorer and a fold splitter, and the loader does not accept those types.
    """
    if not isinstance(objects, dict):
        return objects
    from sklearn.cluster import Birch
    from sklearn.model_selection._search import BaseSearchCV

    model = objects.get("model")
    if isinstance(model, BaseSearchCV) and hasattr(model, "best_estimator_"):
        best = model.best_estimator_
        # What prediction needs is kept on the search object or on its best estimator.
        for name, value in vars(model).items():
            if name.startswith("_digiterra_") and not hasattr(best, name):
                setattr(best, name, value)
        objects = {**objects, "model": best}
        model = best
    if isinstance(model, Birch):
        from python_scripts.reporting.birch_centroids import BirchCentroids

        return {**objects, "model": BirchCentroids.from_birch(model)}
    return objects


def untrusted_types(data: bytes) -> list[str]:
    """Types the file asks for that this application does not allow."""
    import skops.io as sio

    try:
        asked = sio.get_untrusted_types(data=data)
    except Exception as e:
        raise ArtifactError(f"The artifact is not readable: {e}") from e
    return sorted(name for name in asked if not _is_trusted(name))


def loads(data: bytes) -> dict:
    """Build the fitted objects, or refuse and name what the file asked for."""
    import skops.io as sio

    refused = untrusted_types(data)
    if refused:
        raise ArtifactError(
            "The artifact asks for types this application does not load: " + ", ".join(refused[:5]) + "."
        )
    try:
        # skops is given the allowlist, never the file's own type list.
        objects = sio.loads(data, trusted=sorted(TRUSTED_TYPES))
    except Exception as e:
        raise ArtifactError(f"The artifact could not be read: {e}") from e
    if not isinstance(objects, dict) or "model" not in objects:
        raise ArtifactError("The artifact does not hold DiGiTerra fitted objects.")
    _check_network(objects["model"])
    return objects


def _check_network(model) -> None:
    """A network model: PyTorch is installed, and the stored arrays fit the stored settings.

    An array of another shape, or a file opened on an installation without PyTorch, is
    refused here with a message, before any prediction is asked for.
    """
    check = getattr(model, "check_stored_state", None)
    if check is None or not type(model).__module__.startswith("python_scripts.nn."):
        return
    try:
        check()
    except RuntimeError as e:  # PyTorch is not installed
        raise ArtifactError(str(e)) from e
    except Exception as e:
        raise ArtifactError(f"The network in the artifact could not be read: {e}") from e


def loads_legacy(data: bytes) -> dict:
    """Read a format v1 artifact, which is a pickle.

    Reading it runs code from the file, so it is off unless
    DIGITERRA_ALLOW_LEGACY_PICKLE is set. It exists to open bundles written before
    the format changed, from a source the operator already trusts.
    """
    if not legacy_pickle_allowed():
        raise ArtifactError(
            "This bundle uses the older format. Its artifact is a pickle, which runs code when it is read. "
            "Export the bundle again from the installation that made it. "
            "To open a bundle from a source you trust, set DIGITERRA_ALLOW_LEGACY_PICKLE to 1."
        )
    import joblib

    objects = joblib.load(io.BytesIO(data))
    if not isinstance(objects, dict) or "model" not in objects:
        raise ArtifactError("The artifact does not hold DiGiTerra fitted objects.")
    return objects


class _CountingSink:
    """A write-only file object that records the byte count and keeps nothing."""

    def __init__(self):
        self.n = 0

    def write(self, b) -> int:
        self.n += len(b)
        return len(b)

    def tell(self) -> int:
        return self.n

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass

    def seekable(self) -> bool:
        return False

    def writable(self) -> bool:
        return True


def serialized_size(objects: dict) -> int:
    """Bytes the objects take when written, without holding them.

    skops builds its output in memory, so the size is measured from the bytes it
    returns; joblib is used only as a fallback for objects skops cannot describe,
    and then only to measure, never to store.
    """
    try:
        return len(dumps(objects))
    except ArtifactError:
        import joblib

        sink = _CountingSink()
        joblib.dump(objects, sink)
        return sink.n


# ---------------------------------------------------------------------------
# Structure of the fitted objects. The allowlist decides which types are built. It
# does not decide what the arrays inside them say. Compiled prediction code follows
# the index arrays of a tree without a bounds check, so a tree whose child index is
# outside the node array ends the process at prediction (probe of 2026-12-23, exit
# by SIGSEGV). check_structure reads those arrays after the load and before a
# prediction, and refuses a file whose indexes point outside their arrays.

_MAX_WALK_OBJECTS = 2_000_000


def _tree_problem(tree) -> str | None:
    import numpy as np

    n = int(tree.node_count)
    left, right, feature = np.asarray(tree.children_left), np.asarray(tree.children_right), np.asarray(tree.feature)
    if n < 1 or len(left) != n or len(right) != n or len(feature) != n:
        return "a tree whose node arrays differ in length"
    index = np.arange(n)
    leaf = left == -1
    if not np.array_equal(leaf, right == -1):
        return "a tree with a node that has one child"
    inner = ~leaf
    # A child is written after its parent, so its index is larger. The rule also
    # excludes a loop of nodes, which would never end.
    for child in (left, right):
        if np.any((child[inner] <= index[inner]) | (child[inner] >= n)):
            return "a tree with a child index outside the node array"
    if np.any((feature[inner] < 0) | (feature[inner] >= int(tree.n_features))):
        return "a tree that reads a feature the model does not have"
    if np.asarray(tree.value).shape[0] != n:
        return "a tree whose value array does not match its nodes"
    return None


def _hist_nodes_problem(nodes, n_features: int | None) -> str | None:
    import numpy as np

    names = nodes.dtype.names or ()
    if not {"left", "right", "is_leaf", "feature_idx"} <= set(names):
        return "a gradient boosting tree without its node fields"
    n = len(nodes)
    index = np.arange(n)
    inner = nodes["is_leaf"] == 0
    for field in ("left", "right"):
        child = nodes[field].astype(np.int64)
        if np.any((child[inner] <= index[inner]) | (child[inner] >= n)):
            return "a gradient boosting tree with a child index outside the node array"
    if n_features is not None and np.any(nodes["feature_idx"][inner].astype(np.int64) >= n_features):
        return "a gradient boosting tree that reads a feature the model does not have"
    return None


def _neighbor_tree_problem(tree) -> str | None:
    import numpy as np

    data, idx_array, node_data, node_bounds = tree.get_arrays()
    n = int(np.asarray(data).shape[0])
    idx_array = np.asarray(idx_array)
    if len(idx_array) != n or (n and (idx_array.min() < 0 or idx_array.max() >= n)):
        return "a neighbor tree whose row index points outside its rows"
    node_data = np.asarray(node_data)
    start, end = node_data["idx_start"].astype(np.int64), node_data["idx_end"].astype(np.int64)
    if np.any((start < 0) | (end > n) | (start > end)):
        return "a neighbor tree whose node points outside its rows"
    if np.asarray(node_bounds).shape[1] != len(node_data):
        return "a neighbor tree whose bounds do not match its nodes"
    return None


def _libsvm_problem(model) -> str | None:
    import numpy as np

    vectors = getattr(model, "support_vectors_", None)
    dual = getattr(model, "_dual_coef_", getattr(model, "dual_coef_", None))
    counts = getattr(model, "_n_support", None)
    if vectors is None or dual is None or counts is None:
        return None
    rows = int(vectors.shape[0])
    # A classifier counts the vectors of each class. A regressor and the one-class
    # model have one count, in the first place of the array.
    classes = getattr(model, "_impl", "") in ("c_svc", "nu_svc")
    counted = int(np.sum(counts)) if classes else int(np.asarray(counts).ravel()[0])
    if counted != rows or int(dual.shape[1]) != rows:
        return "a support vector model whose vector counts do not agree"
    width = getattr(model, "n_features_in_", None)
    if width is not None and int(vectors.shape[1]) != int(width):
        return "a support vector model whose vectors do not match its features"
    return None


def _centers_problem(model) -> str | None:
    centers = getattr(model, "cluster_centers_", None)
    width = getattr(model, "n_features_in_", None)
    if centers is None or width is None or getattr(centers, "ndim", 0) != 2:
        return None
    if int(centers.shape[1]) != int(width):
        return "a cluster model whose centers do not match its features"
    return None


def structure_problem(objects) -> str | None:
    """Name the first fitted object whose index arrays point outside themselves, or None.

    The walk covers every object that the fitted objects refer to. The checks apply
    to the five kinds of object whose prediction code is compiled and reads by index:
    decision trees (alone or in a forest, a boosting model or the novelty detector),
    histogram gradient boosting trees, KD and ball trees of the neighbor models,
    support vector models, and the centers of the k-means family.
    """
    import numpy as np

    try:
        from sklearn.tree._tree import Tree
    except Exception:  # pragma: no cover - scikit-learn is a requirement
        Tree = ()
    try:
        from sklearn.neighbors import BallTree, KDTree

        neighbor_trees = (KDTree, BallTree)
    except Exception:  # pragma: no cover
        neighbor_trees = ()
    try:
        from sklearn.svm._base import BaseLibSVM
    except Exception:  # pragma: no cover
        BaseLibSVM = ()

    seen: set[int] = set()
    stack = [objects]
    while stack:
        obj = stack.pop()
        if obj is None or isinstance(obj, (str, bytes, int, float, bool, complex, np.generic)):
            continue
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if len(seen) > _MAX_WALK_OBJECTS:
            return "more objects than a fitted model holds"
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                stack.extend(obj.ravel().tolist())
            continue
        problem = None
        if Tree and isinstance(obj, Tree):
            problem = _tree_problem(obj)
        elif neighbor_trees and isinstance(obj, neighbor_trees):
            problem = _neighbor_tree_problem(obj)
        else:
            if BaseLibSVM and isinstance(obj, BaseLibSVM):
                problem = _libsvm_problem(obj)
            problem = problem or _centers_problem(obj)
            predictors = getattr(obj, "_predictors", None)
            if problem is None and isinstance(predictors, list):
                width = getattr(obj, "n_features_in_", None)
                for stage in predictors:
                    for predictor in stage if isinstance(stage, (list, tuple)) else [stage]:
                        nodes = getattr(predictor, "nodes", None)
                        if isinstance(nodes, np.ndarray) and nodes.dtype.names:
                            problem = problem or _hist_nodes_problem(nodes, width)
        if problem:
            return problem
        if isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend(obj)
        else:
            attributes = getattr(obj, "__dict__", None)
            if isinstance(attributes, dict):
                stack.extend(attributes.values())
    return None


def check_structure(objects) -> None:
    """Raise ArtifactError when the fitted objects hold an index outside its array."""
    try:
        problem = structure_problem(objects)
    except Exception as e:
        raise ArtifactError(f"The structure of the fitted objects could not be checked: {e}") from e
    if problem:
        raise ArtifactError(
            f"The model file holds {problem}. A model that DiGiTerra trained does not. "
            "DiGiTerra did not load the model."
        )


# ---------------------------------------------------------------------------
# Training rows inside a fitted model. Some estimators predict from the rows they
# were fitted on and keep those rows, so a file of such a model gives the rows to
# whoever receives it. Measured on 2026-12-23 with the diabetes example: every one
# of 422 rows was read back from a K-Nearest, SVM and Kernel Ridge artifact after
# the scaler was inverted, and none from a Linear, Ridge or Random Forest artifact.

_ROW_ATTRIBUTES = ("_fit_X", "support_vectors_", "X_fit_", "X_train_", "_raw_data")
_ROW_CLASS_ATTRIBUTES = {"DBSCAN": ("components_",), "AffinityPropagation": ("cluster_centers_",)}


def training_rows_held(objects) -> dict | None:
    """Rows of the training data that the fitted model keeps, as {"rows", "of", "where"}, or None.

    "rows" is the largest row count of an array that holds training rows. For a
    support vector model the array holds the support vectors, a part of the rows.
    The novelty detector and the scalers keep no rows and are not read.
    """
    import numpy as np

    model = objects.get("model") if isinstance(objects, dict) else objects
    best: dict | None = None
    seen: set[int] = set()
    stack = [model]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen or isinstance(obj, (str, bytes, int, float, bool, np.ndarray, np.generic)):
            continue
        seen.add(id(obj))
        if len(seen) > 200_000:
            break
        if isinstance(obj, dict):
            stack.extend(obj.values())
            continue
        if isinstance(obj, (list, tuple)):
            stack.extend(obj)
            continue
        attributes = getattr(obj, "__dict__", None)
        if not isinstance(attributes, dict):
            continue
        names = _ROW_ATTRIBUTES + _ROW_CLASS_ATTRIBUTES.get(type(obj).__name__, ())
        for name in names:
            value = attributes.get(name)
            shape = getattr(value, "shape", None)
            if shape is not None and len(shape) == 2 and shape[0] > 0:
                if best is None or shape[0] > best["rows"]:
                    best = {"rows": int(shape[0]), "where": f"{type(obj).__name__}.{name}"}
        stack.extend(attributes.values())
    return best

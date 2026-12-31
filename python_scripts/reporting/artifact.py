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
    # Models of the boosting add-on. The file contains the trees as number arrays, and
    # the file is read without LightGBM or CatBoost (python_scripts.models.addon_boosting).
    "python_scripts.models.addon_boosting.LightGBMRegressorModel",
    "python_scripts.models.addon_boosting.LightGBMClassifierModel",
    "python_scripts.models.addon_boosting.CatBoostRegressorModel",
    "python_scripts.models.addon_boosting.CatBoostClassifierModel",
)

# The optional networks and TabICL (requirements/nn.txt). Their state is settings and NumPy
# arrays; no PyTorch type is written, and check_stored_state compares the arrays with the
# settings. A TabICL model stores its training rows and no weights.
NN_TRUSTED_TYPES = (
    "python_scripts.nn.tabicl_models.PretrainedTabICLRegressor",
    "python_scripts.nn.tabicl_models.PretrainedTabICLClassifier",
    "python_scripts.nn.estimators.TorchMLPRegressor",
    "python_scripts.nn.estimators.TorchMLPClassifier",
    "python_scripts.nn.estimators.TorchResNetRegressor",
    "python_scripts.nn.estimators.TorchResNetClassifier",
)


# The ball tree and the distance types of a K-Nearest or Radius Neighbors model with
# Algorithm "ball_tree", metric "manhattan" or "chebyshev", or p other than 2. The census
# trains each model with its default settings, which use none of these.
NEIGHBOR_TRUSTED_TYPES = (
    "sklearn.neighbors._ball_tree.BallTree",
    "sklearn.metrics._dist_metrics.ManhattanDistance64",
    "sklearn.metrics._dist_metrics.ChebyshevDistance64",
    "sklearn.metrics._dist_metrics.MinkowskiDistance64",
)


def _read_allowlist() -> frozenset[str]:
    names = set(OWN_TRUSTED_TYPES) | set(NN_TRUSTED_TYPES) | set(NEIGHBOR_TRUSTED_TYPES)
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
                f"A {model_name} model cannot be written in a format that does not execute on load, and this run "
                "cannot be exported as a bundle. Its results, model card, and manifest are unaffected."
            ) from e
        raise ArtifactError(f"The fitted objects could not be written without a pickle: {e}") from e


# The largest sum of the array sizes that a model file may state. A bundle member is
# held to the same size (DIGITERRA_MAX_BUNDLE_MEMBER_MB).
MAX_UNPACKED_MB = float(os.environ.get("DIGITERRA_MAX_BUNDLE_MEMBER_MB", "512") or 512)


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


def _stated_bytes(inner, name: str, sizes: dict, cache: dict) -> int:
    """The bytes that reading member `name` takes: its stated size, or the sizes inside it when it is a zip.

    A sparse matrix is written as a zip of arrays, and that zip can be compressed.
    """
    import zipfile

    if name not in cache:
        size = sizes.get(name, 0)
        with inner.open(name) as fh:
            is_zip = fh.read(4) == b"PK\x03\x04"
        if is_zip and size <= MAX_UNPACKED_MB * 1024 * 1024:
            try:
                with zipfile.ZipFile(io.BytesIO(inner.read(name))) as nested:
                    size = max(size, sum(int(info.file_size) for info in nested.infolist()))
            except zipfile.BadZipFile:
                pass
        cache[name] = size
    return cache[name]


def unpacked_problem(data: bytes) -> str | None:
    """The reason to refuse a model file by the sizes that its inner zip states, or None.

    DiGiTerra writes the arrays without compression, so the arrays of a file are no
    larger than the file. A compressed array can state gigabytes in a file of a few
    megabytes, and reading it takes that memory. The description of the objects
    (schema.json) can name one array in many places, and each place is read as a
    new array, so the sum counts an array once for each place.
    """
    import json
    import zipfile

    limit = int(MAX_UNPACKED_MB * 1024 * 1024)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as inner:
            sizes = {info.filename: int(info.file_size) for info in inner.infolist()}
            total = sum(sizes.values())
            if total <= limit and "schema.json" in sizes:
                cache: dict = {}
                total, stack = sizes["schema.json"], [json.loads(inner.read("schema.json"))]
                while stack and total <= limit:
                    node = stack.pop()
                    if isinstance(node, dict):
                        name = node.get("file")
                        if isinstance(name, str) and name in sizes:
                            total += _stated_bytes(inner, name, sizes, cache)
                        stack.extend(node.values())
                    elif isinstance(node, list):
                        stack.extend(node)
                total = max(total, sum(sizes.values()))
    except RecursionError:
        return "The description of the objects in the model file is nested too deeply."
    except Exception as e:  # noqa: BLE001 - not a zip is not a model file
        return f"The artifact is not readable: {e}"
    if total > limit:
        return (
            f"The arrays of the model file state more than {MAX_UNPACKED_MB:g} MB. DiGiTerra did not read the arrays."
        )
    return None


def loads(data: bytes) -> dict:
    """Build the fitted objects, or refuse and name what the file asked for."""
    import skops.io as sio

    problem = unpacked_problem(data)
    if problem:
        raise ArtifactError(problem)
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
    """A network or TabICL model: its package is installed, and the stored arrays fit the stored settings.

    An array of another shape, or a file opened on an installation without the package, is
    refused here with a message, before any prediction is asked for.
    """
    check = getattr(model, "check_stored_state", None)
    if check is None or not type(model).__module__.startswith("python_scripts.nn."):
        return
    try:
        check()
    except RuntimeError as e:  # PyTorch or tabicl is not installed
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


def _feature_count(obj) -> int | None:
    """The feature count that an estimator states, as scikit-learn compares it with X."""
    width = getattr(obj, "n_features_in_", None)
    if isinstance(width, bool) or not isinstance(width, (int, np_integer())):
        return None
    return int(width) if int(width) > 0 else None


def np_integer():
    import numpy as np

    return np.integer


def _tree_problem(tree, owner=None, parents=()) -> str | None:
    """Problems of one decision tree.

    The compiled prediction code reads X[row, feature] with no bounds check, and the
    feature count inside the tree comes from the file. The limit for a feature index
    is therefore the feature count of the estimator that owns the tree, which
    scikit-learn compares with the width of X in Python before the compiled code
    runs. An ensemble calls its trees without that comparison, so the count of a
    tree's estimator may not exceed the count of the ensemble.
    """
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
    width = _feature_count(owner) if owner is not None else None
    if width is None:
        return "a tree with no estimator that states a feature count"
    if int(tree.n_features) != width:
        return "a tree whose feature count differs from the count of its estimator"
    if getattr(owner, "n_outputs_", int(tree.n_outputs)) != int(tree.n_outputs):
        return "a tree whose output count differs from the count of its estimator"
    for parent in parents:
        # A forest makes one column for each output that it states, for every row.
        stated = getattr(parent, "n_outputs_", None)
        if isinstance(stated, (int, np.integer)) and int(stated) != int(tree.n_outputs):
            return "a tree whose output count differs from the count of its ensemble"
        outer = _feature_count(parent)
        if outer is None or width > outer:
            return "a tree that reads more features than its ensemble has"
    if np.any((feature[inner] < 0) | (feature[inner] >= width)):
        return "a tree that reads a feature the model does not have"
    if np.asarray(tree.value).shape[0] != n:
        return "a tree whose value array does not match its nodes"
    return None


def _hist_nodes_problem(nodes, n_features: int | None, predictor=None, mapper=None) -> str | None:
    import numpy as np

    names = nodes.dtype.names or ()
    if not {"left", "right", "is_leaf", "feature_idx"} <= set(names):
        return "a gradient boosting tree without its node fields"
    if n_features is None:
        return "a gradient boosting tree in a model that states no feature count"
    n = len(nodes)
    if nodes.ndim != 1 or n < 1:
        return "a gradient boosting tree with no node"
    index = np.arange(n)
    inner = nodes["is_leaf"] == 0
    for field in ("left", "right"):
        child = nodes[field].astype(np.int64)
        if np.any((child[inner] <= index[inner]) | (child[inner] >= n)):
            return "a gradient boosting tree with a child index outside the node array"
    features = nodes["feature_idx"][inner].astype(np.int64)
    if np.any((features < 0) | (features >= n_features)):
        return "a gradient boosting tree that reads a feature the model does not have"
    if "is_categorical" in names:
        categorical = inner & (nodes["is_categorical"] != 0)
        if np.any(categorical):
            # A category split reads one row of two bitset tables by index.
            raw = getattr(predictor, "raw_left_cat_bitsets", None)
            rows = int(np.asarray(raw).shape[0]) if raw is not None else 0
            if "bitset_idx" not in names or np.any(nodes["bitset_idx"][categorical].astype(np.int64) >= rows):
                return "a gradient boosting tree with a category split outside its category table"
            marked = np.asarray(getattr(mapper, "is_categorical_", []), dtype=bool)
            known = getattr(mapper, "bin_thresholds_", None)
            if len(marked) != n_features or known is None or len(known) != n_features:
                return "a gradient boosting tree with a category split and no category record"
            if not np.all(marked[nodes["feature_idx"][categorical].astype(np.int64)]):
                return "a gradient boosting tree with a category split on a number feature"
    return None


def _metric_problem(metric, width: int) -> str | None:
    """A distance object keeps optional weight arrays that compiled code reads by feature."""
    import numpy as np

    if metric is None:
        return None
    state = metric.__getstate__()
    vec, mat = np.asarray(state[1]), np.asarray(state[2])
    if vec.size not in (0, width) or (mat.size and mat.shape != (width, width)):
        return "a neighbor tree whose distance weights do not match its features"
    return None


def _neighbor_tree_problem(tree) -> str | None:
    import numpy as np

    data, idx_array, node_data, node_bounds = tree.get_arrays()
    data = np.asarray(data)
    n = int(data.shape[0])
    idx_array = np.asarray(idx_array)
    if len(idx_array) != n or (n and (idx_array.min() < 0 or idx_array.max() >= n)):
        return "a neighbor tree whose row index points outside its rows"
    node_data = np.asarray(node_data)
    nodes = len(node_data)
    start, end = node_data["idx_start"].astype(np.int64), node_data["idx_end"].astype(np.int64)
    if nodes < 1 or np.any((start < 0) | (end > n) | (start > end)):
        return "a neighbor tree whose node points outside its rows"
    # Node i has the children 2i + 1 and 2i + 2. A node that is not marked as a leaf
    # must have both inside the node array.
    inner = np.flatnonzero(node_data["is_leaf"] == 0)
    if len(inner) and 2 * int(inner.max()) + 2 >= nodes:
        return "a neighbor tree with a node whose children are outside the node array"
    bounds = np.asarray(node_bounds)
    if bounds.ndim != 3 or bounds.shape[1] != nodes or bounds.shape[2] != data.shape[1]:
        return "a neighbor tree whose bounds do not match its nodes"
    return _metric_problem(getattr(tree, "dist_metric", None), int(data.shape[1]))


def _libsvm_problem(model) -> str | None:
    """Array sizes that the libsvm prediction code takes from the model without a check."""
    import numpy as np

    vectors = getattr(model, "support_vectors_", None)
    dual = getattr(model, "_dual_coef_", getattr(model, "dual_coef_", None))
    counts = getattr(model, "_n_support", None)
    if vectors is None or dual is None or counts is None:
        return None
    if getattr(model, "_sparse", False) or not isinstance(vectors, np.ndarray) or not isinstance(dual, np.ndarray):
        return "a support vector model with sparse arrays"
    if not isinstance(getattr(model, "kernel", "rbf"), str) or model.kernel == "precomputed":
        return "a support vector model with a kernel that DiGiTerra does not train"
    # libsvm reads the kind of model from `_impl`. The kind is the kind of the class.
    if getattr(model, "_impl", None) != getattr(type(model), "_impl", None):
        return "a support vector model whose kind differs from the kind of its class"
    rows = int(vectors.shape[0])
    counts = np.asarray(counts)
    if counts.ndim != 1 or counts.dtype.kind != "i":
        return "a support vector model whose vector counts do not agree"
    # A classifier counts the vectors of each class. A regressor and the one-class
    # model have one count, in the first place of the array, and two classes in libsvm.
    # libsvm takes the class count from the length of this array, so a regressor and
    # the one-class model have two counts, as a fit gives.
    classes = getattr(model, "_impl", "") in ("c_svc", "nu_svc")
    n_class = len(counts)
    if np.any(counts < 0) or n_class < 2 or (not classes and n_class != 2):
        return "a support vector model whose vector counts do not agree"
    counted = int(np.sum(counts)) if classes else int(counts[0])
    if counted != rows or dual.ndim != 2 or dual.shape != (n_class - 1, rows):
        return "a support vector model whose vector counts do not agree"
    pairs = n_class * (n_class - 1) // 2
    intercept = np.asarray(getattr(model, "_intercept_", getattr(model, "intercept_", [])))
    if intercept.ndim != 1 or len(intercept) != pairs:
        return "a support vector model whose intercepts do not match its classes"
    support = getattr(model, "support_", None)
    if support is None or np.asarray(support).shape != (rows,):
        return "a support vector model whose vector index does not match its vectors"
    for name in ("_probA", "_probB"):
        size = np.asarray(getattr(model, name, [])).size
        if size not in (0, pairs):
            return "a support vector model whose probability arrays do not match its classes"
    if classes and len(np.asarray(getattr(model, "classes_", []))) != n_class:
        return "a support vector model whose classes do not match its vector counts"
    width = _feature_count(model)
    if width is None or vectors.ndim != 2 or int(vectors.shape[1]) != width:
        return "a support vector model whose vectors do not match its features"
    return None


def _centers_problem(model) -> str | None:
    centers = getattr(model, "cluster_centers_", None)
    width = getattr(model, "n_features_in_", None)
    if centers is None or width is None or getattr(centers, "ndim", 0) != 2:
        return None
    if int(centers.shape[1]) != int(width):
        return "a cluster model whose centers do not match its features"
    import numpy as np

    if centers.shape[0] < 1:
        return "a cluster model with no centers"
    if centers.dtype.kind == "f" and not np.all(np.isfinite(centers)):
        return "a cluster model whose centers are not numbers"
    return None


def _linear_problem(model) -> str | None:
    """Coefficients of a linear model that are NaN give an empty prediction for every row."""
    import numpy as np
    from sklearn.linear_model._base import LinearModel

    if not isinstance(model, LinearModel):
        return None
    for name in ("coef_", "intercept_"):
        values = getattr(model, name, None)
        if isinstance(values, (float, np.ndarray)) and np.asarray(values).dtype.kind == "f":
            if not np.all(np.isfinite(np.asarray(values))):
                return "a linear model whose coefficients are not numbers"
    return None


def _boosting_problem(model) -> str | None:
    """The table of trees of a gradient boosting model.

    The compiled code adds the trees of column k to column k of the raw predictions,
    with no bounds check. The raw predictions have one column for a regressor and
    for two classes, and one column for each class otherwise.
    """
    import numpy as np

    try:
        from sklearn.ensemble._gb import BaseGradientBoosting
    except Exception:  # pragma: no cover - scikit-learn is a requirement
        return None
    if not isinstance(model, BaseGradientBoosting) or not hasattr(model, "estimators_"):
        return None
    trees = model.estimators_
    if not isinstance(trees, np.ndarray) or trees.ndim != 2 or trees.dtype != object:
        return "a gradient boosting model whose table of trees is not a table"
    classes = getattr(model, "classes_", None)
    if classes is None:
        columns = 1
    else:
        n_classes = len(np.asarray(classes))
        if n_classes < 2 or getattr(model, "n_classes_", n_classes) != n_classes:
            return "a gradient boosting model whose class counts do not agree"
        columns = 1 if n_classes == 2 else n_classes
        start = getattr(model, "init_", None)
        for name in ("classes_", "class_prior_"):
            stated = getattr(start, name, None)
            if stated is not None and len(np.asarray(stated)) != n_classes:
                return "a gradient boosting model whose first estimate does not match its classes"
    if trees.shape[1] != columns or getattr(model, "n_trees_per_iteration_", columns) != columns:
        return "a gradient boosting model with more or fewer trees per round than its outputs"
    for member in trees.ravel():
        tree = getattr(member, "tree_", None)
        if tree is None or int(tree.n_outputs) != 1:
            return "a gradient boosting model with a member that is not a tree of one output"
    return None


def _use_local_thread_count(model) -> None:
    """Replace the thread count of the file with the count of this computer.

    The k-means models store the thread count of the computer that fitted them, and
    the compiled code allocates by that number.
    """
    if isinstance(getattr(model, "_n_threads", None), (int, np_integer())) and hasattr(model, "cluster_centers_"):
        from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

        model._n_threads = _openmp_effective_n_threads()


def _rows_problem(model) -> str | None:
    """The stored rows of a neighbor model, which compiled distance code reads by feature."""
    import numpy as np

    rows = getattr(model, "_fit_X", None)
    if rows is None:
        return None
    width = _feature_count(model)
    if not isinstance(rows, np.ndarray) or rows.ndim != 2 or width is None or int(rows.shape[1]) != width:
        return "a neighbor model whose stored rows do not match its features"
    return None


def _sparse_problem(matrix) -> str | None:
    """A sparse matrix is read by its index arrays in compiled code."""
    import numpy as np

    kind = getattr(matrix, "format", "")
    if kind in ("csr", "csc"):
        try:
            matrix.check_format(full_check=True)
        except Exception:  # noqa: BLE001 - each failure of the format check is the same finding
            return "a sparse matrix whose index arrays point outside the matrix"
        return None
    if kind == "coo":
        rows, cols = matrix.shape
        r, c = np.asarray(matrix.row), np.asarray(matrix.col)
        if len(r) != len(c) or len(r) != len(matrix.data):
            return "a sparse matrix whose index arrays differ in length"
        if len(r) and (r.min() < 0 or r.max() >= rows or c.min() < 0 or c.max() >= cols):
            return "a sparse matrix whose index arrays point outside the matrix"
        return None
    return "a sparse matrix in a format that DiGiTerra does not write"


def structure_problem(objects) -> str | None:
    """Name the first fitted object whose index arrays point outside themselves, or None.

    The walk covers every object that the fitted objects refer to. The checks apply
    to the kinds of object whose prediction code is compiled and reads by index:
    decision trees (alone or in a forest, a boosting model or the novelty detector),
    histogram gradient boosting trees, KD and ball trees of the neighbor models and
    their stored rows, support vector models, the centers of the k-means family, and
    sparse matrices. The tree arrays of a LightGBM or CatBoost model of the boosting
    add-on are read with the same rules.

    The thread count of a k-means model is set to the count of this computer.

    The check is a list of known cases. It is not a proof that no array of a file
    can end the process: a compiled reader that this list does not name is not
    checked.
    """
    import numpy as np

    from python_scripts.models.addon_boosting import ADDON_CLASSES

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
    try:
        from scipy.sparse import issparse
    except Exception:  # pragma: no cover

        def issparse(_):
            return False

    # First pass: every object, the estimator that owns each tree, and the ensemble
    # that lists each estimator in `estimators_`.
    found: list = []
    owner_of: dict[int, object] = {}
    parents_of: dict[int, list] = {}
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
            return "more objects than a fitted model has"
        if isinstance(obj, np.ndarray):
            if obj.dtype == object:
                stack.extend(obj.ravel().tolist())
            continue
        found.append(obj)
        if isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend(obj)
        elif not (Tree and isinstance(obj, Tree)) and not issparse(obj):
            attributes = getattr(obj, "__dict__", None)
            if isinstance(attributes, dict):
                for name, value in attributes.items():
                    if Tree and isinstance(value, Tree):
                        if owner_of.setdefault(id(value), obj) is not obj:
                            return "a tree that two estimators share"
                    if name == "estimators_":
                        members = [value]
                        while members:
                            member = members.pop()
                            if isinstance(member, np.ndarray):
                                members.extend(member.ravel().tolist())
                            elif isinstance(member, (list, tuple)):
                                members.extend(member)
                            elif member is not None:
                                parents_of.setdefault(id(member), []).append(obj)
                stack.extend(attributes.values())

    for obj in found:
        problem = None
        if Tree and isinstance(obj, Tree):
            owner = owner_of.get(id(obj))
            problem = _tree_problem(obj, owner, parents_of.get(id(owner), ()) if owner is not None else ())
        elif isinstance(obj, ADDON_CLASSES):
            problem = obj.tree_problem()
        elif neighbor_trees and isinstance(obj, neighbor_trees):
            problem = _neighbor_tree_problem(obj)
        elif issparse(obj):
            problem = _sparse_problem(obj)
        elif not isinstance(obj, (dict, list, tuple, set, frozenset)):
            if BaseLibSVM and isinstance(obj, BaseLibSVM):
                problem = _libsvm_problem(obj)
            _use_local_thread_count(obj)
            problem = problem or _centers_problem(obj) or _rows_problem(obj) or _boosting_problem(obj)
            problem = problem or _linear_problem(obj)
            predictors = getattr(obj, "_predictors", None)
            if problem is None and isinstance(predictors, list):
                width = _feature_count(obj)
                mapper = getattr(obj, "_bin_mapper", None)
                for stage in predictors:
                    for predictor in stage if isinstance(stage, (list, tuple)) else [stage]:
                        nodes = getattr(predictor, "nodes", None)
                        if isinstance(nodes, np.ndarray) and nodes.dtype.names:
                            problem = problem or _hist_nodes_problem(nodes, width, predictor, mapper)
                        else:
                            problem = problem or "a gradient boosting tree without its node fields"
        if problem:
            return problem
    return None


def check_structure(objects) -> None:
    """Raise ArtifactError when the fitted objects contain an index outside its array."""
    try:
        problem = structure_problem(objects)
    except Exception as e:
        raise ArtifactError(f"The structure of the fitted objects could not be checked: {e}") from e
    if problem:
        raise ArtifactError(
            f"The model file contains {problem}, which a model trained in DiGiTerra does not have. "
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

    "rows" is the largest row count of an array that contains training rows. For a
    support vector model the array contains the support vectors, a part of the rows.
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

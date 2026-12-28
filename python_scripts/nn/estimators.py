"""Neural network estimators with the scikit-learn interface, trained with PyTorch on the CPU.

The fitted state is the settings, the scaling values and the weights as NumPy arrays.
No PyTorch object is kept on the estimator, so a model file names one type of this
module and contains arrays, and reading the file runs no code from it. The network is
built again from the settings when a prediction is asked for, and the arrays are
copied in after their names and shapes are compared with the built network.

Two networks are defined, after Gorishniy et al. (2021), "Revisiting Deep Learning
Models for Tabular Data": a dense network and a residual network.

Features and regression targets are standardized inside the estimator with the mean
and standard deviation of the fitting rows, whatever scaling the run applied before.
"""

from __future__ import annotations

import contextlib
import math

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.utils.validation import check_is_fitted

from python_scripts.nn import require_torch

# Rows below which the fit uses no validation rows and runs for max_epochs.
MIN_ROWS_FOR_VALIDATION = 20
PREDICT_BATCH = 8192
# Fitting rows below which the fit runs on one thread.
SINGLE_THREAD_ROWS = 5000


def _build_network(torch, architecture: str, n_in: int, n_out: int, n_layers: int, layer_width: int, dropout: float):
    nn = torch.nn
    if architecture == "mlp":
        layers = []
        width_in = n_in
        for _ in range(n_layers):
            layers += [nn.Linear(width_in, layer_width), nn.ReLU(), nn.Dropout(dropout)]
            width_in = layer_width
        layers.append(nn.Linear(width_in, n_out))
        return nn.Sequential(*layers)
    if architecture == "resnet":

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.BatchNorm1d(layer_width)
                self.wide = nn.Linear(layer_width, 2 * layer_width)
                self.narrow = nn.Linear(2 * layer_width, layer_width)
                self.drop = nn.Dropout(dropout)

            def forward(self, x):
                z = self.wide(self.norm(x))
                z = self.drop(torch.relu(z))
                return x + self.drop(self.narrow(z))

        class ResNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.first = nn.Linear(n_in, layer_width)
                self.blocks = nn.Sequential(*[Block() for _ in range(n_layers)])
                self.norm = nn.BatchNorm1d(layer_width)
                self.head = nn.Linear(layer_width, n_out)

            def forward(self, x):
                return self.head(torch.relu(self.norm(self.blocks(self.first(x)))))

        return ResNet()
    raise ValueError(f"Unknown network architecture {architecture!r}.")


@contextlib.contextmanager
def _deterministic(torch):
    """PyTorch's deterministic mode for the length of one fit, then the earlier setting."""
    before = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before)


@contextlib.contextmanager
def _threads(torch, n_rows: int):
    """One thread for a small fit, where starting several threads for each batch costs more time than it saves."""
    before = torch.get_num_threads()
    if n_rows < SINGLE_THREAD_ROWS:
        torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(before)


class _TorchTabular(BaseEstimator):
    """Shared fit and predict of the network estimators. Not used directly."""

    _architecture = ""
    _is_classifier = False

    def __init__(
        self,
        n_layers=3,
        layer_width=128,
        dropout=0.1,
        learning_rate=0.001,
        weight_decay=0.01,
        batch_size="auto",
        max_epochs=300,
        patience=30,
        validation_fraction=0.15,
        random_state=None,
    ):
        self.n_layers = n_layers
        self.layer_width = layer_width
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    # -- settings ---------------------------------------------------------------

    def _check_settings(self) -> None:
        def whole(name, low):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < low:
                raise ValueError(f"{name} must be a whole number of {low} or more. The value is {value!r}.")

        whole("n_layers", 1)
        whole("layer_width", 1)
        whole("max_epochs", 1)
        whole("patience", 1)
        if not 0 <= float(self.dropout) < 1:
            raise ValueError(f"dropout must be at least 0 and below 1. The value is {self.dropout!r}.")
        if not float(self.learning_rate) > 0:
            raise ValueError(f"learning_rate must be above 0. The value is {self.learning_rate!r}.")
        if float(self.weight_decay) < 0:
            raise ValueError(f"weight_decay must be 0 or more. The value is {self.weight_decay!r}.")
        if not 0 < float(self.validation_fraction) < 1:
            raise ValueError(
                f"validation_fraction must be above 0 and below 1. The value is {self.validation_fraction!r}."
            )
        if self.batch_size != "auto":
            whole("batch_size", 1)

    def _batch_size(self, n_rows: int) -> int:
        if self.batch_size == "auto":
            return int(min(256, max(16, n_rows // 10)))
        return int(self.batch_size)

    def _build(self, torch, n_in: int, n_out: int):
        return _build_network(
            torch, self._architecture, n_in, n_out, int(self.n_layers), int(self.layer_width), float(self.dropout)
        )

    # -- fit --------------------------------------------------------------------

    def _fit_arrays(self, X: np.ndarray, target: np.ndarray, n_out: int, stratify=None):
        torch = require_torch()
        self._check_settings()
        seed = self.random_state
        if seed is None:
            seed = int(np.random.SeedSequence().generate_state(1)[0])
        seed = int(seed) % (2**31 - 1)
        rng = np.random.RandomState(seed)

        n_rows = X.shape[0]
        order = rng.permutation(n_rows)
        n_val = int(round(n_rows * float(self.validation_fraction)))
        use_validation = n_rows >= MIN_ROWS_FOR_VALIDATION and n_val >= 2
        if use_validation and stratify is not None:
            # Every class keeps at least one fitting row; a class with one row has no validation row.
            val_rows = []
            for label in np.unique(stratify):
                members = order[stratify[order] == label]
                take = min(len(members) - 1, int(round(len(members) * float(self.validation_fraction))))
                val_rows.extend(members[: max(take, 0)])
            val_idx = np.array(sorted(val_rows), dtype=int)
            use_validation = len(val_idx) >= 2
        elif use_validation:
            val_idx = np.sort(order[:n_val])
        if use_validation:
            mask = np.ones(n_rows, dtype=bool)
            mask[val_idx] = False
            fit_idx = np.flatnonzero(mask)
        else:
            fit_idx, val_idx = np.arange(n_rows), np.array([], dtype=int)

        self.x_mean_ = X[fit_idx].mean(axis=0).astype(np.float32)
        scale = X[fit_idx].std(axis=0)
        self.x_scale_ = np.where(scale > 0, scale, 1.0).astype(np.float32)
        Xs = (X - self.x_mean_) / self.x_scale_

        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        with _deterministic(torch), _threads(torch, len(fit_idx)):
            net = self._build(torch, X.shape[1], n_out)
            optimizer = torch.optim.AdamW(
                net.parameters(), lr=float(self.learning_rate), weight_decay=float(self.weight_decay)
            )
            loss_fn = torch.nn.CrossEntropyLoss() if self._is_classifier else torch.nn.MSELoss()
            target_type = torch.long if self._is_classifier else torch.float32
            X_fit = torch.as_tensor(Xs[fit_idx], dtype=torch.float32)
            y_fit = torch.as_tensor(target[fit_idx], dtype=target_type)
            X_val = torch.as_tensor(Xs[val_idx], dtype=torch.float32)
            y_val = torch.as_tensor(target[val_idx], dtype=target_type)
            batch = self._batch_size(len(fit_idx))
            # Batch normalization needs two rows or more in a batch, so a last batch of one row is left out.
            drop_single = any(isinstance(m, torch.nn.BatchNorm1d) for m in net.modules())

            best_loss, best_epoch, best_state = math.inf, 0, None
            history = []
            for epoch in range(1, int(self.max_epochs) + 1):
                net.train()
                shuffled = torch.randperm(len(fit_idx), generator=generator)
                total, seen = 0.0, 0
                for start in range(0, len(fit_idx), batch):
                    rows = shuffled[start : start + batch]
                    if drop_single and len(rows) < 2:
                        continue
                    optimizer.zero_grad()
                    loss = loss_fn(net(X_fit[rows]), y_fit[rows])
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach()) * len(rows)
                    seen += len(rows)
                train_loss = total / max(seen, 1)
                if not math.isfinite(train_loss):
                    raise ValueError(
                        "The network loss stopped being a finite number during the fit. "
                        "A smaller learning_rate usually corrects this."
                    )
                if use_validation:
                    net.eval()
                    with torch.no_grad():
                        val_loss = float(loss_fn(net(X_val), y_val))
                    history.append((epoch, train_loss, val_loss))
                    if val_loss < best_loss - 1e-9:
                        best_loss, best_epoch = val_loss, epoch
                        best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                    elif epoch - best_epoch >= int(self.patience):
                        break
                else:
                    history.append((epoch, train_loss, float("nan")))
            if best_state is not None:
                net.load_state_dict(best_state)
            else:
                best_epoch = len(history)

        self.weights_ = {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}
        self.n_features_in_ = int(X.shape[1])
        self.n_network_outputs_ = int(n_out)
        self.n_epochs_ = len(history)
        self.best_epoch_ = int(best_epoch)
        self.validation_rows_ = int(len(val_idx))
        self.history_ = np.asarray(history, dtype=np.float64).reshape(-1, 3)
        self._net = None
        return self

    # -- prediction ---------------------------------------------------------------

    def __getstate__(self):
        state = super().__getstate__()
        state.pop("_net", None)
        return state

    def _network(self):
        """The network with the stored weights, built once for each loaded estimator."""
        net = getattr(self, "_net", None)
        if net is not None:
            return net
        torch = require_torch()
        self._check_settings()
        net = self._build(torch, int(self.n_features_in_), int(self.n_network_outputs_))
        expected = net.state_dict()
        stored = self.weights_
        if not isinstance(stored, dict) or set(stored) != set(expected):
            raise ValueError("The stored network weights do not match the network that the settings describe.")
        state = {}
        for name, tensor in expected.items():
            array = np.asarray(stored[name])
            if array.dtype.kind not in "fiu" or tuple(array.shape) != tuple(tensor.shape):
                raise ValueError(
                    f"The stored network weights do not match the network that the settings describe ({name})."
                )
            if array.dtype.kind == "f" and not np.isfinite(array).all():
                raise ValueError(f"The stored network weights contain a value that is not a finite number ({name}).")
            state[name] = torch.as_tensor(array.copy(), dtype=tensor.dtype)
        for name in ("x_mean_", "x_scale_"):
            array = np.asarray(getattr(self, name))
            if array.shape != (int(self.n_features_in_),) or not np.isfinite(array).all():
                raise ValueError(f"The stored scaling values do not match the number of features ({name}).")
        net.load_state_dict(state)
        net.eval()
        self._net = net
        return net

    def check_stored_state(self) -> None:
        """Raise ValueError when the stored arrays do not fit the settings. Used after a model file is read."""
        check_is_fitted(self, "weights_")
        self._net = None
        self._network()

    def _forward(self, X) -> np.ndarray:
        check_is_fitted(self, "weights_")
        torch = require_torch()
        X = _as_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"The network was fitted with {self.n_features_in_} features, and X has {X.shape[1]}.")
        net = self._network()
        Xs = (X - self.x_mean_) / self.x_scale_
        out = []
        with torch.no_grad():
            for start in range(0, len(Xs), PREDICT_BATCH):
                out.append(net(torch.as_tensor(Xs[start : start + PREDICT_BATCH], dtype=torch.float32)).numpy())
        if not out:
            return np.zeros((0, self.n_network_outputs_), dtype=np.float32)
        return np.concatenate(out, axis=0)


def _as_matrix(X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"X must have two dimensions, and this X has {X.ndim}.")
    if not np.isfinite(X).all():
        raise ValueError("X has a missing or infinite value, and the network takes finite numbers.")
    return X


class _TorchRegressor(RegressorMixin, _TorchTabular):
    def fit(self, X, y):
        X = _as_matrix(X)
        y = np.asarray(y, dtype=np.float64)
        self.single_target_ = y.ndim == 1
        y2 = y.reshape(len(y), -1)
        if len(y2) != len(X):
            raise ValueError(f"X has {len(X)} rows and y has {len(y2)}.")
        if not np.isfinite(y2).all():
            raise ValueError("y has a missing or infinite value.")
        self.y_mean_ = y2.mean(axis=0)
        scale = y2.std(axis=0)
        self.y_scale_ = np.where(scale > 0, scale, 1.0)
        target = ((y2 - self.y_mean_) / self.y_scale_).astype(np.float32)
        return self._fit_arrays(X, target, y2.shape[1])

    def predict(self, X):
        out = self._forward(X).astype(np.float64) * self.y_scale_ + self.y_mean_
        return out[:, 0] if self.single_target_ else out


class _TorchClassifier(ClassifierMixin, _TorchTabular):
    _is_classifier = True

    def fit(self, X, y):
        X = _as_matrix(X)
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim != 1:
            raise ValueError("The network classifier takes one target column.")
        if len(y) != len(X):
            raise ValueError(f"X has {len(X)} rows and y has {len(y)}.")
        self.classes_, codes = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("The target has one class, and a classifier needs two or more.")
        return self._fit_arrays(X, codes.astype(np.int64), len(self.classes_), stratify=codes)

    def predict_proba(self, X):
        logits = self._forward(X).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self._forward(X), axis=1)]


class TorchMLPRegressor(_TorchRegressor):
    """Dense network for regression: linear layers with ReLU and dropout."""

    _architecture = "mlp"


class TorchMLPClassifier(_TorchClassifier):
    """Dense network for classification: linear layers with ReLU and dropout."""

    _architecture = "mlp"


class TorchResNetRegressor(_TorchRegressor):
    """Residual network for regression: blocks with batch normalization and a skip connection."""

    _architecture = "resnet"


class TorchResNetClassifier(_TorchClassifier):
    """Residual network for classification: blocks with batch normalization and a skip connection."""

    _architecture = "resnet"


ESTIMATOR_TYPES = tuple(
    f"{cls.__module__}.{cls.__name__}"
    for cls in (TorchMLPRegressor, TorchMLPClassifier, TorchResNetRegressor, TorchResNetClassifier)
)

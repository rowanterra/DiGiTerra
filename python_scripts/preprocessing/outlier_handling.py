"""Outlier detection and handling utilities for DiGiTerra."""

from contextvars import ContextVar

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

# The capping bounds of the last call, for the pipeline to store with the model.
_CAP_BOUNDS: ContextVar = ContextVar("digiterra_cap_bounds", default=None)


def get_cap_bounds() -> dict | None:
    """Bounds that the last capping call applied: {"lower": {column: value}, "upper": {column: value}}."""
    return _CAP_BOUNDS.get()


def apply_cap_bounds(frame: pd.DataFrame, bounds: dict | None) -> tuple[pd.DataFrame, int]:
    """Clip frame to stored capping bounds. Return the clipped frame and the count of changed cells.

    Inference calls this with the bounds of the training run, so a new row gets the
    same limits as the training and test rows.
    """
    if not bounds:
        return frame, 0
    columns = [c for c in bounds.get("lower", {}) if c in frame.columns]
    if not columns:
        return frame, 0
    lower = pd.Series({c: bounds["lower"][c] for c in columns}, dtype=float)
    upper = pd.Series({c: bounds["upper"][c] for c in columns}, dtype=float)
    out = frame.copy()
    values = out[columns].astype(float)
    clipped = values.clip(lower=lower, upper=upper, axis=1)
    changed = int(((clipped != values) & values.notna()).to_numpy().sum())
    out[columns] = clipped
    return out, changed


def _is_binary(col: pd.Series) -> bool:
    """True for a column whose non-missing values are all 0 or 1 (a one-hot or flag)."""
    vals = pd.unique(col.dropna())
    return len(vals) <= 2 and all(v in (0, 1, 0.0, 1.0, True, False) for v in vals)


def binary_columns(frame: pd.DataFrame) -> list:
    """The columns of 0 and 1, such as the encoded categories. Read before scaling: a scaled 0 is not 0."""
    return [c for c in frame.columns if _is_binary(frame[c])]


def apply_outlier_handling(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series | None = None,
    method: str = "none",
    action: str = "remove",
    seed: int = 42,
    binary: list | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Apply outlier detection and handling to training and test data.

    Args:
        X_train: Training features
        X_test: Test features
        y_train: Training target (optional, not used for detection)
        method: Detection method ('IQR', 'IsolationForest', 'LocalOutlierFactor', 'ZScore', or 'none')
        action: Action to take ('remove' or 'cap')
        binary: The columns that binary_columns found before scaling. Without it, X_train is read,
            which is right for features that are not scaled.

    Returns:
        Tuple of (X_train_processed, X_test_processed, outlier_mask)
        outlier_mask is True for inliers, False for outliers
    """
    _CAP_BOUNDS.set(None)
    if method == "none" or method is None:
        return X_train, X_test, np.ones(len(X_train), dtype=bool)

    outlier_mask = np.ones(len(X_train), dtype=bool)

    # The per-column rules read only columns that carry a spread. A one-hot or
    # other binary column has Q1 = Q3 = 0 for any category under 25 percent, so
    # the IQR rule called every row of that category an outlier and removed the
    # category from training (pipeline review of 2026-09-24). Binary columns are
    # skipped by the IQR and z-score rules; the model-based rules see every column.
    skipped = set(binary_columns(X_train) if binary is None else binary)
    spread = [c for c in X_train.columns if c not in skipped]
    X_spread = X_train[spread]

    if method == "IQR":
        # Interquartile Range method
        Q1 = X_spread.quantile(0.25)
        Q3 = X_spread.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        # Mark outliers (any feature outside bounds)
        outlier_mask = ((X_spread >= lower_bound) & (X_spread <= upper_bound)).all(axis=1) if spread else outlier_mask

    elif method == "ZScore":
        # Z-Score method (3 sigma rule)
        mean = X_spread.mean()
        std = X_spread.std().replace(0, np.nan)
        z_scores = np.abs((X_spread - mean) / std).fillna(0)
        # Mark as outlier if any feature has |z| > 3
        outlier_mask = (z_scores < 3).all(axis=1) if spread else outlier_mask

    elif method == "IsolationForest":
        iso_forest = IsolationForest(contamination=0.1, random_state=seed)
        outlier_labels = iso_forest.fit_predict(X_train)
        outlier_mask = outlier_labels == 1  # 1 = inlier, -1 = outlier

    elif method == "LocalOutlierFactor":
        lof = LocalOutlierFactor(contamination=0.1, n_neighbors=20)
        outlier_labels = lof.fit_predict(X_train)
        outlier_mask = outlier_labels == 1  # 1 = inlier, -1 = outlier

    else:
        raise ValueError(f"Unknown outlier detection method: {method}")

    # Apply action
    if action == "remove":
        X_train_processed = X_train[outlier_mask].copy()
        # For test set, we don't remove outliers (they're new data)
        # But we can cap them if needed
        X_test_processed = X_test.copy()
    elif action == "cap":
        # Cap outliers at bounds
        if method == "IQR":
            Q1 = X_train.quantile(0.25)
            Q3 = X_train.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
        elif method == "ZScore":
            mean = X_train.mean()
            std = X_train.std()
            lower_bound = mean - 3 * std
            upper_bound = mean + 3 * std
        else:
            # For IsolationForest and LOF, use percentiles
            lower_bound = X_train.quantile(0.01)
            upper_bound = X_train.quantile(0.99)

        # Binary columns keep their values: clipping a one-hot to [0, 0] would erase it.
        lower_bound = lower_bound.drop([c for c in lower_bound.index if c not in spread], errors="ignore")
        upper_bound = upper_bound.drop([c for c in upper_bound.index if c not in spread], errors="ignore")
        X_train_processed = X_train.copy()
        X_train_processed[spread] = X_train_processed[spread].clip(lower=lower_bound, upper=upper_bound, axis=1)
        _CAP_BOUNDS.set(
            {
                "lower": {str(c): float(lower_bound[c]) for c in spread},
                "upper": {str(c): float(upper_bound[c]) for c in spread},
            }
        )

        X_test_processed = X_test.copy()
        X_test_processed[spread] = X_test_processed[spread].clip(lower=lower_bound, upper=upper_bound, axis=1)
    else:
        raise ValueError(f"Unknown action: {action}")

    return X_train_processed, X_test_processed, outlier_mask

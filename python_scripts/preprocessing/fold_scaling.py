"""Hyperparameter searches that fit the scalers of the run inside each of their folds.

A run fits the scalers on all of its training rows and gives the scaled rows to the
search. The search then divides these rows into folds, so the scaler had read the rows
that a fold scores. Here each fold fits a scaler of the same kind on its own training
rows and applies it to the rows that it scores. The target scaler is treated the same
way, and each prediction is converted back before it is scored.

The scaler of a fold is fitted on values that the scaler of the run has already
changed. For the standard, robust, and min-max scalers this gives the same values as a
scaler fitted on the unscaled training rows of the fold, because one linear scaler
cancels the other. Two cases differ slightly. A column with no spread in the training
rows of a fold keeps the unit of the run, and the quantile scaler places a value
between two training rows with the resolution of one rank.

The search result has the form of a scikit-learn search. ``best_estimator_`` is the
plain model, fitted on the training rows as the run scaled them, and the names of the
settings have no prefix.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if


def _model_has(name: str):
    def check(self):
        getattr(getattr(self, "estimator_", self.estimator), name)
        return True

    return check


class ScaledInFold(BaseEstimator):
    """A model with scalers that are fitted together with it.

    set_params passes every name other than the three below to the model, so a search
    names the settings of the model without a prefix.
    """

    _OWN = ("estimator", "x_scaler", "y_scaler")

    def __init__(self, estimator, x_scaler=None, y_scaler=None):
        self.estimator = estimator
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler

    def set_params(self, **params):
        own = {name: value for name, value in params.items() if name in self._OWN}
        if own:
            super().set_params(**own)
        settings = {name: value for name, value in params.items() if name not in self._OWN}
        if settings:
            self.estimator.set_params(**settings)
        return self

    def _scaled(self, X):
        if self.x_scaler is None:
            return X
        values = self.x_scaler_.transform(X)
        return pd.DataFrame(values, index=X.index, columns=X.columns) if isinstance(X, pd.DataFrame) else values

    def fit(self, X, y):
        if self.x_scaler is not None:
            self.x_scaler_ = clone(self.x_scaler).fit(X)
        self.one_target_ = np.ndim(y) == 1
        if self.y_scaler is not None:
            values = np.asarray(y, dtype=float)
            values = values.reshape(-1, 1) if self.one_target_ else values
            self.y_scaler_ = clone(self.y_scaler).fit(values)
            y = self.y_scaler_.transform(values)
            y = y.ravel() if self.one_target_ else y
        self.estimator_ = clone(self.estimator).fit(self._scaled(X), y)
        return self

    def predict(self, X):
        found = self.estimator_.predict(self._scaled(X))
        if self.y_scaler is None:
            return found
        values = np.asarray(found, dtype=float)
        values = self.y_scaler_.inverse_transform(values.reshape(-1, 1) if values.ndim == 1 else values)
        return values.ravel() if self.one_target_ else values

    @available_if(_model_has("predict_proba"))
    def predict_proba(self, X):
        return self.estimator_.predict_proba(self._scaled(X))

    @available_if(_model_has("decision_function"))
    def decision_function(self, X):
        return self.estimator_.decision_function(self._scaled(X))

    @property
    def classes_(self):
        return self.estimator_.classes_

    def __sklearn_tags__(self):
        return get_tags(self.estimator)


class _KeepsThePlainModel:
    """A search over a ScaledInFold whose best_estimator_ is the model without the wrapper."""

    def fit(self, X, y=None, **options):
        refit = self.refit
        self.refit = False
        try:
            super().fit(X, y, **options)
        finally:
            self.refit = refit
        # The refit of scikit-learn, with the plain model: X already has the scaling of the run.
        started = time.time()
        self.best_estimator_ = clone(self.estimator.estimator).set_params(**clone(self.best_params_, safe=False))
        self.best_estimator_.fit(X, y)
        self.refit_time_ = time.time() - started
        if hasattr(self.best_estimator_, "feature_names_in_"):
            self.feature_names_in_ = self.best_estimator_.feature_names_in_
        return self


class FoldScaledGridSearchCV(_KeepsThePlainModel, GridSearchCV):
    pass


class FoldScaledRandomizedSearchCV(_KeepsThePlainModel, RandomizedSearchCV):
    pass


try:
    from skopt import BayesSearchCV
except ImportError:  # apply_hyperparameter_search then uses the randomized search.
    pass
else:

    class FoldScaledBayesSearchCV(_KeepsThePlainModel, BayesSearchCV):
        pass


def fold_scalers(x_scaler: str | None, y_scaler: str | None):
    """Unfitted scalers for the folds from the scaler kinds of the run, each None without scaling.

    The logarithm of a target is taken row by row, so it needs no fit in a fold. The search
    receives the logarithm, and only the scaler after it is fitted again.
    """
    from python_scripts.preprocessing.target_transform import LOG_PREFIX
    from python_scripts.preprocessing.utilities import _get_scaler

    return _get_scaler(x_scaler), _get_scaler((y_scaler or "none").lower().removeprefix(LOG_PREFIX))

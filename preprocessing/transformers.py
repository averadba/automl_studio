"""Custom scikit-learn compatible transformers.

All learned state (category frequencies, clip bounds, shifts) is set in
``fit`` and therefore only ever learned from training data when used in a
Pipeline evaluated with cross-validation.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PowerTransformer

RARE_LABEL = "__rare__"
MISSING_LABEL = "__missing__"


def _to_frame(X, columns: Optional[List[str]] = None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(X, columns=columns)


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Replace categories whose training frequency is below ``min_frequency`` with a shared label."""

    def __init__(self, min_frequency: float = 0.01) -> None:
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        X = _to_frame(X)
        self.columns_ = list(X.columns)
        self.keep_: Dict[str, set] = {}
        for c in X.columns:
            freq = X[c].astype(str).value_counts(normalize=True)
            self.keep_[c] = set(freq[freq >= self.min_frequency].index)
        return self

    def transform(self, X):
        X = _to_frame(X, self.columns_).copy()
        for c in self.columns_:
            s = X[c].astype(object)
            mask = s.notna() & ~s.astype(str).isin(self.keep_[c])
            X[c] = s.where(~mask, RARE_LABEL)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode each category by its relative frequency in the training data (unseen -> 0)."""

    def fit(self, X, y=None):
        X = _to_frame(X)
        self.columns_ = list(X.columns)
        self.maps_ = {c: X[c].astype(str).value_counts(normalize=True).to_dict() for c in X.columns}
        return self

    def transform(self, X):
        X = _to_frame(X, self.columns_)
        out = np.column_stack([X[c].astype(str).map(self.maps_[c]).fillna(0.0).to_numpy(float) for c in self.columns_])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_freq" for c in self.columns_], dtype=object)


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Winsorize numeric columns using bounds learned on training data (IQR or percentile)."""

    def __init__(self, method: str = "iqr", factor: float = 1.5, lower_pct: float = 0.01, upper_pct: float = 0.99):
        self.method = method
        self.factor = factor
        self.lower_pct = lower_pct
        self.upper_pct = upper_pct

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        if self.method == "iqr":
            q1, q3 = np.nanpercentile(X, 25, axis=0), np.nanpercentile(X, 75, axis=0)
            iqr = q3 - q1
            self.lower_, self.upper_ = q1 - self.factor * iqr, q3 + self.factor * iqr
        else:
            self.lower_ = np.nanpercentile(X, self.lower_pct * 100, axis=0)
            self.upper_ = np.nanpercentile(X, self.upper_pct * 100, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class LogTransformer(BaseEstimator, TransformerMixin):
    """log1p with a per-column shift learned on training data so values stay positive."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        mins = np.nanmin(X, axis=0)
        self.shift_ = np.where(mins < 0, -mins, 0.0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float) + self.shift_
        return np.log1p(np.clip(X, 0, None))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class SafeBoxCox(BaseEstimator, TransformerMixin):
    """Box-Cox requires strictly positive data; shift by a training-derived offset first."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        mins = np.nanmin(X, axis=0)
        self.shift_ = np.where(mins <= 0, 1.0 - mins, 0.0)
        self.pt_ = PowerTransformer(method="box-cox").fit(X + self.shift_)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float) + self.shift_
        return self.pt_.transform(np.clip(X, 1e-9, None))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else
                          [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class DateFeatureExtractor(BaseEstimator, TransformerMixin):
    """Expand datetime columns into year, month, day of week and day of year (stateless)."""

    PARTS = ("year", "month", "dayofweek", "dayofyear")

    def fit(self, X, y=None):
        self.columns_ = list(_to_frame(X).columns)
        return self

    def transform(self, X):
        X = _to_frame(X, self.columns_)
        out = {}
        for c in self.columns_:
            d = pd.to_datetime(X[c], errors="coerce")
            for p in self.PARTS:
                out[f"{c}_{p}"] = getattr(d.dt, p).astype(float)
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_{p}" for c in self.columns_ for p in self.PARTS], dtype=object)


class ToString(BaseEstimator, TransformerMixin):
    """Cast categorical inputs to strings so mixed-type columns encode consistently."""

    def fit(self, X, y=None):
        self.columns_ = list(_to_frame(X).columns)
        return self

    def transform(self, X):
        X = _to_frame(X, self.columns_)
        return X.apply(lambda s: s.where(s.isna(), s.astype(str))).astype(object)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)

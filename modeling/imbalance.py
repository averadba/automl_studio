"""Class-imbalance handling inside the model pipeline.

Resamplers are steps of an ``imblearn`` Pipeline, which applies ``fit_resample``
only while fitting. Validation folds, the holdout test set and future scoring
data are therefore never resampled.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from preprocessing.pipeline import PrepConfig, build_preprocessor

METHODS = ["none", "class_weight", "random_oversample", "random_undersample", "smote", "smotenc"]
LABELS = {"none": "No adjustment", "class_weight": "Class weights (balanced)", "random_oversample": "Random oversampling",
          "random_undersample": "Random undersampling", "smote": "SMOTE", "smotenc": "SMOTENC (mixed types)"}
RESAMPLING = {"random_oversample", "random_undersample", "smote", "smotenc"}


class PrepStep(BaseEstimator, TransformerMixin):
    """Wraps the preprocessing Pipeline as one step (imblearn pipelines cannot nest Pipelines)."""

    def __init__(self, pipeline=None) -> None:
        self.pipeline = pipeline

    def fit(self, X, y=None):
        from sklearn.base import clone

        self.pipeline_ = clone(self.pipeline).fit(X, y)
        return self

    def transform(self, X):
        return self.pipeline_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.pipeline_.get_feature_names_out()


class FrameImputer(BaseEstimator, TransformerMixin):
    """Minimal imputation keeping a DataFrame so SMOTENC can see categorical columns.

    Numeric -> training median, categorical -> training mode (as strings), datetime -> int64 nanoseconds.
    """

    def __init__(self, numeric: Optional[List[str]] = None, categorical: Optional[List[str]] = None,
                 datetime: Optional[List[str]] = None) -> None:
        self.numeric = numeric
        self.categorical = categorical
        self.datetime = datetime

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.fill_: Dict[str, Any] = {}
        for c in self.numeric or []:
            self.fill_[c] = float(pd.to_numeric(X[c], errors="coerce").median())
        for c in self.categorical or []:
            mode = X[c].dropna().astype(str).mode()
            self.fill_[c] = mode.iloc[0] if len(mode) else "__missing__"
        for c in self.datetime or []:
            self.fill_[c] = float(pd.to_datetime(X[c]).dropna().astype("int64").median())
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in self.numeric or []:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(self.fill_[c]).astype(float)
        for c in self.categorical or []:
            X[c] = X[c].where(X[c].isna(), X[c].astype(str)).fillna(self.fill_[c]).astype(object)
        for c in self.datetime or []:
            d = pd.to_datetime(X[c])
            X[c] = d.astype("int64").where(d.notna(), np.nan).astype(float).fillna(self.fill_[c])
        return X


def make_sampler(method: str, seed: int, categorical: Optional[List[str]] = None):
    from imblearn.over_sampling import SMOTE, SMOTENC, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler

    if method == "random_oversample":
        return RandomOverSampler(random_state=seed)
    if method == "random_undersample":
        return RandomUnderSampler(random_state=seed)
    if method == "smote":
        return SMOTE(random_state=seed)
    if method == "smotenc":
        if not categorical:
            raise ValueError("SMOTENC needs at least one categorical feature; use SMOTE instead.")
        return SMOTENC(categorical_features=categorical, random_state=seed)
    raise ValueError(f"Unknown resampling method {method}")


def build_model_pipeline(prep: PrepConfig, groups: Dict[str, List[str]], estimator, method: str = "none",
                         seed: int = 42):
    """Pipeline = [preprocessing] + [optional resampler, fit-time only] + estimator."""
    pre = build_preprocessor(prep, groups)
    if method not in RESAMPLING:
        return Pipeline([("prep", pre), ("model", estimator)])
    from imblearn.pipeline import Pipeline as ImbPipeline

    pre = PrepStep(pre)
    if method == "smotenc":
        imputer = FrameImputer(groups.get("numeric"), groups.get("categorical"), groups.get("datetime"))
        return ImbPipeline([("impute", imputer), ("sampler", make_sampler(method, seed, groups.get("categorical"))),
                            ("prep", pre), ("model", estimator)])
    return ImbPipeline([("prep", pre), ("sampler", make_sampler(method, seed)), ("model", estimator)])


def resampled_distribution(X: pd.DataFrame, y: np.ndarray, prep: PrepConfig, groups: Dict[str, List[str]],
                           method: str, seed: int = 42) -> pd.DataFrame:
    """Class counts in the training partition before and after the chosen adjustment."""
    before = pd.Series(y).value_counts().sort_index()
    if method not in RESAMPLING:
        after = before
    elif method == "smotenc":
        imp = FrameImputer(groups.get("numeric"), groups.get("categorical"), groups.get("datetime")).fit(X)
        _, y_res = make_sampler(method, seed, groups.get("categorical")).fit_resample(imp.transform(X), y)
        after = pd.Series(y_res).value_counts().sort_index()
    else:
        Xt = build_preprocessor(prep, groups).fit_transform(X)
        _, y_res = make_sampler(method, seed).fit_resample(Xt, y)
        after = pd.Series(y_res).value_counts().sort_index()
    return pd.DataFrame({"class": before.index, "original": before.values,
                         "adjusted": after.reindex(before.index).fillna(0).astype(int).values})

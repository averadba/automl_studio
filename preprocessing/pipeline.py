"""Preprocessing configuration and pipeline construction.

Two layers:

1. :func:`apply_dataset_operations` — deterministic row-wise operations
   (exclude, rename, type casts, duplicate removal, engineered features).
   They learn nothing from the data and are safe to apply before splitting.
2. :func:`build_preprocessor` — every *learned* step (imputation, rare-category
   grouping, outlier bounds, encoding, scaling, power transforms, PCA) inside a
   scikit-learn ``ColumnTransformer`` that is fitted on training folds only.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (MinMaxScaler, OneHotEncoder, OrdinalEncoder, PowerTransformer, RobustScaler,
                                   StandardScaler)

from preprocessing.transformers import (DateFeatureExtractor, FrequencyEncoder, LogTransformer, OutlierClipper,
                                        RareCategoryGrouper, SafeBoxCox, ToString)

NUMERIC_IMPUTERS = ["median", "mean", "most_frequent", "constant"]
CATEGORICAL_IMPUTERS = ["most_frequent", "constant"]
ENCODERS = ["onehot", "ordinal", "frequency"]
SCALERS = ["none", "standard", "minmax", "robust"]
TRANSFORMS = ["none", "log", "yeo-johnson", "box-cox"]
OUTLIER_METHODS = ["none", "iqr", "percentile"]
FEATURE_OPS = ["ratio", "product", "difference", "sum"]
CAST_TYPES = ["numeric", "categorical", "datetime"]


@dataclass
class EngineeredFeature:
    """A row-wise feature computed from two numeric columns (no code evaluation)."""

    name: str
    op: str
    left: str
    right: str


@dataclass
class PrepConfig:
    """Serializable preprocessing configuration stored with each experiment."""

    exclude: List[str] = field(default_factory=list)
    rename: Dict[str, str] = field(default_factory=dict)
    casts: Dict[str, str] = field(default_factory=dict)
    drop_duplicates: bool = False
    engineered: List[EngineeredFeature] = field(default_factory=list)
    numeric_imputer: str = "median"
    numeric_fill_value: float = 0.0
    add_missing_indicators: bool = False
    categorical_imputer: str = "most_frequent"
    categorical_fill_value: str = "__missing__"
    rare_min_frequency: float = 0.0
    outlier_method: str = "none"
    encoder: str = "onehot"
    max_onehot_categories: int = 30
    scaler: str = "standard"
    transform: str = "none"
    pca_components: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PrepConfig":
        d = dict(d)
        d["engineered"] = [EngineeredFeature(**e) for e in d.get("engineered", [])]
        return cls(**d)

    def describe(self) -> List[str]:
        """Plain-language list of steps for previews and reports."""
        steps = []
        if self.exclude:
            steps.append(f"Exclude {len(self.exclude)} column(s): {', '.join(self.exclude)}")
        if self.rename:
            steps.append("Rename: " + ", ".join(f"{k} → {v}" for k, v in self.rename.items()))
        if self.casts:
            steps.append("Cast types: " + ", ".join(f"{k} → {v}" for k, v in self.casts.items()))
        if self.drop_duplicates:
            steps.append("Remove duplicate records (before splitting; deterministic)")
        for e in self.engineered:
            steps.append(f"Engineer `{e.name}` = {e.left} {e.op} {e.right}")
        steps.append(f"Numeric imputation: {self.numeric_imputer}" + (" + missing indicators" if self.add_missing_indicators else ""))
        if self.outlier_method != "none":
            steps.append(f"Clip outliers using {self.outlier_method} bounds learned on training data")
        if self.transform != "none":
            steps.append(f"Distribution transform: {self.transform}")
        if self.scaler != "none":
            steps.append(f"Scaling: {self.scaler}")
        steps.append(f"Categorical imputation: {self.categorical_imputer}")
        if self.rare_min_frequency > 0:
            steps.append(f"Group categories below {self.rare_min_frequency:.1%} training frequency")
        steps.append(f"Categorical encoding: {self.encoder}")
        steps.append("Datetime columns expanded to year / month / day-of-week / day-of-year")
        if self.pca_components:
            steps.append(f"PCA to {self.pca_components} components")
        steps.append("All learned steps are fitted on training data only (per CV fold).")
        return steps


def apply_dataset_operations(df: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    """Apply deterministic, non-learned operations (safe before splitting)."""
    out = df.drop(columns=[c for c in cfg.exclude if c in df.columns]).copy()
    for col, kind in cfg.casts.items():
        if col not in out.columns:
            continue
        if kind == "numeric":
            out[col] = pd.to_numeric(out[col], errors="coerce")
        elif kind == "categorical":
            out[col] = out[col].where(out[col].isna(), out[col].astype(str))
        elif kind == "datetime":
            out[col] = pd.to_datetime(out[col], errors="coerce")
    for e in cfg.engineered:
        if e.op not in FEATURE_OPS:
            raise ValueError(f"Unsupported feature operation {e.op}")
        a = pd.to_numeric(out[e.left], errors="coerce")
        b = pd.to_numeric(out[e.right], errors="coerce")
        if e.op == "ratio":
            out[e.name] = a / b.replace(0, np.nan)
        elif e.op == "product":
            out[e.name] = a * b
        elif e.op == "difference":
            out[e.name] = a - b
        else:
            out[e.name] = a + b
    if cfg.rename:
        out = out.rename(columns={k: v for k, v in cfg.rename.items() if k in out.columns and v})
    if cfg.drop_duplicates:
        out = out.drop_duplicates().reset_index(drop=True)
    return out


def split_feature_types(df: pd.DataFrame, features: List[str],
                        overrides: Optional[Dict[str, str]] = None) -> Dict[str, List[str]]:
    """Group features into numeric / categorical / datetime lists."""
    overrides = overrides or {}
    groups: Dict[str, List[str]] = {"numeric": [], "categorical": [], "datetime": []}
    for c in features:
        kind = overrides.get(c)
        if kind is None:
            s = df[c]
            if pd.api.types.is_datetime64_any_dtype(s):
                kind = "datetime"
            elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                kind = "numeric"
            else:
                kind = "categorical"
        groups[kind if kind in groups else "categorical"].append(c)
    return groups


def _numeric_pipeline(cfg: PrepConfig) -> Pipeline:
    steps: List[tuple] = []
    if cfg.numeric_imputer == "constant":
        steps.append(("impute", SimpleImputer(strategy="constant", fill_value=cfg.numeric_fill_value,
                                              add_indicator=cfg.add_missing_indicators)))
    else:
        steps.append(("impute", SimpleImputer(strategy=cfg.numeric_imputer, add_indicator=cfg.add_missing_indicators,
                                              keep_empty_features=True)))
    if cfg.outlier_method != "none":
        steps.append(("clip", OutlierClipper(method=cfg.outlier_method)))
    if cfg.transform == "log":
        steps.append(("transform", LogTransformer()))
    elif cfg.transform == "yeo-johnson":
        steps.append(("transform", PowerTransformer(method="yeo-johnson", standardize=False)))
    elif cfg.transform == "box-cox":
        steps.append(("transform", SafeBoxCox()))
    scaler = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "robust": RobustScaler()}.get(cfg.scaler)
    if scaler is not None:
        steps.append(("scale", scaler))
    return Pipeline(steps)


def _categorical_pipeline(cfg: PrepConfig) -> Pipeline:
    steps: List[tuple] = [("to_str", ToString())]
    if cfg.categorical_imputer == "constant":
        steps.append(("impute", SimpleImputer(strategy="constant", fill_value=cfg.categorical_fill_value)))
    else:
        steps.append(("impute", SimpleImputer(strategy="most_frequent")))
    if cfg.rare_min_frequency > 0:
        steps.append(("rare", RareCategoryGrouper(min_frequency=cfg.rare_min_frequency)))
    if cfg.encoder == "onehot":
        steps.append(("encode", OneHotEncoder(handle_unknown="infrequent_if_exist", sparse_output=False,
                                              max_categories=cfg.max_onehot_categories)))
    elif cfg.encoder == "ordinal":
        steps.append(("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                               encoded_missing_value=-1)))
    else:
        steps.append(("encode", FrequencyEncoder()))
    return Pipeline(steps)


def build_preprocessor(cfg: PrepConfig, feature_groups: Dict[str, List[str]]) -> Pipeline:
    """Build an unfitted preprocessing pipeline for the given feature groups."""
    transformers = []
    if feature_groups.get("numeric"):
        transformers.append(("num", _numeric_pipeline(cfg), feature_groups["numeric"]))
    if feature_groups.get("categorical"):
        transformers.append(("cat", _categorical_pipeline(cfg), feature_groups["categorical"]))
    if feature_groups.get("datetime"):
        date_pipe = Pipeline([("parts", DateFeatureExtractor()),
                              ("impute", SimpleImputer(strategy="median", keep_empty_features=True))])
        transformers.append(("date", date_pipe, feature_groups["datetime"]))
    if not transformers:
        raise ValueError("No features selected.")
    steps: List[tuple] = [("columns", ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True))]
    if cfg.pca_components:
        steps.append(("pca", PCA(n_components=cfg.pca_components, random_state=0)))
    return Pipeline(steps)


def preview_transformation(df: pd.DataFrame, features: List[str], cfg: PrepConfig, n_rows: int = 10,
                           train_fraction: float = 0.8, seed: int = 42) -> pd.DataFrame:
    """Fit on a random training-like subset and transform a few *held-out* rows for preview."""
    data = apply_dataset_operations(df, cfg)
    features = [cfg.rename.get(f, f) for f in features if cfg.rename.get(f, f) in data.columns]
    train = data.sample(frac=train_fraction, random_state=seed)
    holdout = data.drop(train.index).head(n_rows)
    pre = build_preprocessor(cfg, split_feature_types(train, features, cfg.casts))
    pre.fit(train[features])
    out = pre.transform(holdout[features])
    try:
        names = list(pre.get_feature_names_out())
    except Exception:  # noqa: BLE001
        names = [f"f{i}" for i in range(out.shape[1])]
    return pd.DataFrame(np.asarray(out, dtype=float), columns=names)

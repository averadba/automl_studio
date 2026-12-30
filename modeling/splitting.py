"""Train/test partitioning and cross-validation strategies."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterator, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import (GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold, TimeSeriesSplit,
                                     train_test_split)

SPLIT_STRATEGIES = ["stratified", "random", "group", "time"]
VALIDATION_SCHEMES = ["cv", "holdout"]


@dataclass
class SplitConfig:
    strategy: str = "stratified"  # how the final holdout test set is carved out
    test_size: float = 0.2
    validation: str = "cv"  # cv | holdout
    validation_size: float = 0.2  # fraction of the training partition (holdout scheme)
    cv_folds: int = 5
    group_col: Optional[str] = None
    time_col: Optional[str] = None
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def validate(self, df: pd.DataFrame, is_classification: bool) -> None:
        if not 0.05 <= self.test_size <= 0.5:
            raise ValueError("Test size must be between 5% and 50%.")
        if self.strategy == "stratified" and not is_classification:
            self.strategy = "random"
        if self.strategy == "group" and (not self.group_col or self.group_col not in df.columns):
            raise ValueError("Group-based splitting requires a valid grouping column.")
        if self.strategy == "time" and (not self.time_col or self.time_col not in df.columns):
            raise ValueError("Time-based splitting requires a valid date/time column.")
        if self.validation == "cv" and not 2 <= self.cv_folds <= 20:
            raise ValueError("Cross-validation folds must be between 2 and 20.")


def _split(index: np.ndarray, y: np.ndarray, frac: float, cfg: SplitConfig, df: pd.DataFrame,
           is_classification: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Split ``index`` positions into (kept, held-out) according to the strategy."""
    if cfg.strategy == "time":
        order = index[np.argsort(pd.to_datetime(df.iloc[index][cfg.time_col]).to_numpy(), kind="stable")]
        cut = int(round(len(order) * (1 - frac)))
        return order[:cut], order[cut:]
    if cfg.strategy == "group":
        groups = df.iloc[index][cfg.group_col].astype(str).to_numpy()
        gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=cfg.seed)
        a, b = next(gss.split(index, groups=groups))
        return index[a], index[b]
    stratify = y[index] if (cfg.strategy == "stratified" and is_classification) else None
    a, b = train_test_split(index, test_size=frac, random_state=cfg.seed, stratify=stratify)
    return np.sort(a), np.sort(b)


def holdout_split(df: pd.DataFrame, y: np.ndarray, cfg: SplitConfig,
                  is_classification: bool) -> Tuple[np.ndarray, np.ndarray]:
    """Return positional (train, test) indices. The test partition is the final untouched holdout."""
    return _split(np.arange(len(df)), y, cfg.test_size, cfg, df, is_classification)


def validation_folds(df: pd.DataFrame, y: np.ndarray, train_idx: np.ndarray, cfg: SplitConfig,
                     is_classification: bool) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield positional (fit, validate) indices drawn exclusively from the training partition."""
    if cfg.validation == "holdout":
        yield _split(train_idx, y, cfg.validation_size, cfg, df, is_classification)
        return
    k = cfg.cv_folds
    if cfg.strategy == "time":
        order = train_idx[np.argsort(pd.to_datetime(df.iloc[train_idx][cfg.time_col]).to_numpy(), kind="stable")]
        for a, b in TimeSeriesSplit(n_splits=k).split(order):
            yield order[a], order[b]
        return
    if cfg.strategy == "group":
        groups = df.iloc[train_idx][cfg.group_col].astype(str).to_numpy()
        for a, b in GroupKFold(n_splits=k).split(train_idx, groups=groups):
            yield train_idx[a], train_idx[b]
        return
    if is_classification and cfg.strategy == "stratified":
        splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=cfg.seed)
        for a, b in splitter.split(train_idx, y[train_idx]):
            yield train_idx[a], train_idx[b]
        return
    for a, b in KFold(n_splits=k, shuffle=True, random_state=cfg.seed).split(train_idx):
        yield train_idx[a], train_idx[b]

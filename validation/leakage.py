"""Leakage assessment.

Every finding is labelled:

* ``confirmed`` — verifiable from the data (e.g. a feature identical to the
  target, rows duplicated across train and test, features dated after the
  availability cutoff).
* ``potential`` — a heuristic warning that needs human judgement.
* ``passed`` / ``not_applicable``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import ProblemType
from profiling.profiler import LEAKAGE_NAME_HINTS, _association_strength


@dataclass
class LeakageFinding:
    check: str
    status: str  # confirmed | potential | passed | not_applicable
    detail: str
    column: Optional[str] = None

    def to_dict(self) -> Dict[str, Optional[str]]:
        return asdict(self)


def assess_leakage(df: pd.DataFrame, target: str, features: List[str], train_idx: np.ndarray,
                   test_idx: np.ndarray, *, split_strategy: str, entity_col: Optional[str] = None,
                   time_col: Optional[str] = None, observation_date_col: Optional[str] = None,
                   cutoff_date: Optional[str] = None) -> List[LeakageFinding]:
    """Run pre-training leakage checks using only the training partition for statistics."""
    out: List[LeakageFinding] = []
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    y_train = train[target]

    # 1. features identical to (or a relabelling of) the target -> confirmed
    identical = []
    discrete_target = y_train.nunique() <= 50
    for f in features:
        x = train[f]
        if x.isna().any():
            continue
        if discrete_target:
            same = x.nunique() == y_train.nunique() and x.astype(str).groupby(y_train.astype(str).values).nunique().max() == 1
        else:
            xn = pd.to_numeric(x, errors="coerce")
            same = xn.notna().all() and np.allclose(xn.to_numpy(float), y_train.to_numpy(float))
        if same:
            identical.append(f)
    for f in identical:
        out.append(LeakageFinding("Target-derived feature", "confirmed",
                                  "Feature values map one-to-one onto the target in the training data.", f))

    # 2. strong univariate association / name hints / missingness aligned with target -> potential
    for f in features:
        if f in identical or pd.api.types.is_datetime64_any_dtype(train[f]):
            continue
        s = _association_strength(train[f], y_train)
        if s is not None and s > 0.9:
            out.append(LeakageFinding("Unexpectedly strong feature-target relationship", "potential",
                                      f"Univariate association {s:.2f} on training data.", f))
        if train[f].isna().any():
            m = _association_strength(train[f].isna().astype(int), y_train)
            if m is not None and m > 0.9:
                out.append(LeakageFinding("Missingness aligned with target", "potential",
                                          f"Whether the value is missing predicts the target (association {m:.2f}); "
                                          "it may only be recorded after the outcome.", f))
        if any(h in f.lower() for h in LEAKAGE_NAME_HINTS):
            out.append(LeakageFinding("Suspicious feature name", "potential",
                                      "Name suggests post-outcome information. Confirm availability at prediction time.", f))
    if not any(x.status != "passed" for x in out):
        out.append(LeakageFinding("Feature-target relationships", "passed", "No target-derived or suspicious features found."))

    # 3. duplicate observations across partitions -> confirmed overlap
    cols = [c for c in features if c in df.columns]
    if cols:
        tr_hash = pd.util.hash_pandas_object(train[cols], index=False)
        te_hash = pd.util.hash_pandas_object(test[cols], index=False)
        dup = int(te_hash.isin(set(tr_hash)).sum())
        out.append(LeakageFinding("Duplicate observations across train/test", "confirmed" if dup else "passed",
                                  f"{dup:,} test rows have identical feature values in training." if dup
                                  else "No identical feature rows shared between partitions."))

    # 4. entity overlap
    if entity_col and entity_col in df.columns:
        overlap = len(set(train[entity_col].astype(str)) & set(test[entity_col].astype(str)))
        if overlap and split_strategy == "group":
            out.append(LeakageFinding("Entity overlap", "confirmed", f"{overlap:,} entities appear in both partitions.", entity_col))
        elif overlap:
            out.append(LeakageFinding("Entity overlap", "potential",
                                      f"{overlap:,} entities appear in both partitions. Use group-based splitting if "
                                      "rows of the same entity are correlated.", entity_col))
        else:
            out.append(LeakageFinding("Entity overlap", "passed", "No entity appears in both partitions.", entity_col))
    else:
        out.append(LeakageFinding("Entity overlap", "not_applicable", "No entity identifier specified."))

    # 5. temporal ordering
    if time_col and time_col in df.columns:
        tr_max, te_min = pd.to_datetime(train[time_col]).max(), pd.to_datetime(test[time_col]).min()
        if split_strategy == "time":
            ok = te_min >= tr_max
            out.append(LeakageFinding("Temporal ordering", "passed" if ok else "confirmed",
                                      f"Train ends {tr_max}, test starts {te_min}.", time_col))
        else:
            out.append(LeakageFinding("Temporal ordering", "potential",
                                      "A date column exists but the split is not time-based; future rows may inform past "
                                      "predictions. Consider a time-based split.", time_col))
    else:
        out.append(LeakageFinding("Temporal ordering", "not_applicable", "No time column specified."))

    # 6. features recorded after the observation date / availability cutoff
    date_feats = [f for f in features if pd.api.types.is_datetime64_any_dtype(df[f])]
    if observation_date_col and observation_date_col in df.columns:
        obs = pd.to_datetime(df[observation_date_col])
        for f in date_feats:
            if f == observation_date_col:
                continue
            late = int((pd.to_datetime(df[f]) > obs).sum())
            if late:
                out.append(LeakageFinding("Feature recorded after prediction date", "potential",
                                          f"{late:,} rows have {f} later than {observation_date_col}.", f))
    if cutoff_date:
        cutoff = pd.Timestamp(cutoff_date)
        for f in date_feats:
            late = int((pd.to_datetime(df[f]) > cutoff).sum())
            if late:
                out.append(LeakageFinding("Feature after availability cutoff", "confirmed",
                                          f"{late:,} rows of {f} are after the cutoff {cutoff.date()}.", f))
    return out


def suspicious_performance(problem_type: str, metrics: Dict[str, Optional[float]]) -> Optional[LeakageFinding]:
    """Flag near-perfect validation performance as a potential leakage symptom."""
    if problem_type == ProblemType.REGRESSION:
        r2 = metrics.get("r2")
        if r2 is not None and r2 > 0.99:
            return LeakageFinding("Suspiciously high performance", "potential", f"Validation R² = {r2:.4f}.")
    else:
        auc = metrics.get("roc_auc")
        if auc is not None and auc > 0.99:
            return LeakageFinding("Suspiciously high performance", "potential", f"Validation ROC AUC = {auc:.4f}.")
    return None


def findings_df(findings: List[LeakageFinding]) -> pd.DataFrame:
    order = {"confirmed": 0, "potential": 1, "passed": 2, "not_applicable": 3}
    df = pd.DataFrame([f.to_dict() for f in findings], columns=["check", "status", "detail", "column"])
    return df.sort_values("status", key=lambda s: s.map(order)).reset_index(drop=True)

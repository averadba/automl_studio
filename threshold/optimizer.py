"""Decision threshold optimisation for binary classifiers.

Inputs are validation / out-of-fold positive-class probabilities. The final
holdout test set must not be passed here for selection; it may be evaluated
at the chosen threshold afterwards for reporting.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)


@dataclass
class BusinessCosts:
    cost_fp: float = 1.0
    cost_fn: float = 5.0
    value_tp: float = 0.0  # benefit (positive number) of a true positive
    value_tn: float = 0.0
    max_positive: Optional[int] = None  # operational capacity (positives flagged)

    def to_dict(self) -> Dict:
        return asdict(self)


def confusion_at(y: np.ndarray, p: np.ndarray, t: float) -> Dict[str, int]:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= t).astype(int)
    return {"tp": int(((pred == 1) & (y == 1)).sum()), "fp": int(((pred == 1) & (y == 0)).sum()),
            "fn": int(((pred == 0) & (y == 1)).sum()), "tn": int(((pred == 0) & (y == 0)).sum())}


def metrics_from_confusion(c: Dict[str, int], beta: float = 2.0) -> Dict[str, float]:
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    n = tp + fp + fn + tn
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (tp and (prec + rec)) else 0.0
    b2 = beta ** 2
    fb = (1 + b2) * prec * rec / (b2 * prec + rec) if (tp and (b2 * prec + rec)) else 0.0
    return {"accuracy": (tp + tn) / n if n else np.nan, "balanced_accuracy": np.nanmean([rec, spec]),
            "precision": prec, "recall": rec, "f1": f1, "fbeta": fb, "specificity": spec,
            "predicted_positive": tp + fp, "positive_rate": (tp + fp) / n if n else np.nan,
            "youden_j": (rec + spec - 1) if not (np.isnan(rec) or np.isnan(spec)) else np.nan}


def expected_cost(c: Dict[str, int], costs: BusinessCosts) -> float:
    return c["fp"] * costs.cost_fp + c["fn"] * costs.cost_fn - c["tp"] * costs.value_tp - c["tn"] * costs.value_tn


def threshold_table(y: np.ndarray, p: np.ndarray, costs: Optional[BusinessCosts] = None, beta: float = 2.0) -> pd.DataFrame:
    """All metrics at every threshold 0.00-1.00 (step 0.01)."""
    costs = costs or BusinessCosts()
    rows = []
    for t in GRID:
        c = confusion_at(y, p, float(t))
        rows.append({"threshold": float(t), **c, **metrics_from_confusion(c, beta), "expected_cost": expected_cost(c, costs)})
    return pd.DataFrame(rows)


def recommend(table: pd.DataFrame, costs: BusinessCosts, min_precision: Optional[float] = None,
              min_recall: Optional[float] = None) -> pd.DataFrame:
    """Candidate thresholds for each criterion, with the metrics they imply."""
    out: List[Dict] = []

    def add(label: str, sub: pd.DataFrame, col: str, maximize: bool = True, note: str = ""):
        sub = sub.dropna(subset=[col])
        if sub.empty:
            out.append({"criterion": label, "threshold": None, "note": "No threshold satisfies the constraint."})
            return
        row = sub.loc[sub[col].idxmax() if maximize else sub[col].idxmin()]
        out.append({"criterion": label, "threshold": row.threshold, "precision": row.precision, "recall": row.recall,
                    "f1": row.f1, "positive_rate": row.positive_rate, "expected_cost": row.expected_cost, "note": note})

    add("Maximum F1", table, "f1")
    add("Maximum F-beta", table, "fbeta")
    add("Youden's J (TPR − FPR)", table, "youden_j")
    add("Minimum expected business cost", table, "expected_cost", maximize=False)
    if min_precision is not None:
        add(f"Max recall with precision ≥ {min_precision:.2f}", table[table.precision >= min_precision], "recall")
    if min_recall is not None:
        add(f"Max precision with recall ≥ {min_recall:.2f}", table[table.recall >= min_recall], "precision")
    if costs.max_positive:
        cap = table[table.predicted_positive <= costs.max_positive]
        add(f"Capacity ≤ {costs.max_positive:,} positives (min cost)", cap, "expected_cost", maximize=False,
            note="Lowest-cost threshold that respects capacity.")
    return pd.DataFrame(out)

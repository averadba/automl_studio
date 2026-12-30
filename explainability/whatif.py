"""What-if simulation: hypothetical model predictions for modified observations."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from config.settings import ID_UNIQUE_RATIO, ProblemType


def eligible_features(result, immutable: List[str]) -> List[str]:
    """Features a user may modify: excludes identifiers, grouping/entity columns and admin-marked immutables."""
    cfg = result.config
    blocked = set(immutable or []) | {c for c in (cfg.entity_col, cfg.split.group_col, cfg.split.time_col) if c}
    out = []
    n = len(result.data)
    for f in cfg.features:
        s = result.data[f]
        is_id = (not pd.api.types.is_numeric_dtype(s) and s.nunique() / max(n, 1) >= ID_UNIQUE_RATIO) or \
                (pd.api.types.is_integer_dtype(s) and s.nunique() == n)
        if f not in blocked and not is_id:
            out.append(f)
    return out


def predict_rows(run, rows: pd.DataFrame, problem_type: str, n_classes: int) -> np.ndarray:
    from modeling.trainer import predict_output

    return predict_output(run.pipeline, rows, problem_type, n_classes or None)


def describe_output(pred: np.ndarray, problem_type: str, labels: List[str], threshold: float) -> Dict[str, Any]:
    if problem_type == ProblemType.BINARY:
        p = float(pred[0])
        return {"probability": p, "predicted_class": labels[1] if p >= threshold else labels[0], "threshold": threshold}
    if problem_type == ProblemType.MULTICLASS:
        k = int(np.argmax(pred[0]))
        return {"predicted_class": labels[k], "probabilities": {labels[i]: float(v) for i, v in enumerate(pred[0])}}
    return {"prediction": float(pred[0])}

"""Self-contained scoring package for a registered model version.

Holds everything needed to reproduce predictions without retraining: the
deterministic dataset operations, the fitted pipeline (preprocessing,
estimator and any calibrator), class mapping, positive class, decision
threshold, input schema and a training baseline sample for monitoring.
Deliberately imports only preprocessing code so it can run in Snowflake.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from preprocessing.pipeline import PrepConfig, apply_dataset_operations

BINARY, MULTICLASS, REGRESSION = "binary_classification", "multiclass_classification", "regression"


@dataclass
class ScoringPackage:
    model_name: str
    version: str
    version_id: str
    problem_type: str
    pipeline: Any
    features: List[str]  # model input columns (after dataset operations)
    feature_groups: Dict[str, List[str]]
    prep: Dict[str, Any]  # PrepConfig.to_dict()
    target: str
    class_labels: List[str] = field(default_factory=list)
    positive_class: Optional[str] = None
    threshold: float = 0.5
    calibration: Optional[str] = None
    algorithm: str = ""
    experiment_id: str = ""
    run_id: str = ""
    metrics: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    baseline_features: Optional[pd.DataFrame] = None  # sample of training-partition inputs
    baseline_scores: Optional[np.ndarray] = None  # model scores for that sample
    baseline_target: Optional[np.ndarray] = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
    environment: Dict[str, Any] = field(default_factory=dict)

    # ---- schema ------------------------------------------------------------------
    @property
    def prep_config(self) -> PrepConfig:
        cfg = PrepConfig.from_dict(self.prep)
        cfg.drop_duplicates = False  # never drop rows when scoring
        return cfg

    def required_columns(self) -> List[str]:
        """Raw input columns that must be supplied (before renames / engineered features)."""
        cfg = self.prep_config
        inverse = {v: k for k, v in cfg.rename.items()}
        engineered = {e.name: e for e in cfg.engineered}
        cols: List[str] = []
        for f in self.features:
            raw = inverse.get(f, f)
            if raw in engineered:
                cols += [engineered[raw].left, engineered[raw].right]
            else:
                cols.append(raw)
        return list(dict.fromkeys(cols))

    def input_schema(self) -> Dict[str, str]:
        kinds = {f: k for k, cols in self.feature_groups.items() for f in cols}
        return {c: kinds.get(c, "numeric") for c in self.required_columns()}

    def validate_input(self, df: pd.DataFrame) -> Dict[str, Any]:
        required = self.required_columns()
        missing = [c for c in required if c not in df.columns]
        extra = [c for c in df.columns if c not in required]
        type_issues = []
        for c, kind in self.input_schema().items():
            if c in df.columns and kind == "numeric" and not pd.api.types.is_numeric_dtype(df[c]):
                bad = pd.to_numeric(df[c], errors="coerce").isna() & df[c].notna()
                if bad.any():
                    type_issues.append(f"{c}: {int(bad.sum()):,} non-numeric values will be treated as missing")
        null_rates = {c: float(df[c].isna().mean()) for c in required if c in df.columns}
        return {"missing": missing, "extra": extra, "type_issues": type_issues, "null_rates": null_rates,
                "ok": not missing}

    # ---- scoring -----------------------------------------------------------------
    def model_inputs(self, df: pd.DataFrame) -> pd.DataFrame:
        check = self.validate_input(df)
        if check["missing"]:
            raise ValueError(f"Missing required columns: {', '.join(check['missing'])}")
        data = df.copy()
        for c, kind in self.input_schema().items():
            if kind == "numeric":
                data[c] = pd.to_numeric(data[c], errors="coerce")
            elif kind == "datetime":
                data[c] = pd.to_datetime(data[c], errors="coerce")
        prepared = apply_dataset_operations(data, self.prep_config)
        return prepared[self.features]

    def scores(self, X: pd.DataFrame) -> np.ndarray:
        if self.problem_type == REGRESSION:
            return np.asarray(self.pipeline.predict(X), dtype=float)
        proba = np.asarray(self.pipeline.predict_proba(X), dtype=float)
        classes = list(self.pipeline.classes_)
        if self.problem_type == BINARY:
            return proba[:, classes.index(1)]
        full = np.zeros((len(X), len(self.class_labels)))
        full[:, classes] = proba
        return full

    def predict(self, df: pd.DataFrame, threshold: Optional[float] = None) -> pd.DataFrame:
        """Score raw rows. Binary classes come from P(positive) >= threshold, not predict()."""
        t = self.threshold if threshold is None else float(threshold)
        s = self.scores(self.model_inputs(df))
        out = pd.DataFrame(index=df.index)
        if self.problem_type == BINARY:
            out["PREDICTED_PROBABILITY"] = s
            out["PREDICTED_CLASS"] = np.where(s >= t, self.class_labels[1], self.class_labels[0])
            out["DECISION_THRESHOLD"] = t
        elif self.problem_type == MULTICLASS:
            for i, lab in enumerate(self.class_labels):
                out[f"PROBA_{lab}"] = s[:, i]
            out["PREDICTED_CLASS"] = np.asarray(self.class_labels, dtype=object)[s.argmax(axis=1)]
        else:
            out["PREDICTION"] = s
        out["MODEL_NAME"] = self.model_name
        out["MODEL_VERSION"] = self.version
        out["SCORED_AT"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        return out

    def output_columns(self) -> List[str]:
        if self.problem_type == BINARY:
            cols = ["PREDICTED_PROBABILITY", "PREDICTED_CLASS", "DECISION_THRESHOLD"]
        elif self.problem_type == MULTICLASS:
            cols = [f"PROBA_{lab}" for lab in self.class_labels] + ["PREDICTED_CLASS"]
        else:
            cols = ["PREDICTION"]
        return cols + ["MODEL_NAME", "MODEL_VERSION", "SCORED_AT"]

    def score_column(self, preds: pd.DataFrame) -> pd.Series:
        """Single numeric score used for prediction-drift monitoring."""
        if self.problem_type == BINARY:
            return preds["PREDICTED_PROBABILITY"]
        if self.problem_type == MULTICLASS:
            return preds[[c for c in preds.columns if c.startswith("PROBA_")]].max(axis=1)
        return preds["PREDICTION"]


def build_package(result, run, model_name: str, version: str, version_id: str, threshold: Optional[float] = None,
                  baseline_rows: int = 5000) -> ScoringPackage:
    """Assemble a scoring package from an experiment run."""
    cfg = result.config
    rng = np.random.default_rng(cfg.split.seed)
    idx = result.train_idx if len(result.train_idx) <= baseline_rows else rng.choice(result.train_idx, baseline_rows, replace=False)
    pos = {v: i for i, v in enumerate(result.train_idx)}
    train_scores = run.train_pred
    base_scores = None
    if train_scores is not None:
        sel = np.array([pos[i] for i in idx])
        base_scores = train_scores[sel] if train_scores.ndim == 1 else train_scores[sel].max(axis=1)
    return ScoringPackage(
        model_name=model_name, version=version, version_id=version_id, problem_type=cfg.problem_type,
        pipeline=run.pipeline, features=list(cfg.features), feature_groups=result.feature_groups,
        prep=result.prep.to_dict(), target=cfg.target, class_labels=[str(c) for c in result.class_labels],
        positive_class=None if cfg.positive_class is None else str(cfg.positive_class),
        threshold=float(threshold if threshold is not None else getattr(run, "threshold", 0.5)),
        calibration=getattr(run, "calibration", None), algorithm=run.algorithm, experiment_id=result.experiment_id,
        run_id=run.run_id, metrics={k: v for k, v in run.metrics.items() if k in ("cv_mean", "cv_std", "oof", "test")},
        baseline_features=result.data.iloc[idx][cfg.features].reset_index(drop=True), baseline_scores=base_scores,
        baseline_target=result.y[idx], environment=dict(result.environment))

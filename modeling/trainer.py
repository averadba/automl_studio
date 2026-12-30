"""Experiment orchestration.

Workflow per experiment:

1. Apply deterministic dataset operations, drop rows with a missing target.
2. Encode the target (binary: positive class -> 1).
3. Carve out the final holdout test set. It is used only for the final
   evaluation after model ranking; never for selection, tuning or thresholds.
4. For each model: build ``Pipeline([preprocessor, estimator])`` and evaluate
   on CV folds (or a validation holdout) drawn from the training partition.
   Preprocessing is re-fitted inside every fold.
5. Refit on the whole training partition, score train and test.
6. Rank by the selected metric on out-of-fold / validation predictions.

A failing model is recorded with its error and never stops the experiment.
"""
from __future__ import annotations

import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from config.settings import CLASSIFICATION_TYPES, ProblemType
from evaluation.metrics import DEFAULT_METRIC, compute_metrics, higher_is_better
from modeling.catalog import CATALOG, baseline_key
from modeling.imbalance import build_model_pipeline
from modeling.splitting import SplitConfig, holdout_split, validation_folds
from preprocessing.pipeline import PrepConfig, apply_dataset_operations, build_preprocessor, split_feature_types
from utils.environment import environment_snapshot
from utils.identifiers import new_id
from utils.logging_utils import get_logger
from validation.leakage import LeakageFinding, assess_leakage, suspicious_performance

log = get_logger("trainer")
ProgressFn = Callable[[Dict[str, Any]], None]


@dataclass
class ExperimentConfig:
    name: str
    problem_type: str
    target: str
    features: List[str]
    models: List[str]
    split: SplitConfig = field(default_factory=SplitConfig)
    metric: Optional[str] = None
    positive_class: Any = None
    feature_types: Dict[str, str] = field(default_factory=dict)
    mode: str = "standard"
    class_weight_balanced: bool = False
    imbalance: str = "none"  # see modeling.imbalance.METHODS
    max_total_seconds: int = 1800
    entity_col: Optional[str] = None
    observation_date_col: Optional[str] = None
    target_event_date_col: Optional[str] = None
    prediction_horizon: Optional[str] = None
    cutoff_date: Optional[str] = None

    def __post_init__(self) -> None:
        self.metric = self.metric or DEFAULT_METRIC[self.problem_type]
        if self.class_weight_balanced and self.imbalance == "none":
            self.imbalance = "class_weight"

    @property
    def is_classification(self) -> bool:
        return self.problem_type in CLASSIFICATION_TYPES

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["positive_class"] = None if self.positive_class is None else str(self.positive_class)
        return d


@dataclass
class RunResult:
    run_id: str
    algorithm: str
    name: str
    status: str = "PENDING"  # COMPLETED | FAILED | SKIPPED
    error: Optional[str] = None
    train_seconds: float = 0.0
    inference_seconds: float = 0.0
    params: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Dict[str, Optional[float]]] = field(default_factory=dict)
    fold_metrics: List[Dict[str, Optional[float]]] = field(default_factory=list)
    oof_pred: Optional[np.ndarray] = None  # aligned with ExperimentResult.train_idx (NaN where not validated)
    train_pred: Optional[np.ndarray] = None
    test_pred: Optional[np.ndarray] = None
    pipeline: Optional[Pipeline] = None
    warnings: List[str] = field(default_factory=list)
    # Phase 2+ attributes (class-level defaults keep older pickled results loadable)
    threshold: float = 0.5
    calibration: Optional[str] = None  # sigmoid | isotonic
    base_run_id: Optional[str] = None  # run this one was derived from (tuning / calibration)
    imbalance: str = "none"
    kind: str = "base"  # base | tuned | calibrated | imbalance
    notes: Optional[str] = None


@dataclass
class ExperimentResult:
    experiment_id: str
    name: str
    config: ExperimentConfig
    prep: PrepConfig
    data: pd.DataFrame  # prepared features + target (after deterministic ops)
    y: np.ndarray  # encoded target aligned with ``data``
    class_labels: List[Any]
    train_idx: np.ndarray
    test_idx: np.ndarray
    feature_groups: Dict[str, List[str]]
    runs: List[RunResult] = field(default_factory=list)
    leakage: List[LeakageFinding] = field(default_factory=list)
    environment: Dict[str, Any] = field(default_factory=environment_snapshot)
    status: str = "RUNNING"
    started_at: str = ""
    finished_at: str = ""
    best_run_id: Optional[str] = None
    warnings: List[str] = field(default_factory=list)

    @property
    def feature_types(self) -> Dict[str, str]:
        return {f: kind for kind, cols in self.feature_groups.items() for f in cols}

    def config_dict(self) -> Dict[str, Any]:
        return {"experiment": self.config.to_dict(), "preprocessing": self.prep.to_dict(),
                "class_labels": [str(c) for c in self.class_labels], "n_train": int(len(self.train_idx)),
                "n_test": int(len(self.test_idx))}

    def get_run(self, run_id: str) -> RunResult:
        return next(r for r in self.runs if r.run_id == run_id)

    def completed_runs(self) -> List[RunResult]:
        return [r for r in self.runs if r.status == "COMPLETED"]

    def leaderboard(self, include_test: bool = False) -> pd.DataFrame:
        """One row per run; ranking uses validation (CV/holdout) metrics only."""
        rows = []
        for r in self.runs:
            row: Dict[str, Any] = {"run_id": r.run_id, "model": r.name, "algorithm": r.algorithm, "status": r.status,
                                   "kind": getattr(r, "kind", "base"), "imbalance": getattr(r, "imbalance", "none"),
                                   "train_seconds": round(r.train_seconds, 2),
                                   "inference_ms_per_1k": round(r.inference_seconds * 1000, 3) if r.inference_seconds else None}
            for m, v in r.metrics.get("cv_mean", {}).items():
                row[m] = v
            for m, v in r.metrics.get("cv_std", {}).items():
                row[f"{m}_std"] = v
            if include_test:
                for m, v in r.metrics.get("test", {}).items():
                    row[f"test_{m}"] = v
            row["error"] = r.error
            rows.append(row)
        df = pd.DataFrame(rows)
        metric = self.config.metric or ""
        if metric in df.columns:
            df = df.sort_values(metric, ascending=not higher_is_better(metric), na_position="last")
            df.insert(0, "rank", list(range(1, len(df) + 1)))
        return df.reset_index(drop=True)


def encode_target(y: pd.Series, problem_type: str, positive_class: Any = None) -> tuple[np.ndarray, List[Any]]:
    """Return encoded target and class labels (index = encoded value)."""
    if problem_type == ProblemType.REGRESSION:
        yn = pd.to_numeric(y, errors="coerce")
        if yn.isna().any():
            raise ValueError("Regression target must be numeric.")
        return yn.to_numpy(float), []
    classes = sorted(y.unique().tolist(), key=lambda v: str(v))
    if problem_type == ProblemType.BINARY:
        if len(classes) != 2:
            raise ValueError(f"Binary classification needs exactly 2 target classes; found {len(classes)}.")
        pos = positive_class if positive_class is not None else classes[1]
        match = [c for c in classes if str(c) == str(pos)]
        if not match:
            raise ValueError(f"Positive class {pos!r} not found in target.")
        pos = match[0]
        labels = [next(c for c in classes if c != pos), pos]
    else:
        if len(classes) < 3:
            raise ValueError("Multiclass classification needs at least 3 classes.")
        labels = classes
    mapping = {str(c): i for i, c in enumerate(labels)}
    return y.astype(str).map(mapping).to_numpy(int), labels


def predict_output(pipeline: Pipeline, X: pd.DataFrame, problem_type: str,
                   n_classes: Optional[int] = None) -> np.ndarray:
    """P(positive) for binary, class-probability matrix for multiclass, values for regression."""
    if problem_type == ProblemType.REGRESSION:
        return np.asarray(pipeline.predict(X), dtype=float)
    proba = np.asarray(pipeline.predict_proba(X), dtype=float)
    classes = list(pipeline.classes_)
    if problem_type == ProblemType.BINARY:
        return proba[:, classes.index(1)]  # explicit positive-class column lookup
    full = np.zeros((len(X), n_classes or int(max(classes)) + 1))
    full[:, classes] = proba
    return full


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def prepare_experiment(df: pd.DataFrame, cfg: ExperimentConfig, prep: PrepConfig) -> ExperimentResult:
    """Deterministic preparation, target encoding, holdout split and leakage checks."""
    data = apply_dataset_operations(df, prep)
    target = prep.rename.get(cfg.target, cfg.target)
    cfg.target = target
    cfg.features = [prep.rename.get(f, f) for f in cfg.features]
    cfg.features = [f for f in cfg.features if f in data.columns and f != target]
    if not cfg.features:
        raise ValueError("Select at least one feature.")
    if target not in data.columns:
        raise ValueError(f"Target {target!r} not found after preparation.")
    missing_target = int(data[target].isna().sum())
    data = data[data[target].notna()].reset_index(drop=True)
    keep = list(dict.fromkeys(cfg.features + [target] + [c for c in (cfg.split.group_col, cfg.split.time_col,
                                                                       cfg.entity_col, cfg.observation_date_col) if c and c in data.columns]))
    data = data[keep]
    y, labels = encode_target(data[target], cfg.problem_type, cfg.positive_class)
    if cfg.is_classification:
        counts = np.bincount(y)
        if counts.min() < max(cfg.split.cv_folds, 2):
            raise ValueError(f"Smallest class has {counts.min()} rows; too few for the requested folds.")
    cfg.split.validate(data, cfg.is_classification)
    train_idx, test_idx = holdout_split(data, y, cfg.split, cfg.is_classification)
    groups = split_feature_types(data, cfg.features, {**prep.casts, **cfg.feature_types})
    result = ExperimentResult(
        experiment_id=new_id("exp_"), name=cfg.name, config=cfg, prep=prep, data=data, y=y, class_labels=labels,
        train_idx=train_idx, test_idx=test_idx, feature_groups=groups, started_at=_now())
    if missing_target:
        result.warnings.append(f"Dropped {missing_target:,} rows with a missing target.")
    result.leakage = assess_leakage(
        data, target, cfg.features, train_idx, test_idx, split_strategy=cfg.split.strategy,
        entity_col=cfg.entity_col or cfg.split.group_col, time_col=cfg.split.time_col,
        observation_date_col=cfg.observation_date_col, cutoff_date=cfg.cutoff_date)
    return result


def _train_one(result: ExperimentResult, key: str, deadline: float, progress: ProgressFn) -> RunResult:
    cfg = result.config
    spec = CATALOG[key]
    method = getattr(cfg, "imbalance", "none") if cfg.is_classification else "none"
    try:
        estimator = spec.factory(cfg.split.seed, method == "class_weight" and spec.supports_class_weight)
        template = build_model_pipeline(result.prep, result.feature_groups, estimator, method, cfg.split.seed)
    except Exception as exc:  # noqa: BLE001
        return RunResult(new_id("run_"), key, spec.name, status="FAILED", error=f"{type(exc).__name__}: {exc}")
    run = evaluate_template(result, template, key, spec.name, deadline, progress)
    run.imbalance = method
    return run


def evaluate_template(result: ExperimentResult, template, algorithm: str, name: str, deadline: float = float("inf"),
                      progress: Optional[ProgressFn] = None, folds: Optional[list] = None) -> RunResult:
    """Cross-validate an unfitted pipeline on the training partition, refit, and score train/test.

    The holdout test rows are only predicted after the final refit; they never enter any fit.
    """
    progress = progress or (lambda e: None)
    cfg = result.config
    run = RunResult(run_id=new_id("run_"), algorithm=algorithm, name=name)
    X = result.data[cfg.features]
    y = result.y
    n_feat = len(cfg.features)
    n_cls = len(result.class_labels) or None
    try:
        est = template.steps[-1][1] if hasattr(template, "steps") else getattr(template, "estimator", template)
        if hasattr(est, "steps"):
            est = est.steps[-1][1]
        run.params = {k: v for k, v in est.get_params().items() if isinstance(v, (int, float, str, bool, type(None)))}
        pos = {idx: i for i, idx in enumerate(result.train_idx)}
        shape = (len(result.train_idx), len(result.class_labels)) if cfg.problem_type == ProblemType.MULTICLASS else (len(result.train_idx),)
        oof = np.full(shape, np.nan)
        start = time.perf_counter()
        folds = folds if folds is not None else training_folds(result)
        for i, (fit_idx, val_idx) in enumerate(folds):
            if time.perf_counter() > deadline:
                raise TimeoutError("Experiment time budget exhausted during cross-validation.")
            progress({"event": "fold", "model": name, "fold": i + 1, "n_folds": len(folds)})
            pipe = clone(template).fit(X.iloc[fit_idx], y[fit_idx])
            pred = predict_output(pipe, X.iloc[val_idx], cfg.problem_type, n_cls)
            rows = [pos[j] for j in val_idx]
            oof[rows] = pred
            run.fold_metrics.append(compute_metrics(cfg.problem_type, y[val_idx], pred, n_features=n_feat))
        fm = pd.DataFrame(run.fold_metrics)
        run.metrics["cv_mean"] = {k: (None if pd.isna(v) else float(v)) for k, v in fm.mean().items()}
        run.metrics["cv_std"] = {k: (None if pd.isna(v) else float(v)) for k, v in fm.std(ddof=0).items()}
        valid = ~np.isnan(oof if oof.ndim == 1 else oof[:, 0])
        run.metrics["oof"] = compute_metrics(cfg.problem_type, y[result.train_idx][valid], oof[valid], n_features=n_feat)
        run.oof_pred = oof

        # refit on the full training partition (preprocessing included)
        t0 = time.perf_counter()
        final = clone(template).fit(X.iloc[result.train_idx], y[result.train_idx])
        fit_seconds = time.perf_counter() - t0
        run.train_seconds = time.perf_counter() - start
        run.train_pred = predict_output(final, X.iloc[result.train_idx], cfg.problem_type, n_cls)
        run.metrics["train"] = compute_metrics(cfg.problem_type, y[result.train_idx], run.train_pred, n_features=n_feat)
        t1 = time.perf_counter()
        run.test_pred = predict_output(final, X.iloc[result.test_idx], cfg.problem_type, n_cls)
        run.inference_seconds = (time.perf_counter() - t1) / max(len(result.test_idx), 1) * 1000  # seconds per 1k rows
        run.metrics["test"] = compute_metrics(cfg.problem_type, y[result.test_idx], run.test_pred, n_features=n_feat)
        run.metrics["timing"] = {"final_fit_seconds": fit_seconds}
        run.pipeline = final
        run.status = "COMPLETED"
        sus = suspicious_performance(cfg.problem_type, run.metrics["cv_mean"])
        if sus:
            run.warnings.append(sus.detail)
    except Exception as exc:  # noqa: BLE001 - isolate model failures
        run.status = "FAILED"
        run.error = f"{type(exc).__name__}: {exc}"
        log.warning("Model %s failed: %s\n%s", algorithm, exc, traceback.format_exc(limit=3))
    return run


def training_folds(result: ExperimentResult) -> list:
    """The experiment's (fit, validate) folds — positions drawn only from the training partition."""
    cfg = result.config
    return list(validation_folds(result.data, result.y, result.train_idx, cfg.split, cfg.is_classification))


def add_run(result: ExperimentResult, run: RunResult) -> None:
    """Append a derived run (tuned / calibrated / imbalance variant) and refresh the best run."""
    result.runs.append(run)
    _select_best(result)


def _select_best(result: ExperimentResult) -> None:
    board = result.leaderboard()
    done = board[board["status"] == "COMPLETED"] if not board.empty else board
    metric = result.config.metric
    if not done.empty and metric in done.columns and done[metric].notna().any():
        result.best_run_id = done.iloc[0]["run_id"]


def run_experiment(df: pd.DataFrame, cfg: ExperimentConfig, prep: PrepConfig,
                   progress: Optional[ProgressFn] = None) -> ExperimentResult:
    """Run a full experiment and return the in-memory result (persist separately)."""
    progress = progress or (lambda e: None)
    result = prepare_experiment(df, cfg, prep)
    keys = list(dict.fromkeys([baseline_key(cfg.problem_type)] + cfg.models))  # baseline always included
    deadline = time.perf_counter() + cfg.max_total_seconds
    for i, key in enumerate(keys):
        if key not in CATALOG or not CATALOG[key].available:
            result.runs.append(RunResult(new_id("run_"), key, CATALOG[key].name if key in CATALOG else key,
                                         status="SKIPPED", error="Package not available."))
            continue
        if time.perf_counter() > deadline:
            result.runs.append(RunResult(new_id("run_"), key, CATALOG[key].name, status="SKIPPED",
                                         error="Experiment time budget exhausted."))
            continue
        progress({"event": "model_start", "model": CATALOG[key].name, "index": i, "total": len(keys)})
        run = _train_one(result, key, deadline, progress)
        result.runs.append(run)
        progress({"event": "model_end", "model": run.name, "status": run.status, "error": run.error,
                  "seconds": run.train_seconds, "index": i, "total": len(keys)})
    _select_best(result)
    result.status = "COMPLETED" if result.completed_runs() else "FAILED"
    result.finished_at = _now()
    return result

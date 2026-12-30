"""Hyperparameter search (random, grid, Bayesian/Optuna) on training folds only.

The final holdout test set is never touched: the objective is the mean metric
over (fit, validate) folds drawn from the training partition. All three
methods record trials into an Optuna study, so history and parameter
importance are available for every method.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone

from evaluation.metrics import compute_metrics, higher_is_better
from modeling.catalog import CATALOG
from modeling.imbalance import build_model_pipeline
from modeling.splitting import validation_folds
from modeling.trainer import ExperimentResult, RunResult, evaluate_template, predict_output

optuna.logging.set_verbosity(optuna.logging.WARNING)

# param -> ("int", lo, hi) | ("float", lo, hi, log) | ("cat", [choices])
SEARCH_SPACES: Dict[str, Dict[str, tuple]] = {
    "logreg": {"C": ("float", 1e-3, 100.0, True)},
    "dtree_clf": {"max_depth": ("int", 2, 20), "min_samples_leaf": ("int", 1, 50)},
    "rf_clf": {"n_estimators": ("int", 100, 600), "max_depth": ("int", 3, 30), "min_samples_leaf": ("int", 1, 20),
               "max_features": ("cat", ["sqrt", "log2", 0.5])},
    "et_clf": {"n_estimators": ("int", 100, 600), "max_depth": ("int", 3, 30), "min_samples_leaf": ("int", 1, 20)},
    "gb_clf": {"n_estimators": ("int", 50, 400), "learning_rate": ("float", 0.01, 0.3, True), "max_depth": ("int", 2, 6)},
    "ada_clf": {"n_estimators": ("int", 30, 400), "learning_rate": ("float", 0.01, 2.0, True)},
    "hgb_clf": {"learning_rate": ("float", 0.01, 0.3, True), "max_iter": ("int", 100, 600),
                "max_leaf_nodes": ("int", 8, 64), "l2_regularization": ("float", 1e-6, 10.0, True)},
    "xgb_clf": {"n_estimators": ("int", 100, 800), "max_depth": ("int", 2, 10), "learning_rate": ("float", 0.01, 0.3, True),
                "subsample": ("float", 0.5, 1.0, False), "colsample_bytree": ("float", 0.5, 1.0, False)},
    "lgbm_clf": {"n_estimators": ("int", 100, 800), "num_leaves": ("int", 8, 128), "learning_rate": ("float", 0.01, 0.3, True),
                 "min_child_samples": ("int", 5, 100)},
    "cat_clf": {"iterations": ("int", 200, 1000), "depth": ("int", 3, 10), "learning_rate": ("float", 0.01, 0.3, True)},
    "knn_clf": {"n_neighbors": ("int", 3, 75), "weights": ("cat", ["uniform", "distance"])},
    "svm_clf": {"C": ("float", 1e-2, 100.0, True), "gamma": ("cat", ["scale", "auto"])},
    "nb_clf": {"var_smoothing": ("float", 1e-12, 1e-6, True)},
    "ridge": {"alpha": ("float", 1e-3, 100.0, True)},
    "lasso": {"alpha": ("float", 1e-4, 10.0, True)},
    "enet": {"alpha": ("float", 1e-4, 10.0, True), "l1_ratio": ("float", 0.05, 0.95, False)},
    "dtree_reg": {"max_depth": ("int", 2, 20), "min_samples_leaf": ("int", 1, 50)},
    "rf_reg": {"n_estimators": ("int", 100, 600), "max_depth": ("int", 3, 30), "min_samples_leaf": ("int", 1, 20)},
    "et_reg": {"n_estimators": ("int", 100, 600), "max_depth": ("int", 3, 30), "min_samples_leaf": ("int", 1, 20)},
    "gb_reg": {"n_estimators": ("int", 50, 400), "learning_rate": ("float", 0.01, 0.3, True), "max_depth": ("int", 2, 6)},
    "hgb_reg": {"learning_rate": ("float", 0.01, 0.3, True), "max_iter": ("int", 100, 600), "max_leaf_nodes": ("int", 8, 64)},
    "xgb_reg": {"n_estimators": ("int", 100, 800), "max_depth": ("int", 2, 10), "learning_rate": ("float", 0.01, 0.3, True),
                "subsample": ("float", 0.5, 1.0, False)},
    "lgbm_reg": {"n_estimators": ("int", 100, 800), "num_leaves": ("int", 8, 128), "learning_rate": ("float", 0.01, 0.3, True)},
    "cat_reg": {"iterations": ("int", 200, 1000), "depth": ("int", 3, 10), "learning_rate": ("float", 0.01, 0.3, True)},
}


@dataclass
class TuneConfig:
    method: str = "optuna"  # random | grid | optuna
    n_trials: int = 30
    timeout_seconds: int = 600
    cv_folds: int = 3
    seed: int = 42
    metric: Optional[str] = None
    space: Dict[str, tuple] = field(default_factory=dict)
    grid_points: int = 3
    prune: bool = True  # Optuna median pruning across folds (early stopping of weak trials)


@dataclass
class TuneResult:
    trials: pd.DataFrame
    best_params: Dict[str, Any]
    best_score: float
    baseline_score: Optional[float]
    importance: Dict[str, float]
    seconds: float
    run: Optional[RunResult]
    metric: str


def _distribution(spec: tuple):
    kind = spec[0]
    if kind == "int":
        return optuna.distributions.IntDistribution(int(spec[1]), int(spec[2]))
    if kind == "float":
        return optuna.distributions.FloatDistribution(float(spec[1]), float(spec[2]), log=bool(spec[3]) if len(spec) > 3 else False)
    return optuna.distributions.CategoricalDistribution(list(spec[1]))


def _grid(space: Dict[str, tuple], points: int) -> List[Dict[str, Any]]:
    axes = {}
    for p, s in space.items():
        if s[0] == "int":
            axes[p] = sorted({int(round(v)) for v in np.linspace(s[1], s[2], points)})
        elif s[0] == "float":
            axes[p] = list(np.geomspace(s[1], s[2], points) if (len(s) > 3 and s[3]) else np.linspace(s[1], s[2], points))
        else:
            axes[p] = list(s[1])
    return [dict(zip(axes, combo)) for combo in itertools.product(*axes.values())]


def _sample(space: Dict[str, tuple], rng: np.random.Generator) -> Dict[str, Any]:
    out = {}
    for p, s in space.items():
        if s[0] == "int":
            out[p] = int(rng.integers(s[1], s[2] + 1))
        elif s[0] == "float":
            out[p] = float(np.exp(rng.uniform(np.log(s[1]), np.log(s[2])))) if (len(s) > 3 and s[3]) else float(rng.uniform(s[1], s[2]))
        else:
            out[p] = s[1][int(rng.integers(len(s[1])))]
    return out


def base_template(result: ExperimentResult, run: RunResult):
    spec = CATALOG[run.algorithm]
    method = getattr(run, "imbalance", "none")
    est = spec.factory(result.config.split.seed, method == "class_weight" and spec.supports_class_weight)
    return build_model_pipeline(result.prep, result.feature_groups, est, method, result.config.split.seed)


def tune(result: ExperimentResult, run: RunResult, cfg: TuneConfig,
         progress: Optional[Callable[[Dict[str, Any]], None]] = None) -> TuneResult:
    """Search hyperparameters for ``run``'s algorithm and return a refitted tuned run."""
    progress = progress or (lambda e: None)
    if run.algorithm not in CATALOG:
        raise ValueError("Only base catalog models can be tuned.")
    space = cfg.space or SEARCH_SPACES.get(run.algorithm, {})
    if not space:
        raise ValueError(f"No search space defined for {run.name}.")
    metric: str = cfg.metric or result.config.metric or ""
    hib = higher_is_better(metric)
    split = replace(result.config.split, cv_folds=cfg.cv_folds, validation="cv")
    folds = list(validation_folds(result.data, result.y, result.train_idx, split, result.config.is_classification))
    X, y = result.data[result.config.features], result.y
    template = base_template(result, run)
    n_cls = len(result.class_labels) or None
    pt = result.config.problem_type

    def score(params: Dict[str, Any], trial: Optional[optuna.Trial] = None) -> Tuple[float, float]:
        pipe = clone(template).set_params(**{f"model__{k}": v for k, v in params.items()})
        vals = []
        for i, (a, b) in enumerate(folds):
            fitted = clone(pipe).fit(X.iloc[a], y[a])
            v = compute_metrics(pt, y[b], predict_output(fitted, X.iloc[b], pt, n_cls))[metric]
            vals.append(np.nan if v is None else v)
            if trial is not None and cfg.prune:
                trial.report(float(np.nanmean(vals)), i)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.nanmean(vals)), float(np.nanstd(vals))

    dists = {p: _distribution(s) for p, s in space.items()}
    study = optuna.create_study(direction="maximize" if hib else "minimize",
                                sampler=optuna.samplers.TPESampler(seed=cfg.seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
    start = time.perf_counter()
    records: List[Dict[str, Any]] = []

    def record(params, value, std, seconds, state):
        records.append({"trial": len(records), **params, "score": value, "score_std": std, "seconds": round(seconds, 2), "state": state})
        progress({"event": "trial", "n": len(records), "total": cfg.n_trials, "score": value})

    if cfg.method == "optuna":
        def objective(trial: optuna.Trial) -> float:
            params = {}
            for p, s in space.items():
                if s[0] == "int":
                    params[p] = trial.suggest_int(p, int(s[1]), int(s[2]))
                elif s[0] == "float":
                    params[p] = trial.suggest_float(p, float(s[1]), float(s[2]), log=bool(s[3]) if len(s) > 3 else False)
                else:
                    params[p] = trial.suggest_categorical(p, list(s[1]))
            t0 = time.perf_counter()
            try:
                value, std = score(params, trial)
            except optuna.TrialPruned:
                record(params, None, None, time.perf_counter() - t0, "PRUNED")
                raise
            record(params, value, std, time.perf_counter() - t0, "COMPLETE")
            return value

        study.optimize(objective, n_trials=cfg.n_trials, timeout=cfg.timeout_seconds, catch=(ValueError,))
    else:
        candidates = _grid(space, cfg.grid_points)[: cfg.n_trials] if cfg.method == "grid" else \
            [_sample(space, np.random.default_rng(cfg.seed + i)) for i in range(cfg.n_trials)]
        for params in candidates:
            if time.perf_counter() - start > cfg.timeout_seconds:
                break
            t0 = time.perf_counter()
            try:
                value, std = score(params)
                state = "COMPLETE"
            except Exception:  # noqa: BLE001 - invalid parameter combination
                value, std, state = None, None, "FAIL"
            record(params, value, std, time.perf_counter() - t0, state)
            if value is not None and np.isfinite(value):
                study.add_trial(optuna.trial.create_trial(params=params, distributions=dists, value=value))

    trials = pd.DataFrame(records)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not done:
        raise RuntimeError("No trial completed; widen the search space or the time limit.")
    best = study.best_trial
    try:
        importance = optuna.importance.get_param_importances(study) if len(done) >= 4 and len(space) > 1 else {}
    except Exception:  # noqa: BLE001
        importance = {}
    baseline = run.metrics.get("cv_mean", {}).get(metric)

    tuned_template = clone(template).set_params(**{f"model__{k}": v for k, v in best.params.items()})
    tuned = evaluate_template(result, tuned_template, run.algorithm, f"{run.name} (tuned)")
    tuned.kind, tuned.base_run_id, tuned.imbalance = "tuned", run.run_id, getattr(run, "imbalance", "none")
    tuned.params.update(best.params)
    tuned.notes = (f"Tuned with {cfg.method} ({len(done)} trials) on {cfg.cv_folds} training folds. Its CV estimate is "
                   "optimistically biased because hyperparameters were selected on training-partition folds; "
                   "the final test set was not used.")
    return TuneResult(trials, dict(best.params), float(best.value), baseline, importance,
                      time.perf_counter() - start, tuned, metric)

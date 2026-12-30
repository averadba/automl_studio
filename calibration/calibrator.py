"""Probability calibration with independent calibration data.

``CalibratedClassifierCV`` fits the model on k-1 internal folds and the
calibrator on the remaining fold, so the calibrator never sees predictions
on its own training rows. Wrapping it in the experiment's outer CV means the
reported out-of-fold metrics are computed on rows unseen by both the model
and the calibrator. The final test set is only predicted after the refit.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import KFold, StratifiedKFold

from config.settings import CLASSIFICATION_TYPES
from modeling.trainer import ExperimentResult, RunResult, evaluate_template

METHODS = {"sigmoid": "Sigmoid (Platt)", "isotonic": "Isotonic"}


def calibrate(result: ExperimentResult, run: RunResult, method: str, cv_folds: int = 3) -> RunResult:
    if result.config.problem_type not in CLASSIFICATION_TYPES:
        raise ValueError("Calibration applies to classification models only.")
    if method not in METHODS:
        raise ValueError(f"Unknown calibration method {method}")
    if run.pipeline is None:
        raise ValueError("Model has no fitted pipeline.")
    if getattr(run, "calibration", None):
        raise ValueError("This model is already calibrated; calibrate its base model instead.")
    seed = result.config.split.seed
    # time/group strategies: unshuffled folds (time order preserved within the training fold)
    inner = StratifiedKFold(cv_folds, shuffle=True, random_state=seed) if result.config.split.strategy in ("stratified", "random") \
        else KFold(cv_folds, shuffle=False)
    template = CalibratedClassifierCV(estimator=clone(run.pipeline), method=method, cv=inner)
    cal = evaluate_template(result, template, run.algorithm, f"{run.name} + {method}")
    cal.kind, cal.calibration, cal.base_run_id = "calibrated", method, run.run_id
    cal.imbalance = getattr(run, "imbalance", "none")
    cal.threshold = 0.5
    cal.notes = (f"{METHODS[method]} calibration with {cv_folds} internal folds inside each training fold. "
                 "Re-evaluate the decision threshold on these calibrated probabilities. Explanations refer to the "
                 "underlying uncalibrated model.")
    if result.config.split.strategy == "group":
        cal.warnings.append("Internal calibration folds do not respect groups; calibration data may share entities "
                            "with the model's training rows within a fold.")
    return cal


def comparison(base: RunResult, cal: RunResult) -> Dict[str, Dict[str, Optional[float]]]:
    keys = ("brier", "log_loss", "roc_auc", "average_precision")
    return {k: {"uncalibrated": base.metrics["oof"].get(k), "calibrated": cal.metrics["oof"].get(k)} for k in keys}


def base_pipeline(run: RunResult):
    """Uncalibrated fitted pipeline used for explanations of a calibrated model (first fold's estimator)."""
    model = run.pipeline
    if isinstance(model, CalibratedClassifierCV):
        return model.calibrated_classifiers_[0].estimator
    return model


def reliability_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10):
    """Equal-frequency reliability table: mean predicted vs observed rate and counts."""
    import pandas as pd

    df = pd.DataFrame({"y": y, "p": p})
    df["bin"] = pd.qcut(df.p.rank(method="first"), q=n_bins, labels=False)
    return df.groupby("bin").agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"), n=("y", "size")).reset_index()

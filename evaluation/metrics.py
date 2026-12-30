"""Metric computation for classification and regression.

Binary decisions are always derived from the positive-class probability and an
explicit threshold, never from an estimator's default ``predict``.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from sklearn import metrics as skm

from config.settings import ProblemType

# metric -> (label, higher_is_better)
CLASSIFICATION_METRICS = {
    "accuracy": ("Accuracy", True), "balanced_accuracy": ("Balanced accuracy", True),
    "precision": ("Precision", True), "recall": ("Recall", True), "f1": ("F1", True),
    "f2": ("F2 (beta=2)", True), "specificity": ("Specificity", True), "roc_auc": ("ROC AUC", True),
    "average_precision": ("Average precision (PR AUC)", True), "mcc": ("Matthews corr.", True),
    "cohen_kappa": ("Cohen's kappa", True), "log_loss": ("Log loss", False), "brier": ("Brier score", False),
}
REGRESSION_METRICS = {
    "mae": ("MAE", False), "mse": ("MSE", False), "rmse": ("RMSE", False), "median_ae": ("Median AE", False),
    "r2": ("R²", True), "adj_r2": ("Adjusted R²", True), "mape": ("MAPE", False), "smape": ("SMAPE", False),
}
TIMING_METRICS = {"train_seconds": ("Training time (s)", False), "inference_ms_per_1k": ("Inference ms / 1k rows", False)}

DEFAULT_METRIC = {ProblemType.BINARY: "roc_auc", ProblemType.MULTICLASS: "balanced_accuracy",
                  ProblemType.REGRESSION: "rmse"}


def metric_catalog(problem_type: str) -> Dict[str, tuple]:
    if problem_type == ProblemType.REGRESSION:
        return REGRESSION_METRICS
    if problem_type == ProblemType.MULTICLASS:
        return {k: v for k, v in CLASSIFICATION_METRICS.items() if k not in ("specificity", "brier")}
    return CLASSIFICATION_METRICS


def higher_is_better(metric: str) -> bool:
    for cat in (CLASSIFICATION_METRICS, REGRESSION_METRICS, TIMING_METRICS):
        if metric in cat:
            return cat[metric][1]
    return True


def _safe(fn, *args, **kwargs) -> Optional[float]:
    try:
        v = float(fn(*args, **kwargs))
        return v if np.isfinite(v) else None
    except Exception:  # noqa: BLE001 - undefined for this partition (e.g. single class)
        return None


def binary_decisions(proba_pos: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    return (np.asarray(proba_pos) >= threshold).astype(int)


def binary_metrics(y_true: np.ndarray, proba_pos: np.ndarray, threshold: float = 0.5) -> Dict[str, Optional[float]]:
    """Metrics for encoded labels (1 = positive class)."""
    y_true = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(proba_pos, dtype=float), 1e-15, 1 - 1e-15)
    y_pred = binary_decisions(p, threshold)
    tn, fp, fn, tp = skm.confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": _safe(skm.accuracy_score, y_true, y_pred),
        "balanced_accuracy": _safe(skm.balanced_accuracy_score, y_true, y_pred),
        "precision": _safe(skm.precision_score, y_true, y_pred, zero_division=0),
        "recall": _safe(skm.recall_score, y_true, y_pred, zero_division=0),
        "f1": _safe(skm.f1_score, y_true, y_pred, zero_division=0),
        "f2": _safe(skm.fbeta_score, y_true, y_pred, beta=2, zero_division=0),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "roc_auc": _safe(skm.roc_auc_score, y_true, p),
        "average_precision": _safe(skm.average_precision_score, y_true, p),
        "mcc": _safe(skm.matthews_corrcoef, y_true, y_pred),
        "cohen_kappa": _safe(skm.cohen_kappa_score, y_true, y_pred),
        "log_loss": _safe(skm.log_loss, y_true, p, labels=[0, 1]),
        "brier": _safe(skm.brier_score_loss, y_true, p),
    }


def multiclass_metrics(y_true: np.ndarray, proba: np.ndarray) -> Dict[str, Optional[float]]:
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    labels = np.arange(proba.shape[1])
    y_pred = proba.argmax(axis=1)
    return {
        "accuracy": _safe(skm.accuracy_score, y_true, y_pred),
        "balanced_accuracy": _safe(skm.balanced_accuracy_score, y_true, y_pred),
        "precision": _safe(skm.precision_score, y_true, y_pred, average="macro", zero_division=0),
        "recall": _safe(skm.recall_score, y_true, y_pred, average="macro", zero_division=0),
        "f1": _safe(skm.f1_score, y_true, y_pred, average="macro", zero_division=0),
        "f2": _safe(skm.fbeta_score, y_true, y_pred, beta=2, average="macro", zero_division=0),
        "roc_auc": _safe(skm.roc_auc_score, y_true, proba, multi_class="ovr", average="macro", labels=labels),
        "average_precision": _safe(skm.average_precision_score, np.eye(len(labels))[y_true], proba, average="macro"),
        "mcc": _safe(skm.matthews_corrcoef, y_true, y_pred),
        "cohen_kappa": _safe(skm.cohen_kappa_score, y_true, y_pred),
        "log_loss": _safe(skm.log_loss, y_true, np.clip(proba, 1e-15, 1), labels=labels),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_features: int = 0) -> Dict[str, Optional[float]]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    mse = _safe(skm.mean_squared_error, y_true, y_pred)
    r2 = _safe(skm.r2_score, y_true, y_pred)
    adj = None
    if r2 is not None and n_features and n - n_features - 1 > 0:
        adj = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    # MAPE is undefined / unstable when actuals are zero or near zero
    mape = None
    if n and np.min(np.abs(y_true)) > 1e-8 * max(1.0, np.abs(y_true).max()):
        mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    denom = np.abs(y_true) + np.abs(y_pred)
    smape = float(np.mean(np.where(denom == 0, 0, 2 * np.abs(y_pred - y_true) / np.where(denom == 0, 1, denom))) * 100) if n else None
    return {
        "mae": _safe(skm.mean_absolute_error, y_true, y_pred), "mse": mse,
        "rmse": float(np.sqrt(mse)) if mse is not None else None,
        "median_ae": _safe(skm.median_absolute_error, y_true, y_pred), "r2": r2, "adj_r2": adj,
        "mape": mape, "smape": smape,
    }


def compute_metrics(problem_type: str, y_true, prediction, threshold: float = 0.5,
                    n_features: int = 0) -> Dict[str, Optional[float]]:
    """Dispatch on problem type. ``prediction`` is P(positive), class probabilities, or values."""
    if problem_type == ProblemType.BINARY:
        return binary_metrics(y_true, prediction, threshold)
    if problem_type == ProblemType.MULTICLASS:
        return multiclass_metrics(y_true, prediction)
    return regression_metrics(y_true, prediction, n_features)

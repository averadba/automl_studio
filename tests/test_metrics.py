import numpy as np
import pytest
from sklearn import metrics as skm

from config.settings import ProblemType
from evaluation.charts import threshold_metrics_frame
from evaluation.metrics import binary_metrics, compute_metrics, regression_metrics
from modeling.trainer import encode_target

import pandas as pd


@pytest.mark.parametrize("threshold", [0.1, 0.35, 0.5, 0.77])
def test_threshold_metrics_match_independent_confusion_matrix(threshold):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = skm.confusion_matrix(y, pred).ravel()
    m = binary_metrics(y, p, threshold)
    assert m["precision"] == pytest.approx(tp / (tp + fp))
    assert m["recall"] == pytest.approx(tp / (tp + fn))
    assert m["specificity"] == pytest.approx(tn / (tn + fp))
    assert m["accuracy"] == pytest.approx((tp + tn) / len(y))
    row = threshold_metrics_frame(y, p).set_index("threshold").loc[round(threshold, 2)]
    if abs(round(threshold, 2) - threshold) < 1e-12:
        assert (row.tp, row.fp, row.fn, row.tn) == (tp, fp, fn, tn)


def test_positive_class_mapping():
    y = pd.Series(["Yes", "No", "No", "Yes", "No"])
    enc, labels = encode_target(y, ProblemType.BINARY, "Yes")
    assert labels == ["No", "Yes"] and enc.tolist() == [1, 0, 0, 1, 0]
    enc2, labels2 = encode_target(y, ProblemType.BINARY, "No")
    assert labels2 == ["Yes", "No"] and enc2.tolist() == [0, 1, 1, 0, 1]
    with pytest.raises(ValueError):
        encode_target(y, ProblemType.BINARY, "Maybe")


def test_multiclass_and_regression_metrics():
    y = np.array([0, 1, 2, 2, 1, 0])
    proba = np.eye(3)[y] * 0.8 + 0.2 / 3
    m = compute_metrics(ProblemType.MULTICLASS, y, proba)
    assert m["accuracy"] == 1.0 and m["roc_auc"] == 1.0
    r = regression_metrics(np.array([0.0, 2.0, 4.0]), np.array([1.0, 2.0, 3.0]), n_features=1)
    assert r["mape"] is None  # undefined when an actual is zero
    assert r["mae"] == pytest.approx(2 / 3) and r["smape"] is not None


def test_single_class_partition_yields_none_not_crash():
    m = binary_metrics(np.zeros(10, dtype=int), np.linspace(0, 1, 10))
    assert m["roc_auc"] is None

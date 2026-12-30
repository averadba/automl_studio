"""Drift and performance monitoring.

Data drift (inputs / predictions changing) is reported separately from
observed performance deterioration, which requires actual outcomes. The
module never claims concept drift is confirmed: with outcomes it reports a
measured performance change and recommends investigation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class MonitorThresholds:
    psi_warning: float = 0.10
    psi_critical: float = 0.25
    p_value: float = 0.01
    missing_increase: float = 0.05  # absolute increase in missing rate
    volume_change: float = 0.50  # relative change in row count
    performance_drop: float = 0.05  # absolute drop in the monitored metric

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def psi(ref: pd.Series, cur: pd.Series, bins: int = 10, categorical: bool = False, eps: float = 1e-4) -> float:
    """Population stability index; numeric bins are reference quantiles."""
    ref, cur = ref.dropna(), cur.dropna()
    if ref.empty or cur.empty:
        return float("nan")
    if categorical:
        top = ref.astype(str).value_counts().index[:20]
        r = ref.astype(str).where(ref.astype(str).isin(top), "__other__").value_counts(normalize=True)
        c = cur.astype(str).where(cur.astype(str).isin(top), "__other__").value_counts(normalize=True)
        cats = r.index.union(c.index)
        r, c = r.reindex(cats, fill_value=0).to_numpy(), c.reindex(cats, fill_value=0).to_numpy()
    else:
        edges = np.unique(np.quantile(ref.astype(float), np.linspace(0, 1, bins + 1)))
        if len(edges) < 3:
            return 0.0 if np.allclose(ref.mean(), cur.mean()) else float("nan")
        edges[0], edges[-1] = -np.inf, np.inf
        r = np.histogram(ref.astype(float), edges)[0] / len(ref)
        c = np.histogram(cur.astype(float), edges)[0] / len(cur)
    r, c = np.clip(r, eps, None), np.clip(c, eps, None)
    return float(np.sum((c - r) * np.log(c / r)))


def _severity(value: float, warn: float, crit: float) -> str:
    if value is None or np.isnan(value):
        return "info"
    return "critical" if value >= crit else "warning" if value >= warn else "ok"


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, kinds: Dict[str, str], th: MonitorThresholds) -> pd.DataFrame:
    rows = []
    for f in ref.columns:
        if f not in cur.columns:
            continue
        kind = kinds.get(f, "numeric")
        r, c = ref[f], cur[f]
        if kind == "datetime":
            r, c = pd.to_datetime(r).astype("int64"), pd.to_datetime(c).astype("int64")
            kind = "numeric"
        cat = kind != "numeric"
        value = psi(r, c, categorical=cat)
        if cat:
            cats = r.astype(str).value_counts().index[:20]
            table = pd.crosstab(pd.concat([r, c]).astype(str).where(lambda s: s.isin(cats), "__other__"),
                                np.r_[np.zeros(len(r)), np.ones(len(c))])
            p = stats.chi2_contingency(table)[1] if table.shape[0] > 1 else 1.0
            test = "chi-square"
        else:
            rr, cc = pd.to_numeric(r, errors="coerce").dropna(), pd.to_numeric(c, errors="coerce").dropna()
            p = stats.ks_2samp(rr, cc).pvalue if len(rr) and len(cc) else np.nan
            test = "Kolmogorov-Smirnov"
        rows.append({"feature": f, "type": "categorical" if cat else "numeric", "psi": value, "test": test, "p_value": float(p),
                     "missing_reference": float(ref[f].isna().mean()), "missing_current": float(cur[f].isna().mean()),
                     "severity": _severity(value, th.psi_warning, th.psi_critical)})
    out = pd.DataFrame(rows)
    if len(out):
        out["statistically_different"] = out.p_value < th.p_value
    return out.sort_values("psi", ascending=False, na_position="last").reset_index(drop=True) if len(out) else out


def schema_changes(expected: List[str], current_cols: List[str], ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = [{"column": c, "change": "missing in current data", "severity": "critical"} for c in expected if c not in current_cols]
    rows += [{"column": c, "change": "new column (ignored by model)", "severity": "info"} for c in current_cols if c not in expected]
    for c in expected:
        if c in ref.columns and c in cur.columns:
            rn, cn = pd.api.types.is_numeric_dtype(ref[c]), pd.api.types.is_numeric_dtype(cur[c])
            if rn != cn:
                rows.append({"column": c, "change": f"type changed ({ref[c].dtype} → {cur[c].dtype})", "severity": "warning"})
    return pd.DataFrame(rows, columns=["column", "change", "severity"])


def performance(problem_type: str, y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, Optional[float]]:
    from evaluation.metrics import compute_metrics

    m = compute_metrics(problem_type, y_true, scores, threshold)
    if problem_type == "binary_classification":
        m["mean_predicted"] = float(np.mean(scores))
        m["observed_rate"] = float(np.mean(y_true))
    return m


def run_monitor(package, current: pd.DataFrame, current_scores: np.ndarray, reference: Optional[pd.DataFrame] = None,
                reference_scores: Optional[np.ndarray] = None, actuals: Optional[np.ndarray] = None,
                th: Optional[MonitorThresholds] = None) -> Dict[str, Any]:
    """Compare a current scoring period with a reference (default: training baseline)."""
    th = th or MonitorThresholds()
    ref = reference if reference is not None else package.baseline_features
    ref_scores = reference_scores if reference_scores is not None else package.baseline_scores
    kinds = {f: k for k, cols in package.feature_groups.items() for f in cols}
    feats = [f for f in package.features if f in current.columns]
    volume = {"reference_rows": int(len(ref)), "current_rows": int(len(current)),
              "relative_change": (len(current) - len(ref)) / max(len(ref), 1)}
    volume["severity"] = "warning" if abs(volume["relative_change"]) > th.volume_change and reference is not None else "info"
    drift = feature_drift(ref[feats], current[feats], kinds, th)
    missing = drift[["feature", "missing_reference", "missing_current"]].copy() if len(drift) else pd.DataFrame()
    if len(missing):
        missing["increase"] = missing.missing_current - missing.missing_reference
        missing["severity"] = np.where(missing.increase > th.missing_increase, "warning", "ok")
    pred = {"psi": psi(pd.Series(ref_scores), pd.Series(current_scores)) if ref_scores is not None else float("nan"),
            "reference_mean": float(np.mean(ref_scores)) if ref_scores is not None else None,
            "current_mean": float(np.mean(current_scores))}
    if package.problem_type == "binary_classification":
        t = package.threshold
        pred["reference_positive_rate"] = float(np.mean(np.asarray(ref_scores) >= t)) if ref_scores is not None else None
        pred["current_positive_rate"] = float(np.mean(np.asarray(current_scores) >= t))
    pred["severity"] = _severity(pred["psi"], th.psi_warning, th.psi_critical)

    perf = None
    if actuals is not None:
        mask = ~pd.isna(actuals)
        y = np.asarray(actuals)[mask]
        s = np.asarray(current_scores)[mask]
        cur_m = performance(package.problem_type, y, s, package.threshold)
        base_m = package.metrics.get("test") or {}
        from evaluation.metrics import DEFAULT_METRIC, higher_is_better

        key = DEFAULT_METRIC[package.problem_type]
        drop = None
        if cur_m.get(key) is not None and base_m.get(key) is not None:
            drop = (base_m[key] - cur_m[key]) if higher_is_better(key) else (cur_m[key] - base_m[key])
        target_drift = psi(pd.Series(package.baseline_target), pd.Series(y),
                           categorical=package.problem_type != "regression") if package.baseline_target is not None else None
        perf = {"n_with_outcomes": int(mask.sum()), "metric": key, "baseline": base_m.get(key), "current": cur_m.get(key),
                "deterioration": drop, "metrics": cur_m, "target_psi": target_drift,
                "severity": "critical" if drop is not None and drop > 2 * th.performance_drop else
                "warning" if drop is not None and drop > th.performance_drop else "ok"}
    return {"volume": volume, "schema": schema_changes(package.features, list(current.columns), ref, current),
            "drift": drift, "missing": missing, "prediction": pred, "performance": perf,
            "recommendations": recommendations(drift, pred, perf, th)}


def recommendations(drift: pd.DataFrame, pred: Dict[str, Any], perf: Optional[Dict[str, Any]], th: MonitorThresholds) -> List[str]:
    out = []
    crit = drift[drift.severity == "critical"].feature.tolist() if len(drift) else []
    warn = drift[drift.severity == "warning"].feature.tolist() if len(drift) else []
    if crit:
        out.append(f"Significant input drift (PSI ≥ {th.psi_critical}) in: {', '.join(crit[:8])}. Investigate data "
                   "sources and population changes.")
    elif warn:
        out.append(f"Moderate input drift in: {', '.join(warn[:8])}. Keep monitoring.")
    if pred.get("severity") in ("warning", "critical"):
        out.append("The prediction distribution has shifted relative to the reference.")
    if perf is None:
        if crit or pred.get("severity") == "critical":
            out.append("Performance impact is unknown without actual outcomes; collect outcomes before deciding to retrain. "
                       "Data drift alone does not confirm concept drift.")
    elif perf["severity"] in ("warning", "critical"):
        out.append(f"Observed {perf['metric']} deteriorated by {perf['deterioration']:.4f} versus the holdout baseline on "
                   f"{perf['n_with_outcomes']:,} outcomes. This may reflect concept drift or population change; investigate, "
                   "and consider retraining. No automatic retraining or promotion is performed.")
    else:
        out.append("Observed performance on available outcomes is within tolerance of the baseline.")
    if not out:
        out.append("No material drift detected.")
    return out

"""Dataset and variable-level profiling.

Profiles flag *potential* issues (identifiers, constants, leakage candidates)
without assuming they are errors; the user decides what to do.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config.settings import (HIGH_CARDINALITY_ABS, HIGH_CARDINALITY_RATIO, ID_UNIQUE_RATIO,
                             RARE_CATEGORY_FRACTION)

LEAKAGE_NAME_HINTS = ("outcome", "result", "after", "post_", "exit", "label", "target", "final", "resolved",
                      "closed", "churn_date", "termination")


def infer_column_types(df: pd.DataFrame) -> Dict[str, str]:
    """Classify columns as numeric, categorical, boolean or datetime."""
    types: Dict[str, str] = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            types[col] = "boolean"
        elif pd.api.types.is_datetime64_any_dtype(s):
            types[col] = "datetime"
        elif pd.api.types.is_numeric_dtype(s):
            # low-cardinality integers are still numeric; the user can override
            types[col] = "numeric"
        else:
            types[col] = "categorical"
    return types


@dataclass
class DatasetProfile:
    n_rows: int
    n_cols: int
    memory_mb: float
    duplicate_rows: int
    missing_cells: int
    column_types: Dict[str, str]
    numeric: pd.DataFrame
    categorical: pd.DataFrame
    flags: List[Dict[str, str]] = field(default_factory=list)
    target_summary: Optional[pd.DataFrame] = None

    def overview(self) -> pd.DataFrame:
        rows = [("Records", self.n_rows), ("Columns", self.n_cols), ("Memory (MB)", round(self.memory_mb, 2)),
                ("Duplicate records", self.duplicate_rows), ("Missing cells", self.missing_cells),
                ("Numeric variables", sum(t == "numeric" for t in self.column_types.values())),
                ("Categorical variables", sum(t in ("categorical", "boolean") for t in self.column_types.values())),
                ("Datetime variables", sum(t == "datetime" for t in self.column_types.values()))]
        return pd.DataFrame(rows, columns=["Measure", "Value"])

    def flags_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.flags, columns=["column", "issue", "severity", "detail"])


def _numeric_profile(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        valid = s.dropna()
        q1, q3 = (valid.quantile(.25), valid.quantile(.75)) if len(valid) else (np.nan, np.nan)
        iqr = q3 - q1
        outliers = int(((valid < q1 - 1.5 * iqr) | (valid > q3 + 1.5 * iqr)).sum()) if len(valid) else 0
        rows.append({
            "column": c, "missing": int(s.isna().sum()), "missing_pct": float(s.isna().mean() * 100),
            "unique": int(valid.nunique()), "mean": valid.mean(), "median": valid.median(), "std": valid.std(),
            "min": valid.min(), "p01": valid.quantile(.01) if len(valid) else np.nan, "p05": valid.quantile(.05) if len(valid) else np.nan,
            "p25": q1, "p75": q3, "p95": valid.quantile(.95) if len(valid) else np.nan,
            "p99": valid.quantile(.99) if len(valid) else np.nan, "max": valid.max(), "iqr": iqr,
            "skewness": valid.skew(), "kurtosis": valid.kurt(), "outliers_iqr": outliers,
            "zeros": int((valid == 0).sum()), "negatives": int((valid < 0).sum()),
        })
    return pd.DataFrame(rows)


def _categorical_profile(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c]
        vc = s.value_counts(dropna=True)
        n_valid = int(vc.sum())
        rare = int((vc / max(n_valid, 1) < RARE_CATEGORY_FRACTION).sum())
        rows.append({
            "column": c, "missing": int(s.isna().sum()), "missing_pct": float(s.isna().mean() * 100),
            "unique": int(vc.size), "top": str(vc.index[0]) if vc.size else None,
            "top_freq": int(vc.iloc[0]) if vc.size else 0,
            "top_pct": float(vc.iloc[0] / n_valid * 100) if vc.size else 0.0, "rare_categories": rare,
        })
    return pd.DataFrame(rows)


def _association_strength(x: pd.Series, y: pd.Series) -> Optional[float]:
    """Crude univariate association in [0, 1] used only to flag potential leakage."""
    mask = x.notna() & y.notna()
    x, y = x[mask], y[mask]
    if len(x) < 30 or x.nunique() < 2 or y.nunique() < 2:
        return None
    if not pd.api.types.is_numeric_dtype(x) and x.nunique() > 0.5 * len(x):
        return None  # identifier-like: correlation ratio is trivially ~1
    if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_numeric_dtype(y) and y.nunique() > 2:
        return None  # nominal multiclass target: linear correlation is not meaningful
    y_num = pd.Series(pd.factorize(y)[0], index=y.index) if not pd.api.types.is_numeric_dtype(y) else y.astype(float)
    if pd.api.types.is_numeric_dtype(x):
        return float(abs(np.corrcoef(x.astype(float), y_num)[0, 1]))
    # categorical: share of variance in y explained by category means (correlation ratio)
    means = y_num.groupby(x).transform("mean")
    denom = ((y_num - y_num.mean()) ** 2).sum()
    return float(np.sqrt(((means - y_num.mean()) ** 2).sum() / denom)) if denom else None


def profile_dataset(df: pd.DataFrame, target: Optional[str] = None,
                    column_types: Optional[Dict[str, str]] = None) -> DatasetProfile:
    """Compute the full profile for an in-memory DataFrame."""
    types = column_types or infer_column_types(df)
    num_cols = [c for c, t in types.items() if t == "numeric"]
    cat_cols = [c for c, t in types.items() if t in ("categorical", "boolean")]
    n = len(df)
    flags: List[Dict[str, str]] = []

    for c in df.columns:
        nunique = df[c].nunique(dropna=True)
        miss = df[c].isna().mean()
        if nunique <= 1:
            flags.append({"column": c, "issue": "Constant variable", "severity": "warning",
                          "detail": "One or zero distinct values; carries no information."})
        looks_like_id = n > 0 and c != target and (
            (types[c] == "categorical" and nunique / n >= ID_UNIQUE_RATIO)
            or (pd.api.types.is_integer_dtype(df[c]) and nunique == n))
        if looks_like_id:
            flags.append({"column": c, "issue": "Potential identifier", "severity": "info",
                          "detail": f"{nunique:,} unique values across {n:,} rows; usually excluded from features."})
        elif types[c] in ("categorical",) and (nunique > HIGH_CARDINALITY_ABS and nunique / max(n, 1) > HIGH_CARDINALITY_RATIO / 10):
            flags.append({"column": c, "issue": "High cardinality", "severity": "info",
                          "detail": f"{nunique:,} categories; consider frequency encoding or grouping."})
        if miss > 0.4:
            flags.append({"column": c, "issue": "High missingness", "severity": "warning",
                          "detail": f"{miss:.0%} missing. Check whether missingness itself is informative."})
        if target and c != target and any(h in c.lower() for h in LEAKAGE_NAME_HINTS):
            flags.append({"column": c, "issue": "Potential leakage (name)", "severity": "warning",
                          "detail": "Name suggests information recorded after the outcome. Verify availability at prediction time."})

    target_summary = None
    if target and target in df.columns:
        y = df[target]
        for c in df.columns:
            if c == target or types[c] == "datetime":
                continue
            strength = _association_strength(df[c], y)
            if strength is not None and strength > 0.9:
                flags.append({"column": c, "issue": "Potential leakage (association)", "severity": "warning",
                              "detail": f"Univariate association with target is {strength:.2f}; unusually strong."})
            # missingness pattern perfectly aligned with the target is another leakage tell
            if df[c].isna().any():
                miss_assoc = _association_strength(df[c].isna().astype(int), y)
                if miss_assoc is not None and miss_assoc > 0.9:
                    flags.append({"column": c, "issue": "Potential leakage (missingness)", "severity": "warning",
                                  "detail": "Missingness is almost perfectly aligned with the target."})
        if types.get(target) == "numeric" and y.nunique() > 15:
            target_summary = y.describe().to_frame("value").reset_index().rename(columns={"index": "statistic"})
        else:
            vc = y.value_counts(dropna=False)
            target_summary = pd.DataFrame({"class": vc.index.astype(str), "count": vc.values,
                                           "pct": (vc.values / vc.sum() * 100).round(2)})

    return DatasetProfile(
        n_rows=n, n_cols=df.shape[1], memory_mb=float(df.memory_usage(deep=True).sum() / 1e6),
        duplicate_rows=int(df.duplicated().sum()), missing_cells=int(df.isna().sum().sum()), column_types=types,
        numeric=_numeric_profile(df, num_cols), categorical=_categorical_profile(df, cat_cols),
        flags=flags, target_summary=target_summary,
    )


def missingness_matrix(df: pd.DataFrame, max_rows: int = 500, seed: int = 0) -> pd.DataFrame:
    """Boolean missing-value matrix on a bounded sample for heatmaps."""
    sample = df.sample(min(max_rows, len(df)), random_state=seed) if len(df) > max_rows else df
    return sample.isna().astype(int)


def profile_to_excel(profile: DatasetProfile) -> bytes:
    import io

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        profile.overview().to_excel(writer, sheet_name="overview", index=False)
        profile.numeric.to_excel(writer, sheet_name="numeric", index=False)
        profile.categorical.to_excel(writer, sheet_name="categorical", index=False)
        profile.flags_df().to_excel(writer, sheet_name="flags", index=False)
        if profile.target_summary is not None:
            profile.target_summary.to_excel(writer, sheet_name="target", index=False)
    return buf.getvalue()

"""Global and local explanations.

Explanations describe how the *model* uses features; they are associations,
not causal effects. For calibrated models, SHAP explains the underlying
uncalibrated model and says so; PDP/ICE use the final (calibrated) predictor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.inspection import partial_dependence, permutation_importance

from calibration.calibrator import base_pipeline
from config.settings import ProblemType

TREE_MODULES = ("sklearn.ensemble", "sklearn.tree", "xgboost", "lightgbm", "catboost")
MARGIN_MODELS = ("XGB", "LGBM", "CatBoost", "GradientBoosting", "HistGradientBoosting")
LINEAR = ("LogisticRegression", "LinearRegression", "Ridge", "Lasso", "ElasticNet")


@dataclass
class ShapResult:
    values: np.ndarray  # (n, f) for the explained output
    base_value: float
    data: np.ndarray  # transformed feature matrix
    feature_names: List[str]
    raw: pd.DataFrame  # original input rows
    scale: str  # human-readable output scale
    explainer: str
    explains_calibrated: bool


def transform_features(pipe, X: pd.DataFrame):
    """Apply every pipeline step except samplers and the estimator."""
    Xt = X
    for name, step in pipe.steps[:-1]:
        if name == "sampler":
            continue
        Xt = step.transform(Xt)
    return np.asarray(Xt, dtype=float)


def feature_names(pipe, n: int) -> List[str]:
    try:
        names = list(pipe.named_steps["prep"].get_feature_names_out())
        return [str(x).split("__", 1)[-1] for x in names] if len(names) == n else [f"f{i}" for i in range(n)]
    except Exception:  # noqa: BLE001
        return [f"f{i}" for i in range(n)]


def _scale(model, problem_type: str, explainer: str) -> str:
    if problem_type == ProblemType.REGRESSION:
        return "target units"
    cls = type(model).__name__
    if explainer == "tree" and any(m in cls for m in MARGIN_MODELS):
        return "log-odds (model margin) of the explained class"
    if explainer == "linear":
        return "log-odds of the explained class"
    return "probability of the explained class"


def compute_shap(run, X: pd.DataFrame, background: pd.DataFrame, problem_type: str, class_index: int = 1,
                 max_rows: int = 500, seed: int = 0) -> ShapResult:
    import shap

    pipe = base_pipeline(run)
    calibrated = getattr(run, "calibration", None) is not None
    X = X.sample(min(max_rows, len(X)), random_state=seed) if len(X) > max_rows else X
    bg = background.sample(min(200, len(background)), random_state=seed)
    Xt, Bt = transform_features(pipe, X), transform_features(pipe, bg)
    model = pipe.steps[-1][1]
    names = feature_names(pipe, Xt.shape[1])
    kind = "permutation"
    values = base = None
    is_clf = problem_type != ProblemType.REGRESSION
    try:
        if type(model).__module__.startswith(TREE_MODULES) and "Dummy" not in type(model).__name__ \
                and "AdaBoost" not in type(model).__name__:
            ex = shap.TreeExplainer(model)
            sv = ex(Xt, check_additivity=False)
            kind = "tree"
        elif type(model).__name__ in LINEAR:
            ex = shap.LinearExplainer(model, Bt)
            sv = ex(Xt)
            kind = "linear"
        else:
            raise TypeError
    except Exception:  # noqa: BLE001 - fall back to a model-agnostic explainer
        if is_clf:
            def f(a):
                return model.predict_proba(a)[:, class_index]
        else:
            f = model.predict
        ex = shap.PermutationExplainer(f, shap.maskers.Independent(Bt, max_samples=100))
        sv = ex(Xt, max_evals=2 * Xt.shape[1] + 1 if Xt.shape[1] > 50 else "auto")
        kind = "permutation"
    values = np.asarray(sv.values)
    base = np.asarray(sv.base_values)
    if values.ndim == 3:  # (n, f, outputs)
        idx = class_index if values.shape[2] > class_index else values.shape[2] - 1
        values, base = values[:, :, idx], base[:, idx] if base.ndim == 2 else base
    base_value = float(np.mean(base))
    return ShapResult(values, base_value, Xt, names, X.reset_index(drop=True), _scale(model, problem_type, kind), kind, calibrated)


def mean_abs_shap(res: ShapResult, top: int = 20) -> pd.DataFrame:
    imp = pd.DataFrame({"feature": res.feature_names, "mean_abs_shap": np.abs(res.values).mean(axis=0)})
    return imp.sort_values("mean_abs_shap", ascending=False).head(top).reset_index(drop=True)


def shap_bar_fig(res: ShapResult, top: int = 20) -> go.Figure:
    imp = mean_abs_shap(res, top)
    fig = px.bar(imp, x="mean_abs_shap", y="feature", orientation="h", labels={"mean_abs_shap": f"Mean |SHAP| ({res.scale})"})
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=max(320, 26 * len(imp)), margin=dict(l=10, r=10, t=30, b=10), title="Global importance (mean |SHAP|)")
    return fig


def beeswarm_fig(res: ShapResult, top: int = 15, seed: int = 0) -> go.Figure:
    order = mean_abs_shap(res, top)["feature"].tolist()
    idx = [res.feature_names.index(f) for f in order]
    rng = np.random.default_rng(seed)
    rows = []
    for rank, j in enumerate(idx):
        col = res.data[:, j]
        lo, hi = np.nanpercentile(col, 5), np.nanpercentile(col, 95)
        norm = np.clip((col - lo) / (hi - lo), 0, 1) if hi > lo else np.full_like(col, 0.5)
        rows.append(pd.DataFrame({"shap": res.values[:, j], "feature": order[rank], "y": rank + rng.uniform(-0.3, 0.3, len(col)),
                                  "value (normalized)": norm}))
    df = pd.concat(rows)
    fig = px.scatter(df, x="shap", y="y", color="value (normalized)", color_continuous_scale="RdBu_r", opacity=0.7,
                     hover_data={"feature": True, "y": False})
    fig.update_yaxes(tickvals=list(range(len(order))), ticktext=order, autorange="reversed", title="")
    fig.update_xaxes(title=f"SHAP value ({res.scale})")
    fig.add_vline(x=0, line_color="grey")
    fig.update_layout(height=max(360, 30 * len(order)), margin=dict(l=10, r=10, t=30, b=10), title="SHAP beeswarm")
    return fig


def waterfall_fig(res: ShapResult, i: int, top: int = 12) -> go.Figure:
    vals = res.values[i]
    order = np.argsort(-np.abs(vals))
    keep, rest = order[:top], order[top:]
    labels = [f"{res.feature_names[j]} = {res.data[i, j]:.3g}" for j in keep]
    contrib = list(vals[keep])
    if len(rest):
        labels.append(f"{len(rest)} other features")
        contrib.append(float(vals[rest].sum()))
    fig = go.Figure(go.Waterfall(orientation="h", y=["Base value"] + labels + ["Model output"],
                                 x=[res.base_value] + contrib + [0],
                                 measure=["absolute"] + ["relative"] * len(contrib) + ["total"],
                                 decreasing={"marker": {"color": "#29B5E8"}}, increasing={"marker": {"color": "#D45B90"}}))
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=max(360, 30 * (len(labels) + 2)), margin=dict(l=10, r=10, t=30, b=10),
                      title=f"Contributions to this prediction ({res.scale})")
    return fig


def local_contributions(res: ShapResult, i: int) -> pd.DataFrame:
    df = pd.DataFrame({"feature": res.feature_names, "value": res.data[i], "shap": res.values[i]})
    df["direction"] = np.where(df.shap > 0, "towards", "against")
    return df.reindex(df.shap.abs().sort_values(ascending=False).index).reset_index(drop=True)


def permutation_importance_frame(model, X: pd.DataFrame, y: np.ndarray, scoring: Optional[str], n_repeats: int = 5,
                                 max_rows: int = 2000, seed: int = 0) -> pd.DataFrame:
    if len(X) > max_rows:
        sel = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[sel], y[sel]
    r = permutation_importance(model, X, y, scoring=scoring, n_repeats=n_repeats, random_state=seed, n_jobs=1)
    return pd.DataFrame({"feature": X.columns, "importance_mean": r.importances_mean, "importance_std": r.importances_std}) \
        .sort_values("importance_mean", ascending=False).reset_index(drop=True)


def native_importance(run) -> Optional[pd.DataFrame]:
    pipe = base_pipeline(run)
    model = pipe.steps[-1][1]
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
        label = "impurity/gain importance"
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        vals = np.abs(coef).mean(axis=0) if coef.ndim == 2 else np.abs(coef)
        label = "|coefficient| (on scaled inputs)"
    else:
        return None
    names = feature_names(pipe, len(vals))
    return pd.DataFrame({"feature": names, "importance": vals, "type": label}).sort_values("importance", ascending=False) \
        .reset_index(drop=True)


def pdp_ice_fig(model, X: pd.DataFrame, feature: str, categorical: bool, class_label: str = "",
                max_rows: int = 300, seed: int = 0) -> go.Figure:
    X = X.sample(min(max_rows, len(X)), random_state=seed) if len(X) > max_rows else X
    if not categorical and pd.api.types.is_integer_dtype(X[feature]):
        X = X.assign(**{feature: X[feature].astype(float)})  # sklearn rejects integer PDP grids
    kind = "average" if categorical else "both"
    pd_res = partial_dependence(model, X, [feature], kind=kind, grid_resolution=25,
                                categorical_features=[feature] if categorical else None)
    grid = pd_res["grid_values"][0]
    fig = go.Figure()
    if not categorical:
        ice = pd_res["individual"][0]
        for k in range(min(60, ice.shape[0])):
            fig.add_scatter(x=grid, y=ice[k], mode="lines", line=dict(width=0.6, color="rgba(41,181,232,0.25)"),
                            showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=grid, y=pd_res["average"][0], mode="lines", line=dict(width=3, color="#11567F"), name="Average (PDP)")
    else:
        fig.add_bar(x=[str(g) for g in grid], y=pd_res["average"][0], name="Average (PDP)")
    fig.update_xaxes(title=feature)
    fig.update_yaxes(title=f"Predicted {'P(' + class_label + ')' if class_label else 'value'}")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                      title="Partial dependence" + ("" if categorical else " with individual conditional expectation (ICE)"))
    return fig

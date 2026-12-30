"""Plotly figure builders for profiling and evaluation (no Streamlit dependency)."""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn import metrics as skm
from sklearn.calibration import calibration_curve

PALETTE = ["#29B5E8", "#11567F", "#FF9F36", "#7D44CF", "#5CB85C", "#D45B90", "#8A999E"]


def _layout(fig: go.Figure, title: str = "", height: int = 380) -> go.Figure:
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                      colorway=PALETTE, legend=dict(orientation="h", y=-0.2))
    return fig


# ---- profiling ---------------------------------------------------------------------

def histogram(df: pd.DataFrame, col: str, color: Optional[str] = None) -> go.Figure:
    return _layout(px.histogram(df, x=col, color=color, nbins=40, marginal="box", barmode="overlay", opacity=0.75),
                   f"Distribution of {col}")


def box(df: pd.DataFrame, col: str, by: Optional[str] = None) -> go.Figure:
    return _layout(px.box(df, x=by, y=col, color=by, points="outliers"), f"{col} box plot")


def violin(df: pd.DataFrame, col: str, by: Optional[str] = None) -> go.Figure:
    return _layout(px.violin(df, x=by, y=col, color=by, box=True), f"{col} violin plot")


def scatter(df: pd.DataFrame, x: str, y: str, color: Optional[str] = None, max_points: int = 5000) -> go.Figure:
    sample = df.sample(max_points, random_state=0) if len(df) > max_points else df
    return _layout(px.scatter(sample, x=x, y=y, color=color, opacity=0.6), f"{y} vs {x}")


def correlation_heatmap(df: pd.DataFrame, cols: List[str], method: str = "pearson") -> go.Figure:
    corr = df[cols].corr(method=method)
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto")
    return _layout(fig, f"{method.title()} correlation", height=max(380, 28 * len(cols)))


def missing_heatmap(miss: pd.DataFrame) -> go.Figure:
    fig = px.imshow(miss.T, color_continuous_scale=[[0, "#E8EEF2"], [1, "#11567F"]], aspect="auto",
                    labels=dict(x="Sampled row", y="Column", color="Missing"))
    fig.update_coloraxes(showscale=False)
    return _layout(fig, "Missing values (dark = missing)", height=max(300, 22 * miss.shape[1]))


def missing_bar(df: pd.DataFrame) -> go.Figure:
    pct = (df.isna().mean() * 100).sort_values(ascending=False)
    pct = pct[pct > 0]
    return _layout(px.bar(x=pct.index, y=pct.values, labels={"x": "Column", "y": "% missing"}), "Missingness by column")


def frequency_bar(df: pd.DataFrame, col: str, top: int = 25) -> go.Figure:
    vc = df[col].astype(str).value_counts(dropna=False).head(top)
    return _layout(px.bar(x=vc.values, y=vc.index, orientation="h", labels={"x": "Count", "y": col}),
                   f"Top {min(top, len(vc))} categories of {col}", height=max(300, 22 * len(vc)))


def target_distribution(df: pd.DataFrame, target: str, is_numeric: bool) -> go.Figure:
    if is_numeric:
        return histogram(df, target)
    vc = df[target].astype(str).value_counts()
    return _layout(px.bar(x=vc.index, y=vc.values, labels={"x": target, "y": "Count"}, color=vc.index),
                   f"Target distribution: {target}")


def feature_vs_target(df: pd.DataFrame, feature: str, target: str, feature_numeric: bool,
                      target_numeric: bool) -> go.Figure:
    if feature_numeric and target_numeric:
        return scatter(df, feature, target)
    if feature_numeric:
        return box(df, feature, by=target)
    if target_numeric:
        return box(df.assign(**{feature: df[feature].astype(str)}), target, by=feature)
    ct = pd.crosstab(df[feature].astype(str), df[target].astype(str), normalize="index") * 100
    ct = ct.reset_index().melt(id_vars=feature, var_name=target, value_name="pct")
    return _layout(px.bar(ct, x=feature, y="pct", color=target, labels={"pct": "% of category"}),
                   f"{target} rate by {feature}")


# ---- classification evaluation -----------------------------------------------------

def confusion_matrix_fig(y_true, y_pred, labels: Sequence[str], normalize: bool = False) -> go.Figure:
    cm = skm.confusion_matrix(y_true, y_pred, labels=list(range(len(labels))))
    z = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    fig = px.imshow(z, x=[f"Pred {l}" for l in labels], y=[f"True {l}" for l in labels],
                    text_auto=".2f" if normalize else "d", color_continuous_scale="Blues", aspect="auto")
    fig.update_coloraxes(showscale=False)
    return _layout(fig, "Confusion matrix" + (" (row-normalized)" if normalize else ""))


def roc_fig(curves: dict) -> go.Figure:
    """``curves``: name -> (y_true, score)."""
    fig = go.Figure()
    for name, (y, s) in curves.items():
        fpr, tpr, _ = skm.roc_curve(y, s)
        fig.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{name} (AUC {skm.auc(fpr, tpr):.3f})")
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Chance")
    fig.update_xaxes(title="False positive rate")
    fig.update_yaxes(title="True positive rate")
    return _layout(fig, "ROC curve")


def pr_fig(curves: dict) -> go.Figure:
    fig = go.Figure()
    for name, (y, s) in curves.items():
        p, r, _ = skm.precision_recall_curve(y, s)
        ap = skm.average_precision_score(y, s)
        fig.add_scatter(x=r, y=p, mode="lines", name=f"{name} (AP {ap:.3f})")
        base = float(np.mean(y))
    fig.add_hline(y=base, line_dash="dash", line_color="grey", annotation_text=f"Prevalence {base:.2%}")
    fig.update_xaxes(title="Recall")
    fig.update_yaxes(title="Precision")
    return _layout(fig, "Precision-recall curve")


def gains_lift_frames(y_true, score, bins: int = 10) -> pd.DataFrame:
    order = np.argsort(-np.asarray(score))
    y = np.asarray(y_true)[order]
    deciles = np.array_split(y, bins)
    rate = y.mean() if len(y) else 0
    cum_pos = np.cumsum([d.sum() for d in deciles])
    pop = np.cumsum([len(d) for d in deciles]) / len(y)
    return pd.DataFrame({"population_pct": pop * 100, "cumulative_gain_pct": cum_pos / max(y.sum(), 1) * 100,
                         "lift": [(d.mean() / rate) if rate else np.nan for d in deciles],
                         "cumulative_lift": (cum_pos / (pop * len(y))) / rate if rate else np.nan})


def gains_fig(y_true, score) -> go.Figure:
    g = gains_lift_frames(y_true, score)
    fig = go.Figure()
    fig.add_scatter(x=[0, *g.population_pct], y=[0, *g.cumulative_gain_pct], mode="lines+markers", name="Model")
    fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(dash="dash", color="grey"), name="Random")
    fig.update_xaxes(title="% population (ranked by score)")
    fig.update_yaxes(title="% positives captured")
    return _layout(fig, "Cumulative gains")


def lift_fig(y_true, score) -> go.Figure:
    g = gains_lift_frames(y_true, score)
    fig = go.Figure()
    fig.add_bar(x=[f"D{i + 1}" for i in range(len(g))], y=g.lift, name="Decile lift")
    fig.add_scatter(x=[f"D{i + 1}" for i in range(len(g))], y=g.cumulative_lift, mode="lines+markers", name="Cumulative lift")
    fig.add_hline(y=1, line_dash="dash", line_color="grey")
    fig.update_yaxes(title="Lift over random")
    return _layout(fig, "Lift by decile")


def probability_distribution_fig(y_true, score, labels: Sequence[str], threshold: float = 0.5) -> go.Figure:
    df = pd.DataFrame({"score": score, "class": np.asarray(labels, dtype=object)[np.asarray(y_true).astype(int)]})
    fig = px.histogram(df, x="score", color="class", nbins=50, barmode="overlay", opacity=0.65)
    fig.add_vline(x=threshold, line_dash="dash", annotation_text=f"Threshold {threshold:.2f}")
    fig.update_xaxes(title="Predicted probability of positive class", range=[0, 1])
    return _layout(fig, "Prediction probability distribution")


def calibration_fig(curves: dict, n_bins: int = 10) -> go.Figure:
    fig = go.Figure()
    for name, (y, s) in curves.items():
        frac, mean = calibration_curve(y, s, n_bins=n_bins, strategy="quantile")
        fig.add_scatter(x=mean, y=frac, mode="lines+markers", name=name)
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="grey"), name="Perfectly calibrated")
    fig.update_xaxes(title="Mean predicted probability")
    fig.update_yaxes(title="Observed positive rate")
    return _layout(fig, "Calibration curve (quantile bins)")


def threshold_metrics_frame(y_true, score, steps: int = 101) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score)
    rows = []
    for t in np.linspace(0, 1, steps):
        pred = (s >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else np.nan
        rec = tp / (tp + fn) if tp + fn else np.nan
        rows.append({"threshold": round(t, 2), "precision": prec, "recall": rec,
                     "f1": 2 * prec * rec / (prec + rec) if prec and rec and (prec + rec) else np.nan,
                     "specificity": tn / (tn + fp) if tn + fp else np.nan, "positive_rate": pred.mean(),
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    return pd.DataFrame(rows)


def threshold_fig(y_true, score, threshold: float = 0.5) -> go.Figure:
    t = threshold_metrics_frame(y_true, score)
    fig = go.Figure()
    for m in ("precision", "recall", "f1", "positive_rate"):
        fig.add_scatter(x=t.threshold, y=t[m], mode="lines", name=m.replace("_", " "))
    fig.add_vline(x=threshold, line_dash="dash")
    fig.update_xaxes(title="Decision threshold")
    return _layout(fig, "Precision / recall vs threshold")


def learning_curve_fig(sizes, train_scores, val_scores, metric_label: str) -> go.Figure:
    fig = go.Figure()
    for name, sc in (("Training", train_scores), ("Validation", val_scores)):
        mean, std = np.nanmean(sc, axis=1), np.nanstd(sc, axis=1)
        fig.add_scatter(x=sizes, y=mean, mode="lines+markers", name=name,
                        error_y=dict(type="data", array=std, visible=True))
    fig.update_xaxes(title="Training examples")
    fig.update_yaxes(title=metric_label)
    return _layout(fig, "Learning curve (training partition only)")


# ---- regression evaluation ---------------------------------------------------------

def actual_vs_predicted_fig(y, pred, max_points: int = 5000) -> go.Figure:
    df = pd.DataFrame({"actual": y, "predicted": pred})
    if len(df) > max_points:
        df = df.sample(max_points, random_state=0)
    lo, hi = float(min(df.min())), float(max(df.max()))
    fig = px.scatter(df, x="actual", y="predicted", opacity=0.5)
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color="grey"), name="Ideal")
    return _layout(fig, "Actual vs predicted")


def residual_hist_fig(y, pred) -> go.Figure:
    r = np.asarray(y) - np.asarray(pred)
    fig = px.histogram(x=r, nbins=50, labels={"x": "Residual (actual - predicted)"})
    fig.add_vline(x=0, line_dash="dash")
    return _layout(fig, "Residual distribution")


def residual_vs_fitted_fig(y, pred, max_points: int = 5000) -> go.Figure:
    df = pd.DataFrame({"fitted": pred, "residual": np.asarray(y) - np.asarray(pred)})
    if len(df) > max_points:
        df = df.sample(max_points, random_state=0)
    fig = px.scatter(df, x="fitted", y="residual", opacity=0.5)
    fig.add_hline(y=0, line_dash="dash")
    return _layout(fig, "Residuals vs fitted values")


def prediction_error_fig(y, pred) -> go.Figure:
    err = np.abs(np.asarray(y) - np.asarray(pred))
    df = pd.DataFrame({"actual": y, "abs_error": err})
    df["actual_bin"] = pd.qcut(df["actual"], q=10, duplicates="drop").astype(str)
    agg = df.groupby("actual_bin", sort=False)["abs_error"].mean().reset_index()
    return _layout(px.bar(agg, x="actual_bin", y="abs_error", labels={"actual_bin": "Actual value decile",
                                                                       "abs_error": "Mean absolute error"}),
                   "Prediction error by actual value decile")


def qq_fig(y, pred) -> go.Figure:
    r = np.asarray(y) - np.asarray(pred)
    (osm, osr), (slope, intercept, _) = stats.probplot(r, dist="norm")
    fig = go.Figure()
    fig.add_scatter(x=osm, y=osr, mode="markers", name="Residuals", opacity=0.6)
    fig.add_scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Normal reference", line=dict(dash="dash"))
    fig.update_xaxes(title="Theoretical quantiles")
    fig.update_yaxes(title="Residual quantiles")
    return _layout(fig, "Residual Q-Q plot")


def subgroup_error_frame(groups: pd.Series, y, pred, min_n: int = 30) -> pd.DataFrame:
    df = pd.DataFrame({"group": groups.astype(str).to_numpy(), "abs_error": np.abs(np.asarray(y) - np.asarray(pred)),
                       "sq_error": (np.asarray(y) - np.asarray(pred)) ** 2})
    agg = df.groupby("group").agg(n=("abs_error", "size"), mae=("abs_error", "mean"), mse=("sq_error", "mean")).reset_index()
    agg["rmse"] = np.sqrt(agg["mse"])
    agg["sufficient_sample"] = agg["n"] >= min_n
    return agg.drop(columns="mse").sort_values("n", ascending=False)


def leaderboard_bar(board: pd.DataFrame, metric: str, label: str) -> go.Figure:
    b = board.dropna(subset=[metric])
    err = b[f"{metric}_std"] if f"{metric}_std" in b.columns else None
    fig = px.bar(b, x=metric, y="model", orientation="h", error_x=err, labels={metric: label, "model": ""})
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, f"{label} (cross-validation mean ± std)", height=max(300, 34 * len(b)))

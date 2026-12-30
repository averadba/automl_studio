"""Model evaluation across out-of-fold, training and final test partitions."""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn import metrics as skm
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit, learning_curve

from components import state, ui
from config.settings import ProblemType
from evaluation import charts
from evaluation.metrics import higher_is_better, metric_catalog

ui.page_header("Model evaluation", "Inspect a model on validation (out-of-fold), training and final test data separately.")
ui.workflow_stepper("Evaluate")
ui.require_project()
exp = ui.require_experiment()
st.session_state["evaluated"] = True
cfg = exp.config
pt = cfg.problem_type
metrics = metric_catalog(pt)
runs = {r.run_id: r for r in exp.completed_runs()}
if not runs:
    st.error("No completed models in this experiment.")
    st.stop()

ids = list(runs)
default = st.session_state.get("eval_run_id") or exp.best_run_id
c1, c2 = st.columns([2, 3], vertical_alignment="bottom")
run_id = c1.selectbox("Model", ids, index=ids.index(default) if default in ids else 0,
                      format_func=lambda r: runs[r].name + (" (best)" if r == exp.best_run_id else ""))
run = runs[run_id]
partition = c2.segmented_control("Partition", ["Validation (out-of-fold)", "Training", "Final test"],
                                 default="Validation (out-of-fold)", required=True)

y_train, y_test = exp.y[exp.train_idx], exp.y[exp.test_idx]
oof_mask = ~np.isnan(run.oof_pred if run.oof_pred.ndim == 1 else run.oof_pred[:, 0])
if partition == "Training":
    y, pred, rows = y_train, run.train_pred, exp.train_idx
elif partition == "Final test":
    y, pred, rows = y_test, run.test_pred, exp.test_idx
    st.warning("The final test set is for a one-time unbiased estimate. Do not use it to choose between models, "
               "tune hyperparameters or pick thresholds.", icon=":material/lock:", title="Final holdout")
else:
    y, pred, rows = y_train[oof_mask], run.oof_pred[oof_mask], exp.train_idx[oof_mask]

# ---- metric summary --------------------------------------------------------------
table = pd.DataFrame({
    "Metric": [metrics[m][0] for m in metrics],
    "CV mean": [run.metrics["cv_mean"].get(m) for m in metrics],
    "CV std": [run.metrics["cv_std"].get(m) for m in metrics],
    "Out-of-fold": [run.metrics["oof"].get(m) for m in metrics],
    "Training": [run.metrics["train"].get(m) for m in metrics],
    "Final test": [run.metrics["test"].get(m) for m in metrics],
})
st.dataframe(table, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.4f")
                                                    for c in table.columns if c != "Metric"})
m = cfg.metric
tr, va, sd = run.metrics["train"].get(m), run.metrics["cv_mean"].get(m), run.metrics["cv_std"].get(m)
if tr is not None and va is not None:
    gap = (tr - va) if higher_is_better(m) else (va - tr)
    scale = max(abs(va), 1e-9)
    if gap > max(3 * (sd or 0), 0.05 * scale):
        st.info(f"Training {metrics[m][0]} ({tr:.4f}) is notably better than validation ({va:.4f}), beyond 3× the "
                "fold-to-fold spread. This can indicate overfitting; compare the learning curve and simpler models "
                "before concluding.", icon=":material/insights:", title="Train/validation gap")
if pt != ProblemType.REGRESSION:
    st.caption(f"Binary decisions use P(positive) ≥ the model's threshold ({getattr(run, 'threshold', 0.5):.2f}). "
               "Choose it on validation data in Threshold optimization.")
ui.explain("oof", "overfitting", "threshold", "calibration")

labels = [str(c) for c in exp.class_labels]
X_all = exp.data[cfg.features]


def _learning_curve():
    sizes = np.linspace(0.1, 1.0, 6)
    Xt, yt = X_all.iloc[exp.train_idx], y_train
    groups = None
    if cfg.split.strategy == "time":
        order = np.argsort(pd.to_datetime(exp.data.iloc[exp.train_idx][cfg.split.time_col]).to_numpy(), kind="stable")
        Xt, yt = Xt.iloc[order], yt[order]
        cv = TimeSeriesSplit(3)
    elif cfg.split.strategy == "group":
        cv, groups = GroupKFold(3), exp.data.iloc[exp.train_idx][cfg.split.group_col].astype(str).to_numpy()
    elif pt != ProblemType.REGRESSION:
        cv = StratifiedKFold(3, shuffle=True, random_state=cfg.split.seed)
    else:
        cv = KFold(3, shuffle=True, random_state=cfg.split.seed)
    scoring = {"roc_auc": "roc_auc" if pt == ProblemType.BINARY else "roc_auc_ovr", "rmse": "neg_root_mean_squared_error",
               "mae": "neg_mean_absolute_error", "r2": "r2", "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
               "f1": "f1" if pt == ProblemType.BINARY else "f1_macro", "log_loss": "neg_log_loss",
               "average_precision": "average_precision"}.get(m)
    label = metrics[m][0] if scoring else "Default score"
    s, tr_s, va_s = learning_curve(clone(run.pipeline), Xt, yt, groups=groups, train_sizes=sizes, cv=cv,
                                   scoring=scoring, n_jobs=1)
    if scoring and scoring.startswith("neg_"):
        tr_s, va_s = -tr_s, -va_s
    return charts.learning_curve_fig(s, tr_s, va_s, label)


def _show_learning_curve():
    if st.button("Compute learning curve", icon=":material/show_chart:",
                 help="Re-trains the pipeline on growing subsets of the training partition (3 folds). May take time."):
        with st.spinner("Computing learning curve..."):
            try:
                st.plotly_chart(_learning_curve(), alt="Learning curve of training and validation scores")
            except Exception as exc:  # noqa: BLE001
                ui.show_error(exc, "Some metrics are undefined on small subsets; try another metric.")


# ---- charts ------------------------------------------------------------------------
if pt == ProblemType.BINARY:
    view = st.segmented_control("Chart", ["Confusion matrix", "ROC", "Precision-recall", "Gains & lift",
                                          "Probabilities", "Calibration", "Threshold", "Report", "Learning curve"],
                                default="Confusion matrix", required=True)
    y_hat = (pred >= getattr(run, "threshold", 0.5)).astype(int)
    if view == "Confusion matrix":
        norm = st.toggle("Normalize by row")
        st.plotly_chart(charts.confusion_matrix_fig(y, y_hat, labels, norm), alt="Confusion matrix at the model's decision threshold")
    elif view == "ROC":
        st.plotly_chart(charts.roc_fig({partition: (y, pred)}), alt="ROC curve")
    elif view == "Precision-recall":
        st.plotly_chart(charts.pr_fig({partition: (y, pred)}), alt="Precision-recall curve")
    elif view == "Gains & lift":
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.gains_fig(y, pred), alt="Cumulative gains chart")
        c2.plotly_chart(charts.lift_fig(y, pred), alt="Lift by score decile")
    elif view == "Probabilities":
        st.plotly_chart(charts.probability_distribution_fig(y, pred, labels), alt="Distribution of predicted probabilities by class")
    elif view == "Calibration":
        st.plotly_chart(charts.calibration_fig({run.name: (y, pred)}), alt="Calibration curve")
        st.caption("Compare sigmoid and isotonic calibration in Model calibration.")
    elif view == "Threshold":
        st.plotly_chart(charts.threshold_fig(y, pred), alt="Precision, recall, F1 and positive rate versus threshold")
    elif view == "Report":
        st.dataframe(pd.DataFrame(skm.classification_report(y, y_hat, target_names=labels, output_dict=True, zero_division=0)).T)
    else:
        _show_learning_curve()

elif pt == ProblemType.MULTICLASS:
    view = st.segmented_control("Chart", ["Confusion matrix", "ROC (one-vs-rest)", "Probabilities", "Report", "Learning curve"],
                                default="Confusion matrix", required=True)
    y_hat = pred.argmax(axis=1)
    if view == "Confusion matrix":
        norm = st.toggle("Normalize by row")
        st.plotly_chart(charts.confusion_matrix_fig(y, y_hat, labels, norm), alt="Multiclass confusion matrix")
    elif view == "ROC (one-vs-rest)":
        curves = {lab: ((y == i).astype(int), pred[:, i]) for i, lab in enumerate(labels) if 0 < (y == i).sum() < len(y)}
        st.plotly_chart(charts.roc_fig(curves), alt="One-vs-rest ROC curves per class")
    elif view == "Probabilities":
        k = st.selectbox("Class", range(len(labels)), format_func=lambda i: labels[i])
        st.plotly_chart(charts.probability_distribution_fig((y == k).astype(int), pred[:, k], [f"not {labels[k]}", labels[k]]),
                        alt=f"Predicted probability of class {labels[k]}")
    elif view == "Report":
        st.dataframe(pd.DataFrame(skm.classification_report(y, y_hat, labels=list(range(len(labels))), target_names=labels,
                                                            output_dict=True, zero_division=0)).T)
    else:
        _show_learning_curve()

else:
    view = st.segmented_control("Chart", ["Actual vs predicted", "Residuals", "Residuals vs fitted", "Error by decile",
                                          "Q-Q plot", "Subgroups", "Learning curve"], default="Actual vs predicted", required=True)
    if view == "Actual vs predicted":
        st.plotly_chart(charts.actual_vs_predicted_fig(y, pred), alt="Actual versus predicted values")
    elif view == "Residuals":
        st.plotly_chart(charts.residual_hist_fig(y, pred), alt="Distribution of residuals")
    elif view == "Residuals vs fitted":
        st.plotly_chart(charts.residual_vs_fitted_fig(y, pred), alt="Residuals versus fitted values")
    elif view == "Error by decile":
        st.plotly_chart(charts.prediction_error_fig(y, pred), alt="Mean absolute error by actual value decile")
    elif view == "Q-Q plot":
        st.plotly_chart(charts.qq_fig(y, pred), alt="Normal Q-Q plot of residuals")
    elif view == "Subgroups":
        cand = [c for c in exp.data.columns if c != cfg.target and exp.data[c].nunique() <= 50]
        if cand:
            g = st.selectbox("Subgroup variable", cand)
            min_n = st.number_input("Minimum subgroup size", 5, 1000, 30)
            sub = charts.subgroup_error_frame(exp.data.iloc[rows][g], y, pred, int(min_n))
            st.dataframe(sub, hide_index=True)
            if (~sub["sufficient_sample"]).any():
                st.caption("Subgroups below the minimum size are flagged; their error estimates are unreliable.")
        else:
            st.info("No low-cardinality variables available for subgrouping.")
    else:
        _show_learning_curve()

if pt != ProblemType.REGRESSION and st.toggle("Group performance by subgroup"):
    cand = [c for c in exp.data.columns if c != cfg.target and exp.data[c].nunique() <= 50]
    if cand:
        g = st.selectbox("Subgroup variable", cand, key="clf_subgroup")
        frame = pd.DataFrame({"group": exp.data.iloc[rows][g].astype(str).to_numpy(), "y": y,
                              "yhat": (pred >= getattr(run, "threshold", 0.5)).astype(int) if pt == ProblemType.BINARY else pred.argmax(axis=1)})
        out = frame.groupby("group").apply(lambda d: pd.Series({"n": len(d), "accuracy": (d.y == d.yhat).mean(),
                                                                 "positive_rate": d.y.mean() if pt == ProblemType.BINARY else np.nan}),
                                           include_groups=False).reset_index()
        out["sufficient_sample"] = out["n"] >= 30
        st.dataframe(out, hide_index=True)
        st.caption("Subgroups with fewer than 30 rows are flagged as insufficient. Disparity metrics are in Model validation.")

"""Interactive threshold optimisation on validation (out-of-fold) probabilities."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components import state, ui
from config.settings import ProblemType
from evaluation import charts
from threshold.optimizer import BusinessCosts, confusion_at, metrics_from_confusion, recommend, threshold_table

ui.page_header("Threshold optimization", "Choose the decision threshold from validation predictions, never the final test set.")
ui.require_project()
exp = ui.require_experiment()
if exp.config.problem_type != ProblemType.BINARY:
    st.info("Threshold optimization applies to binary classification.")
    st.stop()

run = ui.run_picker(exp, key="thr_run")
labels = [str(c) for c in exp.class_labels]
mask = ~np.isnan(run.oof_pred)
y, p = exp.y[exp.train_idx][mask], run.oof_pred[mask]
st.caption(f"Using {len(y):,} out-of-fold validation predictions for P({labels[1]})"
           + (f" from the {run.calibration}-calibrated model." if getattr(run, "calibration", None) else "."))

with st.expander("Business costs and constraints", icon=":material/payments:", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    cfp = c1.number_input("Cost of a false positive", value=1.0, step=0.5)
    cfn = c2.number_input("Cost of a false negative", value=5.0, step=0.5)
    vtp = c3.number_input("Benefit of a true positive", value=0.0, step=0.5)
    vtn = c4.number_input("Benefit of a true negative", value=0.0, step=0.5)
    c1, c2, c3, c4 = st.columns(4)
    use_cap = c1.toggle("Capacity limit")
    cap = int(c2.number_input("Max positives (validation scale)", 1, max(len(y), 1), max(1, len(y) // 10), disabled=not use_cap))
    beta = c3.number_input("F-beta β", 0.1, 10.0, 2.0, 0.5, help="β > 1 weighs recall more than precision.")
    c4.write("")
    c1, c2 = st.columns(2)
    min_prec = c1.slider("Minimum precision", 0.0, 1.0, 0.5, 0.01)
    min_rec = c2.slider("Minimum recall", 0.0, 1.0, 0.7, 0.01)
costs = BusinessCosts(cfp, cfn, vtp, vtn, cap if use_cap else None)
table = threshold_table(y, p, costs, beta)
recs = recommend(table, costs, min_prec, min_rec)

st.subheader("Recommended thresholds")
st.dataframe(recs, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                                    ("threshold", "precision", "recall", "f1", "positive_rate")} |
             {"expected_cost": st.column_config.NumberColumn(format="%.1f")})

current = float(getattr(run, "threshold", 0.5))
t = st.slider("Decision threshold", 0.0, 1.0, current, 0.01, key=f"thr_{run.run_id}")
c = confusion_at(y, p, t)
m = metrics_from_confusion(c, beta)
with st.container(horizontal=True):
    for label, key in (("Accuracy", "accuracy"), ("Balanced acc.", "balanced_accuracy"), ("Precision", "precision"),
                       ("Recall", "recall"), ("F1", "f1"), ("Specificity", "specificity")):
        st.metric(label, ui.fmt_metric(m[key]), border=True)
with st.container(horizontal=True):
    st.metric("TP", f"{c['tp']:,}", border=True)
    st.metric("FP", f"{c['fp']:,}", border=True)
    st.metric("FN", f"{c['fn']:,}", border=True)
    st.metric("TN", f"{c['tn']:,}", border=True)
    st.metric("Predicted positive", f"{m['predicted_positive']:,} ({m['positive_rate']:.1%})", border=True)
    st.metric("Expected cost", f"{table.loc[(table.threshold - round(t, 2)).abs().idxmin(), 'expected_cost']:,.1f}", border=True)

view = st.segmented_control("Chart", ["Confusion matrix", "Metrics vs threshold", "Distribution", "Population impact", "Cost curve"],
                            default="Confusion matrix", required=True)
if view == "Confusion matrix":
    st.plotly_chart(charts.confusion_matrix_fig(y, (p >= t).astype(int), labels), alt=f"Confusion matrix at threshold {t:.2f}")
elif view == "Metrics vs threshold":
    fig = go.Figure()
    for col in ("precision", "recall", "f1", "fbeta", "specificity", "positive_rate"):
        fig.add_scatter(x=table.threshold, y=table[col], mode="lines", name=col)
    fig.add_vline(x=t, line_dash="dash")
    fig.update_layout(xaxis_title="Threshold", height=400)
    st.plotly_chart(fig, alt="Metrics as a function of the threshold")
elif view == "Distribution":
    st.plotly_chart(charts.probability_distribution_fig(y, p, labels, t), alt="Predicted probabilities by actual class")
elif view == "Population impact":
    impact = pd.DataFrame({"outcome": ["True positive", "False positive", "False negative", "True negative"],
                           "rows": [c["tp"], c["fp"], c["fn"], c["tn"]],
                           "decision": ["Flagged", "Flagged", "Not flagged", "Not flagged"]})
    st.plotly_chart(px.bar(impact, x="decision", y="rows", color="outcome", title="Population by decision and outcome"),
                    alt="Population split by decision and actual outcome")
else:
    fig = px.line(table, x="threshold", y="expected_cost", title="Expected business cost")
    fig.add_vline(x=t, line_dash="dash")
    st.plotly_chart(fig, alt="Expected cost by threshold")

with st.container(horizontal=True):
    if st.button("Save threshold with this model", type="primary", icon=":material/save:"):
        run.threshold = float(round(t, 2))
        run.notes = (run.notes or "") + f" Threshold {t:.2f} selected on out-of-fold validation predictions."
        state.persist_experiment()
        st.toast(f"Threshold {t:.2f} saved; it will be stored with the registered model.", icon=":material/check:")
    st.page_link("app_pages/model_registry.py", label="Register model", icon=":material/inventory_2:")
with st.expander("Final test performance at this threshold (reporting only)", icon=":material/lock:"):
    ct = confusion_at(exp.y[exp.test_idx], run.test_pred, t)
    st.dataframe(pd.DataFrame([{**ct, **metrics_from_confusion(ct, beta)}]), hide_index=True)
    st.caption("Shown for reporting after the threshold has been chosen. Do not adjust the threshold based on these values.")
ui.explain("threshold")

"""Probability calibration: sigmoid and isotonic with independent calibration folds."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from calibration.calibrator import METHODS, calibrate, comparison, reliability_bins
from components import state, ui
from config.settings import CLASSIFICATION_TYPES, ProblemType
from evaluation import charts
from modeling.trainer import add_run

ui.page_header("Model calibration", "Make predicted probabilities match observed frequencies.")
ui.require_project()
exp = ui.require_experiment()
if exp.config.problem_type not in CLASSIFICATION_TYPES:
    st.info("Calibration applies to classification experiments.")
    st.stop()

base = ui.run_picker(exp, "Uncalibrated model", key="cal_run", where=lambda r: not getattr(r, "calibration", None)
                     and "Dummy" not in r.name)
c1, c2 = st.columns(2)
methods = c1.pills("Methods", list(METHODS), selection_mode="multi", default=list(METHODS), format_func=METHODS.get)
folds = c2.number_input("Internal calibration folds", 2, 10, 3,
                        help="Within each training fold, the model is fitted on k-1 parts and the calibrator on the held-out part.")
if st.button("Calibrate", type="primary", icon=":material/straighten:") and methods:
    with st.spinner("Calibrating with nested cross-validation..."):
        for m in methods:
            try:
                cal = calibrate(exp, base, m, int(folds))
                add_run(exp, cal)
            except Exception as exc:  # noqa: BLE001
                ui.show_error(exc, "Isotonic calibration needs enough rows per fold; try sigmoid or fewer folds.")
    state.persist_experiment()

variants = [r for r in exp.completed_runs() if getattr(r, "base_run_id", None) == base.run_id and getattr(r, "calibration", None)]
if not variants:
    st.caption("No calibrated variants yet.")
    st.stop()

rows = []
for v in variants:
    comp = comparison(base, v)
    rows.append({"model": v.name, **{f"{k} (uncal → cal)": f"{ui.fmt_metric(x['uncalibrated'])} → {ui.fmt_metric(x['calibrated'])}"
                                     for k, x in comp.items()}})
st.dataframe(pd.DataFrame(rows), hide_index=True)
st.caption("Out-of-fold validation metrics. Lower Brier score and log loss indicate better calibrated probabilities; "
           "ranking metrics (ROC AUC, average precision) should change little.")

mask = ~np.isnan(base.oof_pred if base.oof_pred.ndim == 1 else base.oof_pred[:, 0])
y = exp.y[exp.train_idx][mask]
if exp.config.problem_type == ProblemType.BINARY:
    curves = {"Uncalibrated": (y, base.oof_pred[mask])}
    curves.update({v.calibration.title(): (y, v.oof_pred[mask]) for v in variants})
    st.plotly_chart(charts.calibration_fig(curves), alt="Reliability diagram before and after calibration")
    dist = pd.concat([pd.DataFrame({"probability": s, "model": name}) for name, (_, s) in curves.items()])
    st.plotly_chart(px.histogram(dist, x="probability", color="model", barmode="overlay", nbins=50, opacity=0.55,
                                 title="Probability distributions"), alt="Distribution of probabilities per calibration method")
    pick = st.selectbox("Reliability table for", list(curves))
    st.dataframe(reliability_bins(*curves[pick]).round(4), hide_index=True)
else:
    st.caption("Multiclass: compare Brier-free metrics (log loss) above; reliability diagrams are shown per class in Model evaluation.")
st.warning("Re-evaluate the decision threshold on the calibrated model before registering it.", icon=":material/linear_scale:")
st.page_link("app_pages/threshold_optimization.py", label="Threshold optimization", icon=":material/arrow_forward:")
ui.explain("calibration")

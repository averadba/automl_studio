"""Model monitoring: data drift, prediction drift and observed performance."""
import pandas as pd
import plotly.express as px
import streamlit as st

from components import state, ui
from monitoring.drift import MonitorThresholds
from registry.service import STATUS_LABELS

ui.page_header("Model monitoring", "Data drift and observed performance are reported separately. Nothing is retrained automatically.")
project = ui.require_project()
reg, batch = state.get_registry(), state.get_batch()

alerts = batch.alerts(project["PROJECT_ID"])
if not alerts.empty:
    with st.expander(f"Open alerts ({len(alerts)})", icon=":material/notifications_active:", expanded=True):
        st.dataframe(alerts[["CREATED_AT", "MODEL_NAME", "VERSION", "CATEGORY", "FEATURE", "METRIC", "VALUE", "SEVERITY", "PERIOD"]],
                     hide_index=True)

versions = [v for v in reg.list_versions(project["PROJECT_ID"]) if batch.list_runs(v["VERSION_ID"])]
if not versions:
    st.info("Score data with a registered model first; monitoring compares scoring periods.")
    st.page_link("app_pages/batch_predictions.py", label="Batch predictions", icon=":material/arrow_forward:")
    st.stop()
labels = {v["VERSION_ID"]: f"{v['MODEL_NAME']} v{v['VERSION']} · {STATUS_LABELS[v['LIFECYCLE_STATUS']]}" for v in versions}
vid = st.selectbox("Model version", list(labels), format_func=lambda k: labels[k])
runs = batch.list_runs(vid)
rl = {r["PREDICTION_RUN_ID"]: f"{r['CREATED_AT']} · {r['INPUT_REF']} · {r['N_ROWS']:,} rows" for r in runs}

c1, c2 = st.columns(2)
cur_id = c1.selectbox("Current period", list(rl), format_func=lambda k: rl[k])
ref_opts = ["__baseline__"] + [k for k in rl if k != cur_id]
ref_id = c2.selectbox("Reference", ref_opts, format_func=lambda k: "Training baseline" if k == "__baseline__" else rl[k],
                      help="Training baseline, a previous scoring period, or any configured reference period.")

saved = state.user_settings().get("monitor_thresholds") or {}
with st.expander("Thresholds and warning levels", icon=":material/tune:"):
    c1, c2, c3 = st.columns(3)
    th = MonitorThresholds(
        psi_warning=c1.number_input("PSI warning", 0.01, 1.0, float(saved.get("psi_warning", 0.10)), 0.01),
        psi_critical=c2.number_input("PSI critical", 0.02, 2.0, float(saved.get("psi_critical", 0.25)), 0.01),
        p_value=c3.number_input("Test p-value", 0.0001, 0.2, float(saved.get("p_value", 0.01)), format="%.4f"),
        missing_increase=c1.number_input("Missing-rate increase", 0.0, 1.0, float(saved.get("missing_increase", 0.05)), 0.01),
        volume_change=c2.number_input("Volume change (relative)", 0.0, 10.0, float(saved.get("volume_change", 0.5)), 0.05),
        performance_drop=c3.number_input("Performance drop", 0.0, 1.0, float(saved.get("performance_drop", 0.05)), 0.01))
    if st.button("Save as my defaults"):
        state.save_user_settings(monitor_thresholds=th.to_dict())

actuals = None
with st.expander("Actual outcomes (optional)", icon=":material/fact_check:"):
    st.caption("Upload outcomes aligned row-by-row with the scored file (same order), or with a key column present in both.")
    file = st.file_uploader("Outcomes CSV", type=["csv"])
    if file is not None:
        out_df = pd.read_csv(file)
        col = st.selectbox("Outcome column", out_df.columns)
        pkg = reg.load_package(vid)
        if pkg.problem_type == "regression":
            actuals = pd.to_numeric(out_df[col], errors="coerce").to_numpy()
        else:
            mapping = {lab: i for i, lab in enumerate(pkg.class_labels)}
            actuals = out_df[col].astype(str).map(mapping).to_numpy(dtype=float)
            st.caption(f"Mapped {int(pd.notna(actuals).sum()):,} outcomes to classes {pkg.class_labels}.")

if st.button("Run monitoring", type="primary", icon=":material/monitor_heart:"):
    cur = next(r for r in runs if r["PREDICTION_RUN_ID"] == cur_id)
    ref = None if ref_id == "__baseline__" else next(r for r in runs if r["PREDICTION_RUN_ID"] == ref_id)
    if actuals is not None and len(actuals) != cur["N_ROWS"]:
        st.error(f"Outcome rows ({len(actuals):,}) do not match scored rows ({cur['N_ROWS']:,}).")
    else:
        with st.spinner("Comparing distributions..."):
            st.session_state["monitor_report"] = batch.monitor(vid, cur, ref, actuals, th)

rep = st.session_state.get("monitor_report")
if rep is not None:
    st.subheader(f"Current vs {rep['reference']}")
    drift = rep["drift"]
    with st.container(horizontal=True):
        st.metric("Rows (current)", f"{rep['volume']['current_rows']:,}", f"{rep['volume']['relative_change']:+.0%} vs reference", border=True)
        st.metric("Features with critical drift", int((drift.severity == "critical").sum()) if len(drift) else 0, border=True)
        st.metric("Prediction PSI", ui.fmt_metric(rep["prediction"]["psi"]), border=True)
        perf = rep["performance"]
        st.metric("Observed performance", "no outcomes" if perf is None else f"{perf['metric']} {ui.fmt_metric(perf['current'])}",
                  None if perf is None or perf["deterioration"] is None else f"{-perf['deterioration']:+.4f} vs holdout", border=True)
    st.markdown("**Recommendations**")
    for r in rep["recommendations"]:
        st.markdown(f"- {r}")
    tab_d, tab_p, tab_m, tab_s, tab_perf = st.tabs(["Feature drift", "Prediction drift", "Missingness", "Schema", "Performance"])
    with tab_d:
        st.caption("Data drift: input distributions changed. It does not by itself show that model accuracy changed.")
        st.dataframe(drift, hide_index=True, column_config={"psi": st.column_config.NumberColumn(format="%.4f"),
                                                            "p_value": st.column_config.NumberColumn(format="%.2e")})
        if len(drift):
            st.plotly_chart(px.bar(drift.head(25), x="psi", y="feature", color="severity", orientation="h",
                                   title="Population stability index by feature").update_yaxes(autorange="reversed"),
                            alt="PSI per feature")
    with tab_p:
        st.json(rep["prediction"])
    with tab_m:
        st.dataframe(rep["missing"], hide_index=True)
    with tab_s:
        st.dataframe(rep["schema"], hide_index=True) if len(rep["schema"]) else st.success("No schema changes in model inputs.")
    with tab_perf:
        if perf is None:
            st.info("No outcomes supplied: performance deterioration cannot be assessed, and concept drift cannot be confirmed.")
        else:
            st.dataframe(pd.DataFrame({"current": perf["metrics"]}).round(4))
            st.caption(f"{perf['n_with_outcomes']:,} outcomes · baseline = final holdout {perf['metric']} {ui.fmt_metric(perf['baseline'])} · "
                       f"target distribution PSI {ui.fmt_metric(perf['target_psi'])}")
    st.caption("Results are stored in MONITORING_RESULTS. Retraining and promotion always require a user decision.")

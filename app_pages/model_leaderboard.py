"""Interactive model leaderboard ranked on validation metrics only."""
import io

import pandas as pd
import streamlit as st

from components import state, ui
from evaluation import charts
from evaluation.metrics import TIMING_METRICS, higher_is_better, metric_catalog

ui.page_header("Model leaderboard", "Ranking uses cross-validation / validation metrics. The final test set is not used for ranking.")
project = ui.require_project()
exp = ui.require_experiment()
cfg = exp.config
metrics = metric_catalog(cfg.problem_type)
board = exp.leaderboard()

c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="bottom")
sort_metric = c1.selectbox("Sort by", list(metrics) + list(TIMING_METRICS), index=list(metrics).index(cfg.metric),
                           format_func=lambda m: {**metrics, **TIMING_METRICS}[m][0] + (" (objective)" if m == cfg.metric else ""))
statuses = c2.pills("Status", ["COMPLETED", "FAILED", "SKIPPED"], selection_mode="multi", default=["COMPLETED"])
show_std = c3.toggle("Show std", True)

view = board[board["status"].isin(statuses or [])].copy()
if sort_metric in view.columns:
    view = view.sort_values(sort_metric, ascending=not higher_is_better(sort_metric), na_position="last")
metric_cols = [m for m in metrics if m in view.columns]
cols = ["model", "status"] + [c for m in metric_cols for c in ([m, f"{m}_std"] if show_std else [m]) if c in view.columns]
cols += ["train_seconds", "inference_ms_per_1k", "error"]
config = {m: st.column_config.NumberColumn(metrics[m][0], format="%.4f") for m in metric_cols}
config.update({f"{m}_std": st.column_config.NumberColumn("± std", format="%.4f") for m in metric_cols})
config.update({"train_seconds": st.column_config.NumberColumn("Train s", format="%.2f"),
               "inference_ms_per_1k": st.column_config.NumberColumn("Infer ms/1k", format="%.2f")})
sel = st.dataframe(view[cols + ["run_id"]], hide_index=True, column_order=cols, column_config=config,
                   on_select="rerun", selection_mode="multi-row", key="lb_select")
st.caption("Select rows to compare models side by side. Training time includes cross-validation.")
ui.explain(cfg.metric, "cv", "holdout")

done = view[view["status"] == "COMPLETED"]
if not done.empty and cfg.metric in done.columns:
    st.plotly_chart(charts.leaderboard_bar(done, cfg.metric, metrics[cfg.metric][0]),
                    alt=f"Models ranked by cross-validated {metrics[cfg.metric][0]}")

rows = sel.selection.rows if sel and sel.selection else []
picked = view.iloc[rows] if rows else pd.DataFrame()
if not picked.empty:
    st.subheader("Side-by-side comparison")
    comp = picked.set_index("model")[[m for m in metric_cols] + ["train_seconds"]].T
    st.dataframe(comp, column_config={c: st.column_config.NumberColumn(format="%.4f") for c in comp.columns})
    with st.expander("Model configurations", icon=":material/settings:"):
        for rid in picked["run_id"]:
            run = exp.get_run(rid)
            st.markdown(f"**{run.name}**")
            st.json(run.params, expanded=False)
    with st.container(horizontal=True):
        if st.button("Save as preferred models", icon=":material/star:"):
            svc = state.get_service()
            svc.update_project_config(project["PROJECT_ID"], preferred_models=[
                {"experiment_id": exp.experiment_id, "run_id": r, "model": exp.get_run(r).name} for r in picked["run_id"]])
            st.session_state["project"] = svc.get_project(project["PROJECT_ID"])
            st.toast("Preferred models saved to the project.", icon=":material/star:")
        if len(picked) == 1 and st.button("Evaluate this model", icon=":material/analytics:"):
            st.session_state["eval_run_id"] = picked.iloc[0]["run_id"]
            st.switch_page("app_pages/model_evaluation.py")

st.divider()
export = board.drop(columns=["error"]).copy()
buf = io.BytesIO()
export.to_excel(buf, index=False, engine="openpyxl")
with st.container(horizontal=True):
    st.download_button("Export CSV", export.to_csv(index=False), "leaderboard.csv", mime="text/csv", icon=":material/download:")
    st.download_button("Export Excel", buf.getvalue(), "leaderboard.xlsx", icon=":material/table_view:")

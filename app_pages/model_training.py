"""Model training with live progress, isolated failures and automatic persistence."""
import copy

import pandas as pd
import streamlit as st

from components import state, ui
from config.settings import PROBLEM_LABELS
from modeling.catalog import CATALOG, baseline_key
from modeling.trainer import run_experiment
from validation.leakage import findings_df

ui.page_header("Model training", "Train and cross-validate the configured algorithms.")
ui.workflow_stepper("Train")
project = ui.require_project()
df = ui.require_dataset()
cfg = st.session_state.get("exp_config")
if cfg is None:
    st.info("Configure an experiment first.")
    st.page_link("app_pages/experiment_config.py", label="Experiment configuration", icon=":material/arrow_forward:")
    st.stop()
prep = state.prep_config()

with st.container(border=True):
    st.markdown(f"**{cfg.name}**")
    keys = list(dict.fromkeys([baseline_key(cfg.problem_type)] + cfg.models))
    summary = {
        "Problem": PROBLEM_LABELS[cfg.problem_type], "Target": cfg.target,
        "Positive class": str(cfg.positive_class) if cfg.positive_class is not None else "—",
        "Features": len(cfg.features), "Rows": f"{len(df):,}",
        "Split": f"{cfg.split.strategy}, test {cfg.split.test_size:.0%}",
        "Validation": f"{cfg.split.cv_folds}-fold CV" if cfg.split.validation == "cv" else f"holdout {cfg.split.validation_size:.0%}",
        "Metric": cfg.metric, "Models": len(keys), "Budget": f"{cfg.max_total_seconds // 60} min",
    }
    st.dataframe(pd.DataFrame([summary]), hide_index=True)
    st.caption("Models: " + ", ".join(CATALOG[k].name for k in keys if k in CATALOG))

if st.button("Start training", type="primary", icon=":material/play_arrow:"):
    bar = st.progress(0.0, text="Preparing data...")
    log_rows = []
    table = st.empty()

    with st.status("Training models...", expanded=True) as status:
        def on_progress(e: dict) -> None:
            if e["event"] == "model_start":
                bar.progress(e["index"] / e["total"], text=f"Training {e['model']} ({e['index'] + 1}/{e['total']})")
                status.update(label=f"Training {e['model']}...")
            elif e["event"] == "fold":
                bar.progress(bar_state["v"], text=f"{e['model']}: fold {e['fold']}/{e['n_folds']}")
            elif e["event"] == "model_end":
                bar_state["v"] = (e["index"] + 1) / e["total"]
                log_rows.append({"model": e["model"], "status": e["status"], "seconds": round(e["seconds"], 2),
                                 "error": e["error"]})
                table.dataframe(pd.DataFrame(log_rows), hide_index=True)
                if e["status"] == "FAILED":
                    st.warning(f"{e['model']} failed: {e['error']}", icon=":material/warning:")

        bar_state = {"v": 0.0}
        try:
            result = run_experiment(df, copy.deepcopy(cfg), copy.deepcopy(prep), on_progress)
        except Exception as exc:  # noqa: BLE001
            status.update(label="Experiment could not start", state="error")
            ui.show_error(exc, "Review the experiment configuration (target, classes per fold, split columns).")
            st.stop()
        bar.progress(1.0, text="Done")
        status.update(label=f"Finished: {len(result.completed_runs())}/{len(result.runs)} models completed",
                      state="complete" if result.status == "COMPLETED" else "error", expanded=False)

    st.session_state["experiment"] = result
    st.session_state["evaluated"] = False
    try:
        with st.spinner("Saving experiment..."):
            state.get_service().save_experiment(project["PROJECT_ID"], result,
                                                (st.session_state.get("dataset_meta") or {}).get("dataset_id"))
        st.toast("Experiment saved to the metadata store.", icon=":material/cloud_done:")
    except Exception as exc:  # noqa: BLE001
        ui.show_error(exc, "The results remain available in this session; check the metadata store in Settings.")

result = state.experiment()
if result is not None:
    st.subheader("Results")
    for w in result.warnings:
        st.caption(f":material/info: {w}")
    board = result.leaderboard()
    cols = [c for c in ["rank", "model", "status", result.config.metric, f"{result.config.metric}_std", "train_seconds", "error"] if c in board.columns]
    st.dataframe(board[cols], hide_index=True)
    lk = findings_df(result.leakage)
    serious = lk[lk["status"].isin(["confirmed", "potential"])]
    if len(serious):
        n_conf = int((serious["status"] == "confirmed").sum())
        msg = f"{n_conf} confirmed and {len(serious) - n_conf} potential leakage findings."
        (st.error if n_conf else st.warning)(msg, icon=":material/shield:", title="Leakage assessment")
        st.dataframe(serious, hide_index=True)
    for r in result.completed_runs():
        for w in r.warnings:
            st.warning(f"{r.name}: {w} Investigate potential leakage before trusting this result.", icon=":material/warning:")
    with st.container(horizontal=True):
        st.page_link("app_pages/model_leaderboard.py", label="Open leaderboard", icon=":material/leaderboard:")
        st.page_link("app_pages/model_evaluation.py", label="Evaluate models", icon=":material/analytics:")

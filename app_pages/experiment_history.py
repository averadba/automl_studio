"""Experiment history: browse, compare, reload and duplicate persisted experiments."""
import copy

import pandas as pd
import streamlit as st

from components import state, ui
from config.settings import PROBLEM_LABELS

ui.page_header("Experiment history", "Experiments persisted in the metadata store, with configuration and environment details.")
svc = state.get_service()
project = state.current_project()
scope = st.segmented_control("Scope", ["Current project", "All my projects"],
                             default="Current project" if project else "All my projects", required=True)
try:
    exps = svc.list_experiments(project["PROJECT_ID"] if scope == "Current project" and project else None)
except Exception as exc:  # noqa: BLE001
    ui.show_error(exc, "Check the metadata store in Settings.")
    st.stop()
if not exps:
    st.info("No experiments yet.")
    st.stop()

df = pd.DataFrame(exps)
df["PROBLEM"] = df["PROBLEM_TYPE"].map(PROBLEM_LABELS)
st.dataframe(df[["NAME", "PROBLEM", "TARGET", "STATUS", "CREATED_BY", "STARTED_AT", "FINISHED_AT", "EXPERIMENT_ID"]], hide_index=True)

labels = {e["EXPERIMENT_ID"]: f"{e['NAME']} ({e['STARTED_AT']})" for e in exps}

with st.expander("Compare experiments", icon=":material/compare_arrows:"):
    pick = st.multiselect("Experiments", list(labels), format_func=lambda k: labels[k], max_selections=6, key="cmp_exps")
    if pick:
        rows = []
        for eid in pick:
            meta_e = next(e for e in exps if e["EXPERIMENT_ID"] == eid)
            r = svc.list_runs(eid)
            cfg_e = (meta_e.get("CONFIG") or {}).get("experiment", {})
            metric = cfg_e.get("metric")
            col = f"cv_mean:{metric}"
            best = r.loc[r["RUN_ID"] == meta_e.get("BEST_RUN_ID")] if "RUN_ID" in r else r
            rows.append({"experiment": meta_e["NAME"], "target": meta_e["TARGET"], "metric": metric,
                         "best model": best["ALGORITHM"].iloc[0] if len(best) else None,
                         "best CV": best[col].iloc[0] if len(best) and col in best else None,
                         "best test": best[f"test:{metric}"].iloc[0] if len(best) and f"test:{metric}" in best else None,
                         "models": len(r), "split": (cfg_e.get("split") or {}).get("strategy"),
                         "folds": (cfg_e.get("split") or {}).get("cv_folds"), "imbalance": cfg_e.get("imbalance"),
                         "features": len(cfg_e.get("features") or []), "rows (train)": (meta_e.get("CONFIG") or {}).get("n_train"),
                         "seed": (cfg_e.get("split") or {}).get("seed")})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption("Compare CV results only between experiments with the same target, data snapshot and split; "
                   "different splits make scores non-comparable.")
exp_id = st.selectbox("Experiment", list(labels), format_func=lambda k: labels[k])
meta = next(e for e in exps if e["EXPERIMENT_ID"] == exp_id)

tab_runs, tab_cfg, tab_env = st.tabs(["Runs and metrics", "Configuration", "Environment"])
with tab_runs:
    runs = svc.list_runs(exp_id)
    keep = [c for c in runs.columns if c in ("ALGORITHM", "STATUS", "TRAIN_SECONDS", "ERROR_MESSAGE") or c.startswith(("cv_mean:", "test:"))]
    st.dataframe(runs[keep], hide_index=True)
    st.caption("cv_mean = validation metrics used for ranking; test = final holdout (reported, never used for selection).")
with tab_cfg:
    st.json(meta.get("CONFIG") or {}, expanded=False)
with tab_env:
    st.json(meta.get("ENVIRONMENT") or {}, expanded=False)
    st.caption(f"Artifact: {meta.get('ARTIFACT_URI')} · dataset snapshot: {meta.get('DATASET_ID')}")

with st.container(horizontal=True):
    if st.button("Load into workspace", type="primary", icon=":material/open_in_new:"):
        with st.spinner("Loading experiment artifact..."):
            result = svc.load_experiment(exp_id)
            state.set_project(svc.get_project(meta["PROJECT_ID"]))
            if meta.get("DATASET_ID"):
                data = svc.load_dataset(meta["DATASET_ID"])
                state.set_dataset(data, {"name": meta["NAME"], "n_rows": len(data), "dataset_id": meta["DATASET_ID"],
                                         "source_type": "snapshot"})
            st.session_state["experiment"] = result
            st.session_state["prep_config"] = copy.deepcopy(result.prep)
        st.toast("Experiment loaded.", icon=":material/check:")
        st.switch_page("app_pages/model_leaderboard.py")
    if st.button("Duplicate configuration", icon=":material/content_copy:",
                 help="Reloads the dataset snapshot and configuration so the experiment can be re-run or modified."):
        result = svc.load_experiment(exp_id)
        state.set_project(svc.get_project(meta["PROJECT_ID"]))
        if meta.get("DATASET_ID"):
            data = svc.load_dataset(meta["DATASET_ID"])
            state.set_dataset(data, {"name": meta["NAME"], "n_rows": len(data), "dataset_id": meta["DATASET_ID"],
                                     "source_type": "snapshot"})
        cfg = copy.deepcopy(result.config)
        cfg.name = f"{cfg.name} (copy)"
        # restore pre-rename names so the configuration matches the raw snapshot
        inverse = {v: k for k, v in result.prep.rename.items()}
        cfg.target = inverse.get(cfg.target, cfg.target)
        cfg.features = [inverse.get(f, f) for f in cfg.features]
        st.session_state["prep_config"] = copy.deepcopy(result.prep)
        st.session_state["exp_config"] = cfg
        st.switch_page("app_pages/experiment_config.py")

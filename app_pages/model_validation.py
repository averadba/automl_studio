"""Independent model validation workspace."""
import numpy as np
import pandas as pd
import streamlit as st

from ai.assistant import experiment_context
from components import state, ui
from config.settings import ProblemType
from registry.service import STATUS_LABELS
from services.auth import project_roles
from validation.leakage import findings_df
from validation.workspace import ITEM_STATUSES, evidence, overall_status, subgroup_performance

ui.page_header("Model validation", "Independent review. Performance metrics alone never approve a model.")
project = ui.require_project()
svc, reg, vsvc = state.get_service(), state.get_registry(), state.get_validation()
roles = project_roles(project, svc.user)
versions = reg.list_versions(project["PROJECT_ID"])
if not versions:
    st.info("Register a model version first; validation is recorded per version.")
    st.page_link("app_pages/model_registry.py", label="Model registry", icon=":material/arrow_forward:")
    st.stop()
labels = {v["VERSION_ID"]: f"{v['MODEL_NAME']} v{v['VERSION']} · {STATUS_LABELS[v['LIFECYCLE_STATUS']]}" for v in versions}
vid = st.selectbox("Model version", list(labels), format_func=lambda k: labels[k])
version = reg.get_version(vid)
record = vsvc.get(version)
is_validator = "validator" in roles and version["REGISTERED_BY"] != svc.user
st.caption(f"Developer: {version['REGISTERED_BY']} · validator: {record.get('VALIDATOR') or '—'} · "
           f"status: **{record['STATUS']}** · you {'can' if is_validator else 'cannot'} record validation results")

# experiment evidence
exp = state.experiment()
if exp is None or exp.experiment_id != version["EXPERIMENT_ID"]:
    if st.button("Load the experiment behind this version", icon=":material/download:"):
        with st.spinner("Loading experiment artifact..."):
            st.session_state["experiment"] = svc.load_experiment(version["EXPERIMENT_ID"])
        st.rerun()
    st.stop()
run = exp.get_run(version["RUN_ID"])
ev = evidence(exp, run)

tab_ev, tab_sub, tab_check = st.tabs(["Evidence", "Subgroups and fairness", "Checklist and sign-off"])
with tab_ev:
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**Training methodology**")
        st.json(ev["methodology"], expanded=False)
        st.markdown("**Dataset definition**")
        st.json(ev["dataset"], expanded=False)
        st.markdown("**Data splitting**")
        st.json(ev["splitting"], expanded=False)
    with c2.container(border=True):
        st.markdown("**Stability**")
        st.dataframe(pd.DataFrame(sorted(ev["stability"].items()), columns=["measure", "value"]).astype(str), hide_index=True)
        st.markdown("**Fold-by-fold results**")
        st.dataframe(pd.DataFrame(ev["fold_metrics"]).round(4), hide_index=True)
    st.markdown("**Cross-validation vs final holdout**")
    st.dataframe(pd.DataFrame({"cross-validation": ev["cv_results"], "final holdout": ev["holdout_results"]}).round(4))
    st.markdown("**Leakage assessment**")
    st.dataframe(findings_df(exp.leakage), hide_index=True)
    with st.expander("Feature inventory and preprocessing", icon=":material/list:"):
        st.dataframe(pd.DataFrame(sorted(ev["features"].items()), columns=["feature", "type"]), hide_index=True)
        st.markdown("\n".join(f"- {s}" for s in ev["preprocessing"]))
    st.caption("Explainability evidence: see Model explainability for SHAP / permutation importance on this run.")
    ui.ai_panel("validation_questions", experiment_context(exp, run, {"stability": ev["stability"]}), key="ai_val",
                audience="independent model validator")

with tab_sub:
    pt = exp.config.problem_type
    cand = [c for c in exp.data.columns if c != exp.config.target and exp.data[c].nunique() <= 50]
    if not cand:
        st.info("No low-cardinality variables available for subgroup analysis.")
    else:
        c1, c2, c3 = st.columns(3)
        g = c1.selectbox("Subgroup variable", cand)
        part = c2.segmented_control("Partition", ["Validation (out-of-fold)", "Final test"], default="Validation (out-of-fold)", required=True)
        min_n = c3.number_input("Minimum subgroup size", 10, 1000, 30)
        if part == "Final test":
            idx, score = exp.test_idx, run.test_pred
        else:
            m = ~np.isnan(run.oof_pred if run.oof_pred.ndim == 1 else run.oof_pred[:, 0])
            idx, score = exp.train_idx[m], run.oof_pred[m]
        sub = subgroup_performance(exp.data.iloc[idx][g].fillna("missing"), exp.y[idx], score, pt,
                                   getattr(run, "threshold", 0.5), int(min_n))
        st.dataframe(sub, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.3f") for c in sub.columns
                                                          if c not in ("group", "n", "positives", "sufficient_sample")})
        small = sub[~sub.sufficient_sample]
        if len(small):
            st.warning(f"{len(small)} subgroup(s) have insufficient samples (n < {min_n}"
                       + (" or fewer than 10 positives" if pt == ProblemType.BINARY else "") + "); do not draw conclusions from them.",
                       icon=":material/warning:")
        if pt == ProblemType.BINARY:
            st.caption("Disparities are relative to the largest group: selection-rate ratio (demographic parity; the '80% rule' "
                       "uses 0.8), TPR difference (equal opportunity) and FPR difference. Which criterion matters depends on "
                       "the use case and applicable regulation; differences can reflect base-rate differences.")

with tab_check:
    checklist = pd.DataFrame(record["CHECKLIST"])
    edited = st.data_editor(checklist, hide_index=True, disabled=["id", "area", "item"] if is_validator else True,
                            column_config={"status": st.column_config.SelectboxColumn("Status", options=ITEM_STATUSES, required=True),
                                           "comment": st.column_config.TextColumn("Comment", max_chars=1000)}, key=f"chk_{vid}")
    findings = st.data_editor(pd.DataFrame(record.get("FINDINGS") or [], columns=["finding", "severity", "remediation"]),
                              num_rows="dynamic", hide_index=True, disabled=not is_validator, key=f"fnd_{vid}",
                              column_config={"severity": st.column_config.SelectboxColumn(options=["low", "medium", "high"])})
    notes = st.text_area("Validator notes", record.get("NOTES") or "", disabled=not is_validator)
    status = overall_status(edited.to_dict("records"))
    st.metric("Overall validation status", status, border=True)
    if is_validator and st.button("Save validation", type="primary", icon=":material/verified:"):
        try:
            vsvc.save(version, edited.to_dict("records"), findings.dropna(how="all").to_dict("records"), notes)
            st.toast("Validation saved.", icon=":material/check:")
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            ui.show_error(exc, "Only an independent validator can save validation results.")
    if not is_validator:
        st.caption("Read-only: recording validation requires the validator role and must be a different user from the developer. "
                   "The project owner assigns roles in Project workspace.")
    st.caption("A 'Passed' validation allows the validator to move the version to Validated in the registry; approval "
               "for production is a separate decision by an approver.")

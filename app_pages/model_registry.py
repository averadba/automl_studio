"""Model registry: register versions, govern lifecycle, champion/challenger and Snowflake Model Registry."""
from datetime import datetime

import pandas as pd
import streamlit as st

from components import state, ui
from registry.service import STATUS_LABELS
from services.auth import project_roles

ui.page_header("Model registry", "Versioned models with preprocessing, calibration, threshold and schemas — and a governed lifecycle.")
project = ui.require_project()
reg = state.get_registry()
roles = project_roles(project, reg.user)
st.caption(f"Your roles in this project: {', '.join(sorted(roles)) or 'viewer'}")

tab_reg, tab_versions, tab_compare = st.tabs(["Register a model", "Versions and lifecycle", "Compare versions"])

with tab_reg:
    exp = state.experiment()
    if exp is None:
        st.info("Load or train an experiment to register one of its models.")
    elif not roles & {"owner", "developer"}:
        st.info("Registering requires the owner or developer role.")
    else:
        run = ui.run_picker(exp, key="reg_run", where=lambda r: "Dummy" not in r.name)
        thr = getattr(run, "threshold", 0.5)
        with st.form("register"):
            c1, c2 = st.columns(2)
            name = c1.text_input("Model name", (project["NAME"].split(":")[-1].strip().replace(" ", "_").lower() + "_model")[:60])
            version = c2.text_input("Version", datetime.now().strftime("%Y%m%d.%H%M"))
            desc = st.text_area("Description", f"{run.name} for {exp.config.target}")
            tags = st.text_input("Tags (key=value, comma-separated)", "")
            threshold = st.number_input("Decision threshold", 0.0, 1.0, float(thr), 0.01,
                                        disabled=exp.config.problem_type != "binary_classification",
                                        help="Defaults to the threshold saved in Threshold optimization.")
            log_sf = st.toggle("Also log to Snowflake Model Registry", value=st.session_state.get("storage_backend") == "snowflake",
                               disabled=st.session_state.get("storage_backend") != "snowflake",
                               help="Creates a custom model version in AUTOML_STUDIO_DEV.APP for warehouse-native scoring.")
            if st.form_submit_button("Register", type="primary", icon=":material/inventory_2:"):
                try:
                    tag_map = dict(t.split("=", 1) for t in tags.split(",") if "=" in t)
                    v = reg.register(project["PROJECT_ID"], exp, run, name, version, desc, tag_map, threshold)
                    st.success(f"Registered {v['MODEL_NAME']} v{v['VERSION']} in Development.")
                    if log_sf:
                        from registry.snowflake_registry import log_package

                        with st.spinner("Logging to Snowflake Model Registry (can take a few minutes)..."):
                            try:
                                ref = log_package(reg.load_package(v["VERSION_ID"]))
                                reg.record_snowflake_ref(v["VERSION_ID"], ref)
                                st.success(f"Logged to Snowflake Model Registry: {ref}")
                            except Exception as exc:  # noqa: BLE001
                                ui.show_error(exc, "The application registry entry was created; retry logging from the versions tab.")
                except Exception as exc:  # noqa: BLE001
                    ui.show_error(exc, "Use a unique name/version and letters, digits, '_' or '-'.")

with tab_versions:
    versions = reg.list_versions(project["PROJECT_ID"])
    if not versions:
        st.info("No registered versions yet.")
    else:
        df = pd.DataFrame(versions)
        df["status"] = df.LIFECYCLE_STATUS.map(STATUS_LABELS)
        df["role"] = [("champion" if v.get("IS_CHAMPION") else (v.get("METADATA") or {}).get("role") or "") for v in versions]
        df["algorithm"] = [(v.get("METADATA") or {}).get("algorithm") for v in versions]
        st.dataframe(df[["MODEL_NAME", "VERSION", "status", "role", "algorithm", "THRESHOLD", "CALIBRATION", "REGISTERED_BY",
                         "APPROVED_BY", "SF_REGISTRY_REF", "CREATED_AT"]], hide_index=True)
        labels = {v["VERSION_ID"]: f"{v['MODEL_NAME']} v{v['VERSION']} · {STATUS_LABELS[v['LIFECYCLE_STATUS']]}" for v in versions}
        vid = st.selectbox("Version", list(labels), format_func=lambda k: labels[k], key="reg_version")
        v = reg.get_version(vid)
        meta = v.get("METADATA") or {}
        c1, c2 = st.columns(2)
        with c1.container(border=True):
            st.markdown(f"**{v['MODEL_NAME']} v{v['VERSION']}** — {STATUS_LABELS[v['LIFECYCLE_STATUS']]}")
            st.caption(v.get("DESCRIPTION") or "")
            st.markdown(f"Algorithm: {meta.get('algorithm')} · threshold {v.get('THRESHOLD')} · calibration {v.get('CALIBRATION') or 'none'}")
            st.markdown(f"Registered by {v['REGISTERED_BY']} · approved by {v.get('APPROVED_BY') or '—'}")
            if v.get("TAGS"):
                st.markdown("Tags: " + ", ".join(f"`{k}={x}`" for k, x in v["TAGS"].items()))
            if meta.get("notes"):
                st.caption(meta["notes"])
        with c2.container(border=True):
            st.markdown("**Recorded performance**")
            m = meta.get("metrics") or {}
            st.dataframe(pd.DataFrame({"cross-validation": m.get("cv_mean", {}), "final test": m.get("test", {})}).round(4))
        with st.expander("Input and output schemas", icon=":material/schema:"):
            st.json({"input": meta.get("input_schema"), "output": meta.get("output_schema"),
                     "positive_class": meta.get("positive_class"), "class_labels": meta.get("class_labels")})
        with st.expander("History", icon=":material/history:"):
            st.dataframe(pd.DataFrame(v.get("HISTORY") or []), hide_index=True)

        st.markdown("**Lifecycle actions**")
        allowed = reg.allowed_transitions(vid)
        if not allowed:
            st.caption("No actions available to you. Validation and approval require a different user with the validator or "
                       "approver role (separation of duties).")
        else:
            c1, c2 = st.columns([1, 2])
            to = c1.selectbox("Move to", allowed, format_func=lambda s: STATUS_LABELS[s])
            comment = c2.text_input("Comment (recorded in history)")
            confirm = st.checkbox("I confirm promotion to production and accept accountability for this decision.") if to == "PRODUCTION" else False
            if st.button("Apply", type="primary", icon=":material/published_with_changes:"):
                try:
                    vstatus = state.get_validation().get(v)["STATUS"]
                    reg.transition(vid, to, comment, confirm=confirm, validation_status=vstatus)
                    st.toast(f"Moved to {STATUS_LABELS[to]}.", icon=":material/check:")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    ui.show_error(exc, "Check your role, the validation status and the separation-of-duties rule.")
        if roles & {"owner", "approver"} and v["LIFECYCLE_STATUS"] != "RETIRED":
            with st.container(horizontal=True):
                if st.button("Designate champion", icon=":material/workspace_premium:"):
                    try:
                        reg.set_role(vid, "champion")
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        ui.show_error(exc, "Champions must be approved or in production.")
                if st.button("Designate challenger", icon=":material/swords:"):
                    reg.set_role(vid, "challenger")
                    st.rerun()
                if st.button("Clear designation"):
                    reg.set_role(vid, None)
                    st.rerun()
        if st.session_state.get("storage_backend") == "snowflake" and not v.get("SF_REGISTRY_REF") and roles & {"owner", "developer"}:
            if st.button("Log to Snowflake Model Registry", icon=":material/cloud_upload:"):
                from registry.snowflake_registry import log_package

                with st.spinner("Logging model..."):
                    try:
                        reg.record_snowflake_ref(vid, log_package(reg.load_package(vid)))
                        st.rerun()
                    except Exception as exc:  # noqa: BLE001
                        ui.show_error(exc, "Requires CREATE MODEL on the schema and a warehouse.")

with tab_compare:
    versions = reg.list_versions(project["PROJECT_ID"])
    if len(versions) < 2:
        st.info("Register at least two versions to compare them.")
    else:
        labels = {v["VERSION_ID"]: f"{v['MODEL_NAME']} v{v['VERSION']}" for v in versions}
        pick = st.multiselect("Versions", list(labels), default=list(labels)[:2], format_func=lambda k: labels[k])
        if pick:
            comp = reg.compare(pick)
            st.dataframe(comp, column_config={c: st.column_config.Column() for c in comp.columns})
            st.caption("Champion vs challenger: compare cross-validation results for selection; final test values are "
                       "reported for context. Use Model monitoring to compare behaviour on production data.")

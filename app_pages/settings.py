"""Settings: metadata store, Snowflake installation, identity and environment."""
from pathlib import Path

import pandas as pd
import streamlit as st

from components import state, ui
from config.settings import ROOT_DIR, SF_DATABASE, SF_SCHEMA
from services.auth import current_user
from utils.environment import environment_snapshot

ui.page_header("Settings", "Storage backend, Snowflake setup, identity and runtime environment.")

with st.container(border=True):
    st.markdown("**Metadata store**")
    backend = st.session_state.get("storage_backend")
    st.markdown(f"Active backend: **{backend}**" + (f" · `{SF_DATABASE}.{SF_SCHEMA}`" if backend == "snowflake" else
                                                    " · local SQLite under `.local_store/`"))
    if st.session_state.get("storage_error"):
        st.caption(f"Snowflake store unavailable: {st.session_state['storage_error']}")
    choice = st.segmented_control("Preferred backend", ["auto", "snowflake", "local"],
                                  default=st.session_state.get("backend_choice", "auto"), required=True,
                                  help="auto = Snowflake when reachable and installed, otherwise local.")
    if choice != st.session_state.get("backend_choice", "auto"):
        st.session_state["backend_choice"] = choice
        state.set_project(None)
        st.session_state.pop("auth_user", None)
        st.rerun()

with st.container(border=True):
    st.markdown("**Snowflake installation**")
    st.caption(f"Creates `{SF_DATABASE}.{SF_SCHEMA}`, the AUTOML_STUDIO_APP role, an artifact stage and metadata "
               "tables. Idempotent: uses IF NOT EXISTS and never modifies existing objects. Requires privileges to "
               "create databases and roles.")
    sql_text = (ROOT_DIR / "sql" / "01_setup.sql").read_text()
    with st.expander("View setup script", icon=":material/code:"):
        st.code(sql_text, language="sql")
    confirm = st.checkbox("I confirm this targets a development database and I am authorized to create it.")
    if st.button("Run installation", disabled=not confirm, icon=":material/database:"):
        from scripts.install import run_install

        try:
            with st.spinner("Running setup script..."):
                n = run_install()
            st.success(f"Executed {n} statements.")
            st.session_state["backend_choice"] = "snowflake"
        except Exception as exc:  # noqa: BLE001
            ui.show_error(exc, "Check the connection, role privileges, and the active warehouse.")

with st.container(border=True):
    st.markdown("**Identity**")
    st.markdown(f"Signed in as **{current_user()}**")
    st.caption("For multi-user deployments (e.g. Streamlit Community Cloud) configure Streamlit authentication "
               "(`st.login`) so each user gets their own identity; project access is enforced per user.")
    auth_on = False
    try:
        auth_on = "auth" in st.secrets
    except Exception:  # noqa: BLE001
        pass
    if not auth_on:
        with st.expander("Act as another user (local development only)", icon=":material/switch_account:"):
            st.caption("Available only when sign-in is not configured. Lets one developer exercise separation of duties "
                       "(developer → validator → approver) on a local machine. Hidden when authentication is enabled.")
            with st.container(horizontal=True, vertical_alignment="bottom"):
                other = st.text_input("User name", key="act_as")
                if st.button("Switch", disabled=not other.strip()):
                    st.session_state["auth_user"] = other.strip().upper()
                    st.session_state.pop("user_settings", None)
                    state.set_project(None)
                    st.rerun()

with st.container(border=True):
    st.markdown("**AI assistant (Snowflake Cortex)**")
    from ai.assistant import MODELS

    us = state.user_settings()
    sf_ok = st.session_state.get("storage_backend") == "snowflake"
    enabled = st.toggle("Enable AI-generated interpretations", bool(us.get("ai_enabled")), disabled=not sf_ok,
                        help="Sends aggregated, computed results (metrics, configuration, feature names) to AI_COMPLETE. "
                             "Raw dataset rows are never sent.")
    model = st.selectbox("Model", MODELS, index=MODELS.index(us.get("ai_model")) if us.get("ai_model") in MODELS else 0)
    if not sf_ok:
        st.caption("Requires the Snowflake metadata backend.")
    with st.container(horizontal=True):
        if st.button("Save AI settings", disabled=not sf_ok):
            state.save_user_settings(ai_enabled=enabled, ai_model=model)
            st.toast("Saved.", icon=":material/check:")
        if st.button("Test connection", disabled=not sf_ok):
            from ai.assistant import complete

            try:
                st.success(f"{model}: {complete('Reply with the single word OK', model, 5)}")
            except Exception as exc:  # noqa: BLE001
                ui.show_error(exc, "The role needs SNOWFLAKE.CORTEX_USER and the model must be available in your region.")
    st.caption("Confirm that sending aggregated model results to Cortex complies with your organization's policies.")

with st.container(border=True):
    st.markdown("**Appearance**")
    st.caption("Light and dark themes: use the app menu (⋮ → Settings → Theme). The interface mode switch is in the sidebar.")

with st.expander("Runtime environment", icon=":material/memory:"):
    env = environment_snapshot()
    st.dataframe(pd.DataFrame({"package": list(env), "version": [v or "not installed" for v in env.values()]}), hide_index=True)

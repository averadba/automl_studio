"""AutoML Studio entrypoint: page configuration, grouped navigation and sidebar status."""
from __future__ import annotations

import warnings

import streamlit as st

from components import state
from config.settings import APP_NAME, APP_VERSION

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

st.set_page_config(page_title=APP_NAME, page_icon=":material/model_training:", layout="wide",
                   initial_sidebar_state="expanded")
state.init_state()


def _auth_configured() -> bool:
    try:
        return "auth" in st.secrets
    except Exception:  # noqa: BLE001 - no secrets file
        return False


# Multi-user deployments: require sign-in when Streamlit authentication is configured.
if _auth_configured() and not st.user.is_logged_in:
    st.title(APP_NAME)
    st.caption("Sign in to access your projects.")
    st.button("Sign in", icon=":material/login:", type="primary", on_click=st.login)
    st.stop()

state.get_store()  # resolves the metadata backend once per run (connection is cached)

def P(path: str, title: str, icon: str, default: bool = False) -> st.Page:  # noqa: N802 - terse page factory
    return st.Page(f"app_pages/{path}.py", title=title, icon=f":material/{icon}:", default=default)


pages = {
    "Overview": [P("home", "Home", "home", default=True), P("project_workspace", "Project workspace", "folder")],
    "Data": [P("data_import", "Data import", "upload_file"), P("data_profiling", "Data profiling", "query_stats"),
             P("data_preparation", "Data preparation", "tune")],
    "Modeling": [P("experiment_config", "Experiment configuration", "science"),
                 P("model_training", "Model training", "model_training"),
                 P("model_leaderboard", "Model leaderboard", "leaderboard"),
                 P("model_evaluation", "Model evaluation", "analytics")],
    "Advanced modeling": [P("class_imbalance", "Class imbalance", "balance"),
                          P("hyperparameter_tuning", "Hyperparameter tuning", "tune"),
                          P("threshold_optimization", "Threshold optimization", "linear_scale"),
                          P("model_calibration", "Model calibration", "straighten"),
                          P("model_explainability", "Model explainability", "psychology"),
                          P("what_if", "What-if analysis", "science")],
    "Governance": [P("model_validation", "Model validation", "verified"),
                   P("experiment_history", "Experiment history", "history"),
                   P("model_registry", "Model registry", "inventory_2"),
                   P("report_generator", "Report generator", "description")],
    "Operations": [P("batch_predictions", "Batch predictions", "batch_prediction"),
                   P("model_monitoring", "Model monitoring", "monitor_heart")],
    "AI": [P("ai_assistant", "AI assistant", "smart_toy")],
    "System": [P("settings", "Settings", "settings")],
}

page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.segmented_control("Interface mode", ["Beginner", "Advanced"], key="ui_mode", required=True,
                         help="Advanced mode reveals detailed preprocessing, validation and model options.")
    project = state.current_project()
    with st.container(border=True):
        st.caption("Current context")
        st.markdown(f":material/folder: **{project['NAME']}**" if project else ":material/folder_off: No project open")
        meta = st.session_state.get("dataset_meta")
        if meta:
            st.markdown(f":material/table: {meta['name']} · {meta['n_rows']:,} rows")
        exp = state.experiment()
        if exp is not None:
            st.markdown(f":material/science: {exp.name}")
        backend = st.session_state.get("storage_backend", "—")
        st.caption(f"Metadata store: {backend} · v{APP_VERSION}")

page.run()

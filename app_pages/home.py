"""Home: landing dashboard, guided workflow and quick start."""
import pandas as pd
import streamlit as st

from components import state, ui
from config.settings import APP_NAME, PROBLEM_LABELS
from data.synthetic import DEMO_DATASETS

ui.page_header(APP_NAME, "A low-code workbench to develop, compare, evaluate and govern machine learning models.")
ui.workflow_stepper()

svc = state.get_service()
try:
    projects = svc.list_projects()
    experiments = svc.list_experiments()
except Exception as exc:  # noqa: BLE001
    ui.show_error(exc, "Check the metadata store in Settings, or switch to the local store.")
    projects, experiments = [], []
try:
    versions = state.get_registry().list_versions()
    alerts = state.get_batch().alerts()
except Exception:  # noqa: BLE001
    versions, alerts = [], pd.DataFrame()

with st.container(horizontal=True):
    st.metric("Active projects", len(projects), border=True)
    st.metric("Experiments", len(experiments), border=True)
    st.metric("Registered models", len(versions), border=True,
              help=f"{sum(v['LIFECYCLE_STATUS'] == 'PRODUCTION' for v in versions)} in production")
    st.metric("Monitoring alerts", len(alerts), border=True)
    st.metric("Demo datasets", len(DEMO_DATASETS), border=True)

left, right = st.columns([3, 2])
with left:
    with st.container(border=True):
        st.subheader("Projects")
        if projects:
            df = pd.DataFrame(projects)[["NAME", "DESCRIPTION", "OWNER", "UPDATED_AT"]]
            st.dataframe(df, hide_index=True, column_config={"NAME": "Project", "DESCRIPTION": "Description",
                                                             "OWNER": "Owner", "UPDATED_AT": "Updated"})
            names = {p["PROJECT_ID"]: p["NAME"] for p in projects}
            with st.container(horizontal=True, vertical_alignment="bottom"):
                pid = st.selectbox("Open project", list(names), format_func=lambda k: names[k], key="home_open")
                if st.button("Open", icon=":material/folder_open:", type="primary"):
                    state.set_project(svc.get_project(pid))
                    st.switch_page("app_pages/project_workspace.py")
        else:
            st.info("No projects yet. Create one, or start from a demo dataset.", icon=":material/info:")
        st.page_link("app_pages/project_workspace.py", label="Create a new project", icon=":material/add:")
    with st.container(border=True):
        st.subheader("Recent experiments")
        if experiments:
            df = pd.DataFrame(experiments[:10])[["NAME", "PROBLEM_TYPE", "TARGET", "STATUS", "STARTED_AT", "CREATED_BY"]]
            df["PROBLEM_TYPE"] = df["PROBLEM_TYPE"].map(PROBLEM_LABELS).fillna(df["PROBLEM_TYPE"])
            st.dataframe(df, hide_index=True)
        else:
            st.caption("Experiments you train appear here.")

with right:
    with st.container(border=True):
        st.subheader("Quick start with a demo")
        key = st.selectbox("Demo dataset", list(DEMO_DATASETS), key="home_demo", format_func=lambda k: f"{DEMO_DATASETS[k].name} · "
                           f"{DEMO_DATASETS[k].domain}")
        d = DEMO_DATASETS[key]
        st.caption(f"{PROBLEM_LABELS[d.problem_type]} · target `{d.target}`. {d.description}")
        if st.button("Create demo project", icon=":material/rocket_launch:", type="primary", width="stretch"):
            from data.synthetic import load_demo

            df = load_demo(key)
            project = svc.create_project(f"Demo: {d.name}", d.description,
                                         {"business_objective": d.description, "target": d.target,
                                          "problem_type": d.problem_type, "prediction_unit": d.domain})
            ds = svc.register_dataset(project["PROJECT_ID"], d.name, "synthetic", key, df,
                                      {"generator": key, "seed": "default"})
            state.set_project(svc.get_project(project["PROJECT_ID"]))
            state.set_dataset(df, {"name": d.name, "n_rows": len(df), "dataset_id": ds["DATASET_ID"],
                                   "source_type": "synthetic", "demo_key": key})
            st.switch_page("app_pages/data_profiling.py")
    with st.container(border=True):
        st.subheader("Monitoring alerts")
        if len(alerts):
            st.dataframe(alerts[["CREATED_AT", "MODEL_NAME", "VERSION", "CATEGORY", "FEATURE", "SEVERITY"]].head(10), hide_index=True)
            st.page_link("app_pages/model_monitoring.py", label="Open monitoring", icon=":material/monitor_heart:")
        else:
            st.caption("No warning or critical monitoring results.")
    with st.container(border=True):
        st.subheader("Registered models")
        if versions:
            from registry.service import STATUS_LABELS

            st.dataframe(pd.DataFrame([{"model": f"{v['MODEL_NAME']} v{v['VERSION']}", "status": STATUS_LABELS[v["LIFECYCLE_STATUS"]],
                                        "champion": bool(v.get("IS_CHAMPION"))} for v in versions[:10]]), hide_index=True)
        else:
            st.caption("No registered models yet.")
    with st.container(border=True):
        st.subheader("Roadmap status")
        st.markdown(":green[**Phases 1–5 implemented.**] See docs/DEVELOPMENT_CHECKLIST.md for verified scope and known limitations.")

"""Project workspace: create, open, edit, duplicate and archive projects."""
import pandas as pd
import streamlit as st

from components import state, ui
from config.settings import PROBLEM_LABELS
from services.auth import AccessDeniedError, can_write

ui.page_header("Project workspace", "Projects group datasets, experiments and model decisions for one business problem.")
svc = state.get_service()

tab_open, tab_new = st.tabs(["Open project", "New project"])

with tab_new:
    with st.form("new_project", border=True):
        name = st.text_input("Project name", max_chars=120)
        desc = st.text_area("Description", max_chars=2000)
        objective = st.text_area("Business objective", help="What decision will the model support, and how is success measured?")
        c1, c2 = st.columns(2)
        unit = c1.text_input("Prediction unit", placeholder="e.g. customer-month", help="The entity and time grain of one prediction.")
        horizon = c2.text_input("Prediction horizon", placeholder="e.g. 90 days", help="How far ahead the outcome is predicted.")
        members = st.text_input("Members with read access", placeholder="Comma-separated user names",
                                help="Only the owner can modify the project; members can view it.")
        if st.form_submit_button("Create project", type="primary", icon=":material/add:"):
            try:
                p = svc.create_project(name, desc, {"business_objective": objective, "prediction_unit": unit,
                                                    "prediction_horizon": horizon}, members.split(","))
                state.set_project(p)
                st.toast(f"Project '{p['NAME']}' created.", icon=":material/check:")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

with tab_open:
    show_archived = st.toggle("Show archived projects")
    projects = svc.list_projects(include_archived=show_archived)
    if not projects:
        st.info("No projects available. Create one in the 'New project' tab.")
    else:
        names = {p["PROJECT_ID"]: f"{p['NAME']}{' (archived)' if p['STATUS'] == 'ARCHIVED' else ''}" for p in projects}
        current = state.current_project()
        ids = list(names)
        idx = ids.index(current["PROJECT_ID"]) if current and current["PROJECT_ID"] in ids else 0
        with st.container(horizontal=True, vertical_alignment="bottom"):
            pid = st.selectbox("Project", ids, index=idx, format_func=lambda k: names[k])
            if st.button("Open", type="primary", icon=":material/folder_open:"):
                try:
                    state.set_project(svc.get_project(pid))
                    st.rerun()
                except AccessDeniedError as exc:
                    st.error(str(exc))

project = state.current_project()
if project is None:
    st.stop()

project = svc.get_project(project["PROJECT_ID"])  # refresh
st.session_state["project"] = project
cfg = project.get("CONFIG") or {}
editable = can_write(project, svc.user)

st.divider()
st.subheader(project["NAME"])
st.caption(f"Owner {project['OWNER']} · created {project['CREATED_AT']} · status {project['STATUS']}")

with st.container(horizontal=True):
    st.metric("Datasets", len(svc.list_datasets(project["PROJECT_ID"])), border=True)
    st.metric("Experiments", len(svc.list_experiments(project["PROJECT_ID"])), border=True)
    st.metric("Problem type", PROBLEM_LABELS.get(cfg.get("problem_type"), "Not set"), border=True)
    st.metric("Target", cfg.get("target") or "Not set", border=True)

with st.form("edit_project", border=True):
    st.markdown("**Project definition**")
    desc = st.text_area("Description", project.get("DESCRIPTION") or "", disabled=not editable)
    objective = st.text_area("Business objective", cfg.get("business_objective", ""), disabled=not editable)
    c1, c2, c3 = st.columns(3)
    unit = c1.text_input("Prediction unit", cfg.get("prediction_unit", ""), disabled=not editable)
    obs = c2.text_input("Observation date (column or description)", cfg.get("observation_date", ""), disabled=not editable)
    horizon = c3.text_input("Prediction horizon", cfg.get("prediction_horizon", ""), disabled=not editable)
    members = st.text_input("Members with read access", ", ".join(project.get("MEMBERS") or []), disabled=not editable)
    if st.form_submit_button("Save changes", icon=":material/save:", disabled=not editable):
        svc.update_project(project["PROJECT_ID"], description=desc,
                           members=[m.strip().upper() for m in members.split(",") if m.strip()],
                           config={**cfg, "business_objective": objective, "prediction_unit": unit,
                                   "observation_date": obs, "prediction_horizon": horizon})
        st.toast("Project saved.", icon=":material/check:")
        st.rerun()
if not editable:
    st.caption("You have read-only access to this project.")

with st.container(horizontal=True):
    if st.button("Duplicate", icon=":material/content_copy:"):
        state.set_project(svc.duplicate_project(project["PROJECT_ID"]))
        st.rerun()
    archived = project["STATUS"] == "ARCHIVED"
    if st.button("Restore" if archived else "Archive", icon=":material/archive:", disabled=not editable):
        svc.archive_project(project["PROJECT_ID"], archived=not archived)
        st.rerun()

with st.expander("Datasets in this project", icon=":material/table:"):
    datasets = svc.list_datasets(project["PROJECT_ID"])
    if datasets:
        dsf = pd.DataFrame(datasets)[["DATASET_ID", "NAME", "SOURCE_TYPE", "SOURCE_REF", "N_ROWS", "N_COLS", "CREATED_AT"]]
        st.dataframe(dsf, hide_index=True)
        labels = {d["DATASET_ID"]: f"{d['NAME']} ({d['N_ROWS']:,} rows, {d['CREATED_AT']})" for d in datasets}
        with st.container(horizontal=True, vertical_alignment="bottom"):
            did = st.selectbox("Dataset snapshot", list(labels), format_func=lambda k: labels[k])
            if st.button("Load snapshot", icon=":material/download:"):
                df = svc.load_dataset(did)
                d = next(x for x in datasets if x["DATASET_ID"] == did)
                state.set_dataset(df, {"name": d["NAME"], "n_rows": len(df), "dataset_id": did,
                                       "source_type": d["SOURCE_TYPE"]})
                st.toast("Dataset snapshot loaded.", icon=":material/check:")
    else:
        st.caption("No datasets yet.")
        st.page_link("app_pages/data_import.py", label="Import data", icon=":material/upload_file:")

with st.expander("Governance roles", icon=":material/admin_panel_settings:"):
    st.caption("The owner is always developer and admin. Assign validator / approver roles to members; a model's "
               "developer can never validate or approve their own version.")
    from services.auth import ROLES

    role_map = cfg.get("roles") or {}
    members_list = project.get("MEMBERS") or []
    if not members_list:
        st.info("Add members above first.")
    else:
        roles_df = pd.DataFrame([{"member": m, **{r: r in role_map.get(m, []) for r in ROLES}} for m in members_list])
        edited_roles = st.data_editor(roles_df, hide_index=True, disabled=["member"] if editable else True, key="roles_editor")
        if editable and st.button("Save roles", icon=":material/save:"):
            new_map = {row["member"]: [r for r in ROLES if row[r]] for row in edited_roles.to_dict("records")}
            svc.update_project_config(project["PROJECT_ID"], roles=new_map)
            st.toast("Roles saved.", icon=":material/check:")
            st.rerun()

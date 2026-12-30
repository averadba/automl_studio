"""Report generator: executive, technical and validation reports (HTML, Excel, PDF)."""
import streamlit as st

from ai.assistant import ask, experiment_context
from components import state, ui
from registry.service import STATUS_LABELS
from reporting.reports import KINDS, build_report, to_excel, to_html, to_pdf
from validation.workspace import evidence

ui.page_header("Report generator", "Downloadable documentation of the exact model evaluated.")
project = ui.require_project()
exp = ui.require_experiment()
reg = state.get_registry()

kind = st.segmented_control("Report type", list(KINDS), format_func=lambda k: KINDS[k], default="executive", required=True)
versions = [v for v in reg.list_versions(project["PROJECT_ID"]) if v["EXPERIMENT_ID"] == exp.experiment_id]
vlabels = {None: "— not registered (choose a model) —", **{v["VERSION_ID"]: f"{v['MODEL_NAME']} v{v['VERSION']} · "
                                                           f"{STATUS_LABELS[v['LIFECYCLE_STATUS']]}" for v in versions}}
vid = st.selectbox("Registered version", list(vlabels), format_func=lambda k: vlabels[k])
version = reg.get_version(vid) if vid else None
run = exp.get_run(version["RUN_ID"]) if version else ui.run_picker(exp, key="rep_run")
if kind == "validation" and version is None:
    st.info("A validation report documents a registered version; select one above.")
    st.stop()
validation = state.get_validation().get(version) if version else None

importance = st.session_state.get("perm")
include_ai = st.toggle("Include AI-generated narrative (labelled)", disabled=not state.ai_enabled(),
                       help="Requires the AI assistant to be enabled in Settings.")
if st.button("Build report", type="primary", icon=":material/description:"):
    ai_text = None
    if include_ai:
        task = {"executive": "executive_summary", "technical": "draft_documentation", "validation": "validation_questions"}[kind]
        with st.spinner("Generating AI narrative..."):
            try:
                out = ask(task, experiment_context(exp, run), model=state.user_settings().get("ai_model") or "claude-sonnet-4-6")
                ai_text = out["answer"] + (f"\n\n[Unverified numbers: {', '.join(out['unverified_numbers'])}]"
                                           if out["unverified_numbers"] else "")
            except Exception as exc:  # noqa: BLE001
                ui.show_error(exc, "Report built without AI narrative.")
    rep = build_report(kind, project, exp, run, version, validation, evidence(exp, run), importance, ai_text)
    st.session_state["report"] = rep

rep = st.session_state.get("report")
if rep is not None:
    html_doc = to_html(rep)
    base = f"{kind}_report_{exp.experiment_id}"
    with st.container(horizontal=True):
        st.download_button("HTML", html_doc, f"{base}.html", mime="text/html", icon=":material/html:")
        st.download_button("Excel", to_excel(rep), f"{base}.xlsx", icon=":material/table_view:")
        try:
            st.download_button("PDF", to_pdf(rep), f"{base}.pdf", mime="application/pdf", icon=":material/picture_as_pdf:")
        except Exception as exc:  # noqa: BLE001
            ui.show_error(exc, "Use the HTML or Excel version.")
    with st.container(border=True, height=600):
        st.html(html_doc)

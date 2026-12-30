"""Shared page-level UI building blocks."""
from __future__ import annotations

from typing import List, Optional

import pandas as pd
import streamlit as st

from components import state
from components.glossary import GLOSSARY

WORKFLOW = [
    ("Import", "app_pages/data_import.py"), ("Prepare", "app_pages/data_preparation.py"),
    ("Setup", "app_pages/experiment_config.py"), ("Train", "app_pages/model_training.py"),
    ("Evaluate", "app_pages/model_evaluation.py"), ("Validate", "app_pages/model_validation.py"),
    ("Register", "app_pages/model_registry.py"), ("Predict", "app_pages/batch_predictions.py"),
    ("Monitor", "app_pages/model_monitoring.py"),
]


def page_header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)


def workflow_stepper(current: Optional[str] = None) -> None:
    """Horizontal guided workflow with completion state derived from the session."""
    done = {
        "Import": state.dataset() is not None,
        "Prepare": st.session_state.get("prep_confirmed", False),
        "Setup": st.session_state.get("exp_config") is not None,
        "Train": state.experiment() is not None,
        "Evaluate": state.experiment() is not None and st.session_state.get("evaluated", False),
    }
    with st.container(horizontal=True, gap="small"):
        for i, (label, page) in enumerate(WORKFLOW):
            icon = ":material/check_circle:" if done.get(label) else ":material/radio_button_unchecked:"
            if label == current:
                icon = ":material/play_circle:"
            st.page_link(page, label=f"{i + 1}. {label}", icon=icon)


def require_project() -> dict:
    project = state.current_project()
    if project is None:
        st.info("Create or open a project to continue.", icon=":material/folder_open:")
        st.page_link("app_pages/project_workspace.py", label="Go to project workspace", icon=":material/arrow_forward:")
        st.stop()
    return project


def require_dataset() -> pd.DataFrame:
    df = state.dataset()
    if df is None:
        st.info("Import a dataset first.", icon=":material/upload_file:")
        st.page_link("app_pages/data_import.py", label="Go to data import", icon=":material/arrow_forward:")
        st.stop()
    return df


def require_experiment():
    exp = state.experiment()
    if exp is None:
        st.info("Train an experiment or load one from the experiment history.", icon=":material/model_training:")
        with st.container(horizontal=True):
            st.page_link("app_pages/model_training.py", label="Model training", icon=":material/arrow_forward:")
            st.page_link("app_pages/experiment_history.py", label="Experiment history", icon=":material/history:")
        st.stop()
    return exp


def explain(*topics: str) -> None:
    """Expandable explanations of statistical concepts (progressive disclosure)."""
    with st.expander("Concepts explained", icon=":material/school:"):
        for t in topics:
            if t in GLOSSARY:
                st.markdown(f"**{GLOSSARY[t][0]}** — {GLOSSARY[t][1]}")


def fmt_metric(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    return f"{v:,.4f}" if abs(v) < 1000 else f"{v:,.1f}"


def show_error(exc: Exception, recovery: str) -> None:
    st.error(f"{type(exc).__name__}: {exc}", icon=":material/error:")
    st.caption(f"How to recover: {recovery}")


def run_picker(exp, label: str = "Model", key: str = "run_pick", where=None, default_best: bool = True):
    """Select a completed run; ``where`` filters runs (e.g. probability models only)."""
    runs = [r for r in exp.completed_runs() if where is None or where(r)]
    if not runs:
        st.info("No eligible models in this experiment.")
        st.stop()
    ids = [r.run_id for r in runs]
    names = {r.run_id: r.name + (" (best)" if r.run_id == exp.best_run_id else "") for r in runs}
    default = exp.best_run_id if default_best and exp.best_run_id in ids else ids[0]
    rid = st.selectbox(label, ids, index=ids.index(default), format_func=lambda r: names[r], key=key)
    return exp.get_run(rid)


def ai_panel(task: str, context: dict, key: str, audience: str = "business stakeholder", question: bool = False) -> None:
    """Optional Cortex AI interpretation, clearly separated from computed statistics."""
    from ai.assistant import TASKS, ask

    with st.expander("AI interpretation (Cortex)", icon=":material/auto_awesome:"):
        if not state.ai_enabled():
            st.caption("Enable the AI assistant in Settings (requires the Snowflake backend and the CORTEX_USER role). "
                       "Only aggregated results are sent; raw data never is.")
            return
        st.caption(f"Task: {TASKS.get(task, task)}")
        q = st.text_area("Question", key=f"{key}_q", max_chars=2000) if question else ""
        if st.button("Generate", key=f"{key}_go", icon=":material/auto_awesome:"):
            model = state.user_settings().get("ai_model") or "claude-sonnet-4-6"
            with st.spinner("Calling AI_COMPLETE..."):
                try:
                    st.session_state[f"{key}_out"] = ask(task, context, q, model=model, audience=audience)
                except Exception as exc:  # noqa: BLE001
                    show_error(exc, "Check Cortex availability, the CORTEX_USER role and the selected model in Settings.")
        out = st.session_state.get(f"{key}_out")
        if out:
            st.info("AI-generated interpretation — not a computed result. Verify before use.", icon=":material/smart_toy:")
            with st.container(border=True):
                st.markdown(out["answer"])
            if out["unverified_numbers"]:
                st.warning("Numbers not found in the computed results: " + ", ".join(out["unverified_numbers"]),
                           icon=":material/rule:", title="Unverified numbers")
            else:
                st.caption(f"All numbers in the response match computed results · model {out['model']}")

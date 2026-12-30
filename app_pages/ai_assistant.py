"""AI analytics assistant grounded in the active experiment's computed results."""
import streamlit as st

from ai.assistant import TASKS, ask, experiment_context
from components import state, ui

ui.page_header("AI assistant", "Plain-language help grounded in computed results. AI output is interpretation, not evidence.")
ui.require_project()
if not state.ai_enabled():
    st.info("The AI assistant is off. Enable it in Settings (requires the Snowflake backend and the SNOWFLAKE.CORTEX_USER "
            "database role). Only aggregated results are sent to Cortex — never raw dataset rows.", icon=":material/smart_toy:")
    st.page_link("app_pages/settings.py", label="Settings", icon=":material/settings:")
    st.stop()
exp = ui.require_experiment()
run = ui.run_picker(exp, "Model in focus", key="ai_run")
ctx = experiment_context(exp, run)
model = state.user_settings().get("ai_model") or "claude-sonnet-4-6"

with st.expander("Context sent to the model", icon=":material/data_object:"):
    st.json(ctx, expanded=False)
    st.caption("Aggregated metrics, configuration, feature names and leakage findings only.")

st.markdown("**Quick tasks**")
task = st.pills("Task", list(TASKS), format_func=lambda k: k.replace("_", " ").capitalize(), default="explain_results",
                label_visibility="collapsed")
audience = st.segmented_control("Audience", ["business stakeholder", "data scientist", "independent model validator", "executive"],
                                default="business stakeholder", required=True)

st.session_state.setdefault("ai_chat", [])
for msg in st.session_state["ai_chat"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("unverified"):
            st.warning("Numbers not found in computed results: " + ", ".join(msg["unverified"]), icon=":material/rule:")
        if msg["role"] == "assistant":
            st.caption(f"AI-generated interpretation · {msg['model']} · verify before use")

prompt = st.chat_input("Ask about these results (e.g. 'Why is recall low?')")
run_task = st.button("Run selected task", icon=":material/play_arrow:")
if prompt or run_task:
    text = prompt or TASKS[task or "explain_results"]
    st.session_state["ai_chat"].append({"role": "user", "content": text})
    with st.spinner("Calling Cortex AI_COMPLETE..."):
        try:
            out = ask((task or "explain_results") if run_task else "explain_results", ctx, prompt or "", model=model, audience=audience)
            st.session_state["ai_chat"].append({"role": "assistant", "content": out["answer"],
                                                "unverified": out["unverified_numbers"], "model": model})
        except Exception as exc:  # noqa: BLE001
            st.session_state["ai_chat"].append({"role": "assistant", "content": f"Request failed: {exc}", "model": model})
    st.rerun()
if st.session_state["ai_chat"] and st.button("Clear conversation"):
    st.session_state["ai_chat"] = []
    st.rerun()

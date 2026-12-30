"""What-if analysis: hypothetical predictions for modified observations."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import state, ui
from config.settings import ProblemType
from explainability.whatif import describe_output, eligible_features, predict_rows
from services.auth import can_write

ui.page_header("What-if analysis", "Simulate model predictions for hypothetical inputs.")
st.warning("Outputs are hypothetical model predictions, not guaranteed real-world outcomes or causal effects of changing "
           "a variable.", icon=":material/science:", title="Hypothetical")
project = ui.require_project()
exp = ui.require_experiment()
cfg, pt = exp.config, exp.config.problem_type
svc = state.get_service()
pcfg = project.get("CONFIG") or {}
run = ui.run_picker(exp, key="wi_run", where=lambda r: "Dummy" not in r.name)
labels = [str(c) for c in exp.class_labels]
thr = getattr(run, "threshold", 0.5)

with st.expander("Immutable variables (administrators)", icon=":material/lock:"):
    immutable = st.multiselect("Variables users may not modify", cfg.features, default=[f for f in pcfg.get("immutable_features", [])
                                                                                     if f in cfg.features],
                               disabled=not can_write(project, svc.user),
                               help="Use for protected attributes or variables that cannot plausibly change.")
    if can_write(project, svc.user) and st.button("Save immutable list"):
        st.session_state["project"] = svc.update_project_config(project["PROJECT_ID"], immutable_features=immutable)
eligible = eligible_features(exp, immutable)

part = st.segmented_control("Observation source", ["Final test", "Training"], default="Final test", required=True)
idx = exp.test_idx if part == "Final test" else exp.train_idx
pos = st.number_input("Observation", 0, len(idx) - 1, 0)
original = exp.data[cfg.features].iloc[[idx[int(pos)]]]
key = f"wi_{run.run_id}_{part}_{pos}"
if st.button("Reset observation", icon=":material/restart_alt:"):
    for f in cfg.features:
        st.session_state.pop(f"{key}_{f}", None)

modified = original.copy()
cols = st.columns(3)
for i, f in enumerate(cfg.features):
    v = original.iloc[0][f]
    with cols[i % 3]:
        if f not in eligible:
            st.text_input(f, str(v), disabled=True, key=f"{key}_{f}_ro", help="Identifier or immutable variable")
            continue
        if f in exp.feature_groups.get("numeric", []):
            s = exp.data[f]
            lo, hi = float(s.min()), float(s.max())
            default = float(v) if pd.notna(v) else float(s.median())
            modified[f] = st.number_input(f, value=default, key=f"{key}_{f}",
                                          help=f"Observed range {lo:,.3g} – {hi:,.3g}; values outside it are extrapolation.")
        elif f in exp.feature_groups.get("categorical", []):
            opts = sorted(exp.data[f].dropna().astype(str).unique().tolist())[:200]
            cur = str(v) if pd.notna(v) else opts[0]
            modified[f] = st.selectbox(f, opts, index=opts.index(cur) if cur in opts else 0, key=f"{key}_{f}")
        else:
            st.text_input(f, str(v), disabled=True, key=f"{key}_{f}_ro2")

n_cls = len(labels)
p0, p1 = predict_rows(run, original, pt, n_cls), predict_rows(run, modified, pt, n_cls)
o0, o1 = describe_output(p0, pt, labels, thr), describe_output(p1, pt, labels, thr)
c1, c2 = st.columns(2)
if pt == ProblemType.BINARY:
    c1.metric("Original P(" + labels[1] + ")", f"{o0['probability']:.4f}", border=True)
    c2.metric("Hypothetical P(" + labels[1] + ")", f"{o1['probability']:.4f}", delta=f"{o1['probability'] - o0['probability']:+.4f}", border=True)
    st.caption(f"Predicted class: {o0['predicted_class']} → {o1['predicted_class']} (threshold {thr:.2f})")
    fig = go.Figure(go.Bar(x=["Original", "Hypothetical"], y=[o0["probability"], o1["probability"]]))
    fig.add_hline(y=thr, line_dash="dash", annotation_text="threshold")
    fig.update_layout(height=300, yaxis_range=[0, 1], yaxis_title=f"P({labels[1]})")
    st.plotly_chart(fig, alt="Original versus hypothetical probability")
elif pt == ProblemType.MULTICLASS:
    df = pd.DataFrame({"class": labels, "original": list(o0["probabilities"].values()), "hypothetical": list(o1["probabilities"].values())})
    st.dataframe(df, hide_index=True)
    st.caption(f"Predicted class: {o0['predicted_class']} → {o1['predicted_class']}")
else:
    c1.metric("Original prediction", f"{o0['prediction']:,.4f}", border=True)
    c2.metric("Hypothetical prediction", f"{o1['prediction']:,.4f}", delta=f"{o1['prediction'] - o0['prediction']:+,.4f}", border=True)

changed = {f: {"from": str(original.iloc[0][f]), "to": str(modified.iloc[0][f])} for f in cfg.features
           if str(original.iloc[0][f]) != str(modified.iloc[0][f])}
name = st.text_input("Scenario name", f"Scenario {len(pcfg.get('whatif_scenarios', [])) + 1}")
if st.button("Save scenario", icon=":material/bookmark_add:", disabled=not changed or not can_write(project, svc.user)):
    scen = list(pcfg.get("whatif_scenarios", []))[-49:] + [{"name": name, "experiment_id": exp.experiment_id, "run_id": run.run_id,
                                                           "row": int(idx[int(pos)]), "changes": changed, "original": o0, "hypothetical": o1}]
    st.session_state["project"] = svc.update_project_config(project["PROJECT_ID"], whatif_scenarios=scen)
    st.toast("Scenario saved.", icon=":material/check:")
saved = (st.session_state["project"].get("CONFIG") or {}).get("whatif_scenarios", [])
if saved:
    with st.expander(f"Saved scenarios ({len(saved)})", icon=":material/bookmarks:"):
        st.dataframe(pd.DataFrame([{"name": s["name"], "row": s["row"], "changes": s["changes"], "original": s["original"],
                                    "hypothetical": s["hypothetical"]} for s in saved]).astype(str), hide_index=True)

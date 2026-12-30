"""Class imbalance: adjusted distributions and comparison of handling strategies."""
import pandas as pd
import plotly.express as px
import streamlit as st

from components import state, ui
from config.settings import CLASSIFICATION_TYPES
from modeling.catalog import CATALOG
from modeling.imbalance import LABELS, METHODS, build_model_pipeline, resampled_distribution
from modeling.trainer import add_run, evaluate_template

ui.page_header("Class imbalance", "Compare imbalance strategies on validation folds; resampling touches training folds only.")
ui.require_project()
exp = ui.require_experiment()
cfg = exp.config
if cfg.problem_type not in CLASSIFICATION_TYPES:
    st.info("Class imbalance handling applies to classification experiments.")
    st.stop()

labels = [str(c) for c in exp.class_labels]
X_train = exp.data[cfg.features].iloc[exp.train_idx]
y_train = exp.y[exp.train_idx]

c1, c2 = st.columns([1, 2])
method = c1.selectbox("Strategy", METHODS, format_func=LABELS.get, index=METHODS.index("smote"))
with c2:
    try:
        dist = resampled_distribution(X_train, y_train, exp.prep, exp.feature_groups, method, cfg.split.seed)
        dist["class"] = [labels[int(i)] for i in dist["class"]]
        long = dist.melt(id_vars="class", var_name="distribution", value_name="rows")
        st.plotly_chart(px.bar(long, x="class", y="rows", color="distribution", barmode="group",
                               title="Training partition: original vs adjusted"), alt="Class counts before and after adjustment")
        if method == "class_weight":
            st.caption("Class weights leave the data unchanged and reweight errors inside the algorithm.")
    except Exception as exc:  # noqa: BLE001
        ui.show_error(exc, "SMOTE needs enough minority rows per class; SMOTENC needs categorical features.")
st.caption("Validation folds, the final test set and future scoring data are never resampled.")

st.subheader("Compare strategies")
base = ui.run_picker(exp, "Base algorithm", key="imb_run", where=lambda r: r.algorithm in CATALOG and getattr(r, "kind", "base") == "base")
chosen = st.pills("Strategies", METHODS, selection_mode="multi", default=["none", "class_weight", "random_oversample", "smote"],
                  format_func=LABELS.get)
add_to_board = st.toggle("Add variants to the leaderboard", True)
if st.button("Run comparison", type="primary", icon=":material/balance:") and chosen:
    spec = CATALOG[base.algorithm]
    rows, bar = [], st.progress(0.0)
    for i, m in enumerate(chosen):
        bar.progress(i / len(chosen), text=f"{LABELS[m]}...")
        if m == "class_weight" and not spec.supports_class_weight:
            rows.append({"strategy": LABELS[m], "status": "SKIPPED", "error": "Algorithm does not support class weights."})
            continue
        try:
            est = spec.factory(cfg.split.seed, m == "class_weight")
            tpl = build_model_pipeline(exp.prep, exp.feature_groups, est, m, cfg.split.seed)
            run = evaluate_template(exp, tpl, base.algorithm, f"{spec.name} [{LABELS[m]}]")
            run.imbalance, run.kind = m, "imbalance"
            row = {"strategy": LABELS[m], "status": run.status, "error": run.error, "run_id": run.run_id}
            row.update({k: run.metrics.get("oof", {}).get(k) for k in
                        ("balanced_accuracy", "recall", "precision", "f1", "average_precision", "roc_auc", "brier", "log_loss")})
            rows.append(row)
            if add_to_board and run.status == "COMPLETED" and m != getattr(base, "imbalance", "none"):
                add_run(exp, run)
        except Exception as exc:  # noqa: BLE001
            rows.append({"strategy": LABELS[m], "status": "FAILED", "error": f"{type(exc).__name__}: {exc}"})
    bar.progress(1.0, text="Done")
    st.session_state["imb_compare"] = pd.DataFrame(rows)
    if add_to_board:
        state.persist_experiment()

table = st.session_state.get("imb_compare")
if table is not None:
    st.dataframe(table.drop(columns=[c for c in ("run_id",) if c in table.columns]), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in table.columns
                                if c not in ("strategy", "status", "error")})
    st.caption("Out-of-fold metrics at a 0.50 threshold. Resampling often raises recall at the cost of precision and "
               "calibration (Brier / log loss); judge by the metric that matches the business decision, and "
               "re-optimise the threshold afterwards.")

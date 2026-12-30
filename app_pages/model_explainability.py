"""Model explainability: SHAP, permutation and native importance, PDP/ICE and local explanations."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from ai.assistant import experiment_context
from components import ui
from config.settings import ProblemType
from explainability import explain as ex

ui.page_header("Model explainability", "How the model uses features. These are associations learned from data, not causal effects.")
ui.require_project()
exp = ui.require_experiment()
cfg, pt = exp.config, exp.config.problem_type
run = ui.run_picker(exp, key="xai_run", where=lambda r: "Dummy" not in r.name)
labels = [str(c) for c in exp.class_labels]
X = exp.data[cfg.features]
class_index = 1
if pt == ProblemType.MULTICLASS:
    class_index = st.selectbox("Explained class", range(len(labels)), format_func=lambda i: labels[i])
if getattr(run, "calibration", None):
    st.info("This model is calibrated. SHAP values explain the underlying **uncalibrated** model's output; partial "
            "dependence uses the final calibrated predictions.", icon=":material/info:")

view = st.segmented_control("View", ["Global (SHAP)", "Permutation & native", "Partial dependence / ICE", "Local explanation"],
                            default="Global (SHAP)", required=True)
n = st.slider("Rows explained (sampled from the training partition)", 50, 2000, 300, 50,
              help="SHAP cost grows with rows; model-agnostic (permutation) explainers are much slower than tree explainers.")
memo = (run.run_id, n, class_index)


def _shap():
    if st.session_state.get("shap_key") != memo:
        with st.spinner("Computing SHAP values..."):
            st.session_state["shap"] = ex.compute_shap(run, X.iloc[exp.train_idx], X.iloc[exp.train_idx], pt, class_index,
                                                       max_rows=n, seed=cfg.split.seed)
            st.session_state["shap_key"] = memo
    return st.session_state["shap"]


try:
    if view == "Global (SHAP)":
        res = _shap()
        st.caption(f"Explainer: {res.explainer} · output scale: **{res.scale}** · base value {res.base_value:.4f}")
        c1, c2 = st.columns(2)
        c1.plotly_chart(ex.shap_bar_fig(res), alt="Mean absolute SHAP value per feature")
        c2.plotly_chart(ex.beeswarm_fig(res), alt="SHAP beeswarm: per-row contributions coloured by feature value")
        imp = ex.mean_abs_shap(res)
        st.dataframe(imp, hide_index=True)
        ui.ai_panel("interpret_shap", experiment_context(exp, run, {"mean_abs_shap": imp.round(5).to_dict("records"),
                                                                     "shap_output_scale": res.scale}), key="ai_shap")
    elif view == "Permutation & native":
        part = st.segmented_control("Data for permutation importance", ["Training sample", "Final test (descriptive)"],
                                    default="Training sample", required=True)
        idx = exp.train_idx if part == "Training sample" else exp.test_idx
        scoring = {"roc_auc": "roc_auc", "rmse": "neg_root_mean_squared_error", "balanced_accuracy": "balanced_accuracy",
                   "r2": "r2", "mae": "neg_mean_absolute_error"}.get(cfg.metric)
        if pt == ProblemType.MULTICLASS and scoring == "roc_auc":
            scoring = "roc_auc_ovr"
        if st.button("Compute permutation importance", icon=":material/shuffle:"):
            with st.spinner("Permuting features..."):
                st.session_state["perm"] = ex.permutation_importance_frame(run.pipeline, X.iloc[idx], exp.y[idx], scoring,
                                                                           seed=cfg.split.seed)
        perm = st.session_state.get("perm")
        if perm is not None:
            st.plotly_chart(px.bar(perm.head(20), x="importance_mean", y="feature", error_x="importance_std", orientation="h",
                                   title=f"Permutation importance (drop in {scoring or 'score'})").update_yaxes(autorange="reversed"),
                            alt="Permutation feature importance")
            if part != "Training sample":
                st.caption("Computed on the final test set for description only; it was not used for any modeling decision.")
        nat = ex.native_importance(run)
        if nat is not None:
            st.plotly_chart(px.bar(nat.head(20), x="importance", y="feature", orientation="h",
                                   title=f"Native importance ({nat.type.iloc[0]})").update_yaxes(autorange="reversed"),
                            alt="Model-native feature importance")
        else:
            st.caption("This algorithm has no native importance measure.")
    elif view == "Partial dependence / ICE":
        feat = st.selectbox("Feature", cfg.features)
        categorical = feat in exp.feature_groups.get("categorical", [])
        if feat in exp.feature_groups.get("datetime", []):
            st.info("Partial dependence is not supported for datetime inputs.")
        else:
            st.plotly_chart(ex.pdp_ice_fig(run.pipeline, X.iloc[exp.train_idx], feat, categorical,
                                           labels[class_index] if labels else "", max_rows=min(n, 500), seed=cfg.split.seed),
                            alt=f"Partial dependence of the prediction on {feat}")
            st.caption("Shows how the model's average prediction changes as one feature varies with others held at observed "
                       "values. Correlated features make these curves less reliable; they are not causal effects.")
    else:
        res = _shap()
        i = st.number_input("Observation (row in the explained sample)", 0, len(res.raw) - 1, 0)
        row = res.raw.iloc[[int(i)]]
        from modeling.trainer import predict_output

        out = predict_output(run.pipeline, row, pt, len(labels) or None)
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown("**Input values**")
            st.dataframe(row.T.rename(columns={row.index[0]: "value"}).astype(str))
            if pt == ProblemType.BINARY:
                thr = getattr(run, "threshold", 0.5)
                st.metric(f"P({labels[1]})", f"{out[0]:.4f}", border=True)
                st.metric("Predicted class", labels[1] if out[0] >= thr else labels[0], border=True, help=f"Threshold {thr:.2f}")
            elif pt == ProblemType.MULTICLASS:
                st.metric("Predicted class", labels[int(np.argmax(out[0]))], border=True)
                st.metric(f"P({labels[class_index]})", f"{out[0][class_index]:.4f}", border=True)
            else:
                st.metric("Prediction", f"{out[0]:,.4f}", border=True)
        with c2:
            st.plotly_chart(ex.waterfall_fig(res, int(i)), alt="SHAP waterfall for the selected observation")
        contrib = ex.local_contributions(res, int(i))
        c1, c2 = st.columns(2)
        c1.markdown("**Pushing the output up**")
        c1.dataframe(contrib[contrib.shap > 0].head(10), hide_index=True)
        c2.markdown("**Pushing the output down**")
        c2.dataframe(contrib[contrib.shap < 0].head(10), hide_index=True)
        st.caption(f"Contributions are on the {res.scale} scale"
                   + ("; tree-boosting margins are log-odds, so they do not add up to the probability directly." if "log-odds" in res.scale else "."))
except Exception as exc:  # noqa: BLE001
    ui.show_error(exc, "Try fewer rows or another model; some explainers do not support every algorithm.")

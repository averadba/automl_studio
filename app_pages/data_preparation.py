"""Data preparation: configure a reproducible, leakage-safe preprocessing pipeline."""
import pandas as pd
import streamlit as st

from components import state, ui
from preprocessing import pipeline as pp

ui.page_header("Data preparation", "Configure transformations. Learned steps are fitted on training data only, inside each fold.")
ui.workflow_stepper("Prepare")
project = ui.require_project()
df = ui.require_dataset()
cfg = state.prep_config()
advanced = state.is_advanced()
profile = st.session_state.get("profile")
flagged = {f["column"] for f in (profile.flags if profile else [])
           if f["issue"].startswith(("Potential identifier", "Potential leakage", "Constant"))}

st.subheader("Variables")
if flagged:
    st.caption(f"Profiling flagged: {', '.join(sorted(flagged))}. Review before including them.")
col_table = pd.DataFrame({
    "column": df.columns, "include": [c not in cfg.exclude for c in df.columns],
    "rename_to": [cfg.rename.get(c, "") for c in df.columns], "dtype": df.dtypes.astype(str).values,
    "cast_to": [cfg.casts.get(c, "auto") for c in df.columns],
    "flagged": [c in flagged for c in df.columns],
})
if flagged and st.button("Exclude all flagged variables", icon=":material/block:"):
    cfg.exclude = sorted(set(cfg.exclude) | flagged)
    st.rerun()
edited = st.data_editor(col_table, hide_index=True, key="prep_columns", disabled=["column", "dtype", "flagged"],
                        column_config={"include": st.column_config.CheckboxColumn("Include"),
                                       "rename_to": st.column_config.TextColumn("Rename to", max_chars=120),
                                       "cast_to": st.column_config.SelectboxColumn("Type", options=["auto"] + pp.CAST_TYPES),
                                       "flagged": st.column_config.CheckboxColumn("Flagged")})

c1, c2 = st.columns(2)
with c1.container(border=True):
    st.markdown("**Missing values**")
    num_imp = st.selectbox("Numeric imputation", pp.NUMERIC_IMPUTERS, index=pp.NUMERIC_IMPUTERS.index(cfg.numeric_imputer),
                           help="Statistics are computed on the training fold only.")
    fill = st.number_input("Numeric constant", value=float(cfg.numeric_fill_value)) if num_imp == "constant" else cfg.numeric_fill_value
    indicators = st.toggle("Add missing-value indicator columns", cfg.add_missing_indicators,
                           help="Lets models learn from the fact that a value is missing.")
    cat_imp = st.selectbox("Categorical imputation", pp.CATEGORICAL_IMPUTERS,
                           index=pp.CATEGORICAL_IMPUTERS.index(cfg.categorical_imputer),
                           help="'constant' fills a '__missing__' category.")
with c2.container(border=True):
    st.markdown("**Encoding and scaling**")
    encoder = st.selectbox("Categorical encoding", pp.ENCODERS, index=pp.ENCODERS.index(cfg.encoder),
                           help="One-hot: indicator per category. Ordinal: integer codes (good for trees). "
                                "Frequency: category share in training data (compact for high cardinality).")
    max_cat = st.number_input("Max one-hot categories per column", 2, 200, cfg.max_onehot_categories,
                              help="Less frequent categories are merged into an 'infrequent' bucket.") if encoder == "onehot" else cfg.max_onehot_categories
    scaler = st.selectbox("Numeric scaling", pp.SCALERS, index=pp.SCALERS.index(cfg.scaler),
                          help="Matters for linear models, KNN and SVM; tree models are scale-invariant.")

rare, outlier, transform, dedup, pca = (cfg.rare_min_frequency, cfg.outlier_method, cfg.transform,
                                        cfg.drop_duplicates, cfg.pca_components)
engineered = cfg.engineered
if advanced:
    c1, c2 = st.columns(2)
    with c1.container(border=True):
        st.markdown("**Cleaning**")
        dedup = st.toggle("Remove duplicate records", cfg.drop_duplicates,
                          help=f"{int(df.duplicated().sum()):,} exact duplicates in the current dataset.")
        rare = st.slider("Group rare categories below training frequency", 0.0, 0.10, float(cfg.rare_min_frequency), 0.005,
                         format="%.3f", help="0 disables grouping.")
        outlier = st.selectbox("Outlier handling", pp.OUTLIER_METHODS, index=pp.OUTLIER_METHODS.index(cfg.outlier_method),
                               help="Clips values to bounds learned on training data (IQR × 1.5, or 1st/99th percentile).")
    with c2.container(border=True):
        st.markdown("**Distributions and dimensionality**")
        transform = st.selectbox("Distribution transform", pp.TRANSFORMS, index=pp.TRANSFORMS.index(cfg.transform),
                                 help="Log: log1p with a training-derived shift. Box-Cox requires positive values; a shift is applied.")
        pca = st.number_input("PCA components (0 = off)", 0, 200, cfg.pca_components,
                              help="Applied after encoding and scaling. Reduces interpretability.")
    with st.container(border=True):
        st.markdown("**Feature engineering** — row-wise combinations of two numeric columns")
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        fe = st.data_editor(pd.DataFrame([e.__dict__ for e in cfg.engineered], columns=["name", "op", "left", "right"]),
                            num_rows="dynamic", hide_index=True, key="prep_fe",
                            column_config={"name": st.column_config.TextColumn("New feature", required=True, max_chars=60),
                                           "op": st.column_config.SelectboxColumn("Operation", options=pp.FEATURE_OPS, required=True),
                                           "left": st.column_config.SelectboxColumn("Left", options=num_cols, required=True),
                                           "right": st.column_config.SelectboxColumn("Right", options=num_cols, required=True)})
        engineered = [pp.EngineeredFeature(**r) for r in fe.dropna().to_dict("records")]
else:
    st.caption("Switch to Advanced mode for duplicate removal, rare-category grouping, outliers, transforms, PCA and feature engineering.")

new_cfg = pp.PrepConfig(
    exclude=edited.loc[~edited["include"], "column"].tolist(),
    rename={r.column: r.rename_to.strip() for r in edited.itertuples() if isinstance(r.rename_to, str) and r.rename_to.strip()},
    casts={r.column: r.cast_to for r in edited.itertuples() if r.cast_to != "auto"},
    drop_duplicates=dedup, engineered=engineered, numeric_imputer=num_imp, numeric_fill_value=float(fill),
    add_missing_indicators=indicators, categorical_imputer=cat_imp, rare_min_frequency=float(rare),
    outlier_method=outlier, encoder=encoder, max_onehot_categories=int(max_cat), scaler=scaler, transform=transform,
    pca_components=int(pca))

st.subheader("Preview")
c1, c2 = st.columns([1, 2])
with c1.container(border=True):
    st.markdown("**Pipeline steps**")
    st.markdown("\n".join(f"{i + 1}. {s}" for i, s in enumerate(new_cfg.describe())))
with c2:
    target = (project.get("CONFIG") or {}).get("target")
    feats = [c for c in df.columns if c not in new_cfg.exclude and c != target]
    try:
        prev = pp.preview_transformation(df, feats, new_cfg)
        st.caption(f"Fitted on a random 80% sample, applied to held-out rows → {prev.shape[1]} model input columns"
                   + (f" (target `{target}` excluded)" if target else ""))
        st.dataframe(prev.round(4), height=300)
    except Exception as exc:  # noqa: BLE001
        ui.show_error(exc, "Adjust the configuration (e.g. PCA components must not exceed the number of columns).")

with st.container(horizontal=True):
    if st.button("Save preparation", type="primary", icon=":material/save:"):
        st.session_state["prep_config"] = new_cfg
        st.session_state["prep_confirmed"] = True
        st.session_state["exp_config"] = None
        st.toast("Preprocessing configuration saved.", icon=":material/check:")
    st.page_link("app_pages/experiment_config.py", label="Continue to experiment configuration", icon=":material/arrow_forward:")

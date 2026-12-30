"""Data profiling and exploratory data analysis."""
import json

import streamlit as st

from components import state, ui
from evaluation import charts
from profiling.profiler import missingness_matrix, profile_dataset, profile_to_excel

ui.page_header("Data profiling", "Automatic profile of the dataset. Flags are prompts to investigate, not verdicts.")
project_cfg = (ui.require_project().get("CONFIG") or {})
df = ui.require_dataset()
meta = st.session_state["dataset_meta"]

cols = list(df.columns)
default_target = project_cfg.get("target") if project_cfg.get("target") in cols else None
target = st.selectbox("Target variable (optional)", [None] + cols, index=(cols.index(default_target) + 1) if default_target else 0,
                      format_func=lambda c: "— none —" if c is None else c,
                      help="Selecting the target enables target distribution, feature-vs-target views and leakage flags.")

# per-session memo (dataset content is never placed in a cross-session cache)
memo_key = (meta.get("dataset_id"), target, len(df))
if st.session_state.get("profile_key") != memo_key:
    with st.spinner("Profiling dataset..."):
        st.session_state["profile"] = profile_dataset(df, target)
        st.session_state["profile_key"] = memo_key
profile = st.session_state["profile"]
types = profile.column_types
num_cols = [c for c, t in types.items() if t == "numeric"]
cat_cols = [c for c, t in types.items() if t in ("categorical", "boolean")]

with st.container(horizontal=True):
    st.metric("Records", f"{profile.n_rows:,}", border=True)
    st.metric("Columns", profile.n_cols, border=True)
    st.metric("Duplicate records", f"{profile.duplicate_rows:,}", border=True)
    st.metric("Missing cells", f"{profile.missing_cells:,}", border=True)
    st.metric("Flags", len(profile.flags), border=True)

view = st.segmented_control("View", ["Issues", "Numeric", "Categorical", "Missing values", "Correlations",
                                     "Distributions", "Target analysis"], default="Issues", required=True)

if view == "Issues":
    if profile.flags:
        st.dataframe(profile.flags_df(), hide_index=True,
                     column_config={"severity": st.column_config.TextColumn("Severity", width="small")})
        st.caption("Potential identifiers and leakage candidates should usually be excluded in Data preparation, "
                   "but only you can confirm whether a variable is available at prediction time.")
    else:
        st.success("No issues flagged.")
    ui.explain("leakage", "iqr")

elif view == "Numeric":
    st.dataframe(profile.numeric, hide_index=True, column_config={
        "missing_pct": st.column_config.NumberColumn("Missing %", format="%.1f"),
        **{c: st.column_config.NumberColumn(format="%.3f") for c in ("mean", "median", "std", "skewness", "kurtosis")}})
    ui.explain("skewness", "kurtosis", "iqr")

elif view == "Categorical":
    st.dataframe(profile.categorical, hide_index=True,
                 column_config={"missing_pct": st.column_config.NumberColumn("Missing %", format="%.1f"),
                                "top_pct": st.column_config.NumberColumn("Top %", format="%.1f")})
    if cat_cols:
        col = st.selectbox("Category frequencies for", cat_cols)
        st.plotly_chart(charts.frequency_bar(df, col), alt=f"Category frequencies of {col}")

elif view == "Missing values":
    if df.isna().any().any():
        st.plotly_chart(charts.missing_bar(df), alt="Percentage of missing values per column")
        st.plotly_chart(charts.missing_heatmap(missingness_matrix(df)), alt="Missing value pattern on a row sample")
        st.caption("Heatmap uses a random sample of up to 500 rows. Vertical bands that line up across columns "
                   "indicate values missing together.")
    else:
        st.success("No missing values.")

elif view == "Correlations":
    if len(num_cols) >= 2:
        method = st.segmented_control("Method", ["pearson", "spearman"], default="spearman", required=True)
        st.plotly_chart(charts.correlation_heatmap(df, num_cols, method), alt="Correlation matrix of numeric variables")
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X", num_cols)
        y = c2.selectbox("Y", num_cols, index=1)
        color = c3.selectbox("Color", [None] + cat_cols, format_func=lambda c: "— none —" if c is None else c)
        st.plotly_chart(charts.scatter(df, x, y, color), alt=f"Scatter plot of {y} against {x}")
    else:
        st.info("At least two numeric variables are needed.")

elif view == "Distributions":
    if num_cols:
        c1, c2, c3 = st.columns(3)
        col = c1.selectbox("Variable", num_cols)
        kind = c2.segmented_control("Chart", ["Histogram", "Box", "Violin"], default="Histogram", required=True)
        by = c3.selectbox("Group by", [None] + cat_cols, format_func=lambda c: "— none —" if c is None else c)
        fig = {"Histogram": charts.histogram(df, col, by), "Box": charts.box(df, col, by), "Violin": charts.violin(df, col, by)}[kind]
        st.plotly_chart(fig, alt=f"{kind} of {col}")
    else:
        st.info("No numeric variables.")

elif view == "Target analysis":
    if target is None:
        st.info("Select a target variable above.")
    else:
        t_numeric = types[target] == "numeric" and df[target].nunique() > 15
        st.plotly_chart(charts.target_distribution(df, target, t_numeric), alt=f"Distribution of target {target}")
        if profile.target_summary is not None:
            st.dataframe(profile.target_summary, hide_index=True)
        feat = st.selectbox("Feature vs target", [c for c in cols if c != target and types[c] != "datetime"])
        st.plotly_chart(charts.feature_vs_target(df, feat, target, types[feat] == "numeric", t_numeric),
                        alt=f"Relationship between {feat} and {target}")
        st.caption("Associations shown here are descriptive and do not imply causation.")

st.divider()
with st.container(horizontal=True):
    st.download_button("Export profile (Excel)", profile_to_excel(profile), "data_profile.xlsx", icon=":material/download:")
    st.download_button("Export flags (JSON)", json.dumps(profile.flags, indent=2), "profile_flags.json",
                       mime="application/json", icon=":material/data_object:")
    st.page_link("app_pages/data_preparation.py", label="Continue to data preparation", icon=":material/arrow_forward:")

"""Batch predictions with registered model versions."""
import io

import pandas as pd
import streamlit as st

from components import state, ui
from data import loaders
from registry.service import STATUS_LABELS
from services import snowflake_conn as sf

ui.page_header("Batch predictions", "Score new data with a registered model — same preprocessing, calibration and threshold, no retraining.")
project = ui.require_project()
reg, batch = state.get_registry(), state.get_batch()
versions = [v for v in reg.list_versions(project["PROJECT_ID"]) if v["LIFECYCLE_STATUS"] != "RETIRED"]
if not versions:
    st.info("Register a model first.")
    st.page_link("app_pages/model_registry.py", label="Model registry", icon=":material/arrow_forward:")
    st.stop()
order = {"PRODUCTION": 0, "APPROVED": 1, "VALIDATED": 2, "PENDING_VALIDATION": 3, "DEVELOPMENT": 4}
versions.sort(key=lambda v: order.get(v["LIFECYCLE_STATUS"], 9))
labels = {v["VERSION_ID"]: f"{v['MODEL_NAME']} v{v['VERSION']} · {STATUS_LABELS[v['LIFECYCLE_STATUS']]}"
          + (" · champion" if v.get("IS_CHAMPION") else "") for v in versions}
vid = st.selectbox("Model version", list(labels), format_func=lambda k: labels[k])
v = reg.get_version(vid)
if v["LIFECYCLE_STATUS"] not in ("APPROVED", "PRODUCTION"):
    st.warning("This version is not approved for production. Use its scores for testing only.", icon=":material/gpp_maybe:")
pkg = reg.load_package(vid)
required = pkg.required_columns()

source = st.segmented_control("Input", ["Upload file", "Snowflake table"], default="Upload file", required=True)
df, input_ref = None, None
if source == "Upload file":
    file = st.file_uploader("CSV, Excel or Parquet", type=["csv", "xlsx", "xls", "parquet"])
    if file is not None:
        df, input_ref = loaders.read_uploaded_file(file.name, file.getvalue()), f"file:{file.name}"
else:
    try:
        sf.get_connection()
        c1, c2, c3 = st.columns(3)
        db = c1.selectbox("Database", loaders.list_databases(sf.run_query))
        sch = c2.selectbox("Schema", loaders.list_schemas(sf.run_query, db))
        tbl = c3.selectbox("Table or view", [r["name"] for r in loaders.list_relations(sf.run_query, db, sch)])
        limit = st.number_input("Maximum rows to score in the app", 1000, 1_000_000, 100_000, 1000)
        if v.get("SF_REGISTRY_REF"):
            st.caption("This version is in the Snowflake Model Registry: you can also score the full table inside Snowflake below.")
        if st.button("Load rows", icon=":material/download:"):
            sql, params = loaders.build_select_sql(loaders.SnowflakeSource(database=db, schema=sch, table=tbl,
                                                                           columns=[], sampling="none", sample_size=int(limit)))
            st.session_state["bp_df"] = sf.query_df(sql, params)
            st.session_state["bp_ref"] = f"{db}.{sch}.{tbl}"
        df, input_ref = st.session_state.get("bp_df"), st.session_state.get("bp_ref")
        if v.get("SF_REGISTRY_REF"):
            with st.expander("Score in Snowflake (warehouse-native, full table)", icon=":material/cloud:"):
                out_tbl = st.text_input("Output table in AUTOML_STUDIO_DEV.PREDICTIONS", f"{v['MODEL_NAME']}_{v['VERSION']}".upper().replace(".", "_").replace("-", "_"))
                if st.button("Run in Snowflake"):
                    from monitoring.service import safe_table_name
                    from registry.snowflake_registry import score_table_in_snowflake

                    with st.spinner("Scoring in the warehouse..."):
                        try:
                            n = score_table_in_snowflake(v["SF_REGISTRY_REF"], (db, sch, tbl), safe_table_name(out_tbl))
                            st.success(f"Wrote {n:,} rows to AUTOML_STUDIO_DEV.PREDICTIONS.{safe_table_name(out_tbl)}")
                        except Exception as exc:  # noqa: BLE001
                            ui.show_error(exc, "Check the source columns match the model input schema.")
    except sf.SnowflakeUnavailableError as exc:
        ui.show_error(exc, "Configure a Snowflake connection or upload a file.")

if df is None:
    st.caption(f"Required input columns: {', '.join(required)}")
    st.stop()

st.subheader("Map and validate columns")
mapping = {}
cols = st.columns(3)
for i, c in enumerate(required):
    match = next((x for x in df.columns if x == c), next((x for x in df.columns if x.lower() == c.lower()), None))
    opts = ["— missing —"] + list(df.columns)
    mapping[c] = cols[i % 3].selectbox(c, opts, index=opts.index(match) if match else 0, key=f"map_{vid}_{c}")
mapping = {k: (None if x == "— missing —" else x) for k, x in mapping.items()}
mapped = df.rename(columns={src: dst for dst, src in mapping.items() if src and src != dst})
check = pkg.validate_input(mapped)
if check["missing"]:
    st.error(f"Missing features: {', '.join(check['missing'])}", icon=":material/error:")
else:
    st.success("All required features are present.", icon=":material/check:")
for issue in check["type_issues"]:
    st.warning(issue, icon=":material/warning:")
high_null = {c: r for c, r in check["null_rates"].items() if r > 0.2}
if high_null:
    st.caption("High missing rates (imputed with training statistics): " + ", ".join(f"{c} {r:.0%}" for c, r in high_null.items()))

c1, c2 = st.columns(2)
threshold = float(v["THRESHOLD"])
if pkg.problem_type == "binary_classification":
    threshold = c1.number_input("Decision threshold", 0.0, 1.0, threshold, 0.01,
                                help=f"Registered threshold {v['THRESHOLD']:.2f}. Changing it is recorded with the prediction run.")
save = c2.text_input("Save to Snowflake table (optional)", "", placeholder="e.g. CHURN_SCORES_2026_12",
                     disabled=st.session_state.get("storage_backend") != "snowflake",
                     help="Written to AUTOML_STUDIO_DEV.PREDICTIONS (new table).")
if st.button("Generate predictions", type="primary", icon=":material/batch_prediction:", disabled=bool(check["missing"])):
    with st.spinner(f"Scoring {len(df):,} rows..."):
        try:
            st.session_state["bp_out"] = batch.score(vid, df, input_ref or "upload", threshold,
                                                     column_map={k: x for k, x in mapping.items() if x}, save_table=save or None)
        except Exception as exc:  # noqa: BLE001
            ui.show_error(exc, "Check column mapping and data types.")

out = st.session_state.get("bp_out")
if out is not None:
    preds = out["predictions"]
    with st.container(horizontal=True):
        st.metric("Rows scored", f"{out['summary']['n']:,}", border=True)
        if "positive_rate" in out["summary"]:
            st.metric("Predicted positive rate", f"{out['summary']['positive_rate']:.1%}", border=True)
        st.metric("Mean score", f"{out['summary']['score_mean']:.4f}", border=True)
        st.metric("Prediction run", out["run_id"], border=True)
    if out["output_ref"]:
        st.success(f"Saved to {out['output_ref']}")
    st.dataframe(preds.head(500), hide_index=True)
    with st.container(horizontal=True):
        st.download_button("Download CSV", preds.to_csv(index=False), f"predictions_{out['run_id']}.csv", mime="text/csv",
                           icon=":material/download:")
        if len(preds) <= 200_000:
            buf = io.BytesIO()
            preds.to_excel(buf, index=False, engine="openpyxl")
            st.download_button("Download Excel", buf.getvalue(), f"predictions_{out['run_id']}.xlsx", icon=":material/table_view:")
        else:
            st.caption("Excel download is offered up to 200,000 rows.")
st.divider()
history = batch.list_runs(vid)
if history:
    st.markdown("**Prediction runs for this version**")
    st.dataframe(pd.DataFrame(history)[["PREDICTION_RUN_ID", "CREATED_AT", "CREATED_BY", "INPUT_REF", "OUTPUT_REF", "N_ROWS", "THRESHOLD"]],
                 hide_index=True)

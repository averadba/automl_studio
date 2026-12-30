"""Data import: demo datasets, files, Snowflake tables/views and read-only SQL."""
import hashlib

import pandas as pd
import streamlit as st

from components import state, ui
from config.settings import DEFAULT_SAMPLE_ROWS, MAX_IN_MEMORY_ROWS, MAX_UPLOAD_MB, PREVIEW_ROWS, PROBLEM_LABELS
from data import loaders
from data.synthetic import DEMO_DATASETS, load_demo
from services import snowflake_conn as sf

ui.page_header("Data import", "Bring data into the project. Imported content is treated as untrusted input.")
ui.workflow_stepper("Import")
project = ui.require_project()
svc = state.get_service()


def finish_import(df: pd.DataFrame, name: str, source_type: str, source_ref: str, snapshot: dict) -> None:
    df = loaders.coerce_datetimes(loaders.sanitize_columns(df))
    with st.spinner("Saving dataset snapshot to the project..."):
        ds = svc.register_dataset(project["PROJECT_ID"], name, source_type, source_ref, df, snapshot)
    state.set_dataset(df, {"name": name, "n_rows": len(df), "dataset_id": ds["DATASET_ID"], "source_type": source_type,
                           **({"demo_key": source_ref} if source_type == "synthetic" else {})})
    st.session_state["prep_confirmed"] = False
    st.toast(f"Imported {len(df):,} rows.", icon=":material/check:")


source = st.segmented_control("Source", ["Demo dataset", "File upload", "Snowflake table or view", "Custom SQL"],
                              default="Demo dataset", required=True)

if source == "Demo dataset":
    with st.container(border=True):
        key = st.selectbox("Dataset", list(DEMO_DATASETS), format_func=lambda k: f"{DEMO_DATASETS[k].name} ({DEMO_DATASETS[k].domain})")
        d = DEMO_DATASETS[key]
        st.caption(f"{PROBLEM_LABELS[d.problem_type]} · target `{d.target}` · {d.description}")
        c1, c2 = st.columns(2)
        n = c1.number_input("Rows", 500, 500_000, 5000 if key != "credit_default" else 8000, step=500)
        seed = c2.number_input("Seed", 0, 10_000, 42)
        if st.button("Generate and import", type="primary", icon=":material/auto_awesome:"):
            finish_import(load_demo(key, int(n), int(seed)), d.name, "synthetic", key, {"rows": int(n), "seed": int(seed)})

elif source == "File upload":
    with st.container(border=True):
        file = st.file_uploader(f"CSV, Excel or Parquet (max {MAX_UPLOAD_MB} MB)", type=["csv", "xlsx", "xls", "parquet"])
        if file is not None:
            data = file.getvalue()
            sheet = None
            if file.name.lower().endswith((".xlsx", ".xls")):
                sheets = pd.ExcelFile(file).sheet_names
                sheet = st.selectbox("Sheet", sheets)
            if st.button("Import file", type="primary", icon=":material/upload:"):
                try:
                    df = loaders.read_uploaded_file(file.name, data, sheet)
                    finish_import(df, file.name, "file", file.name, {"sha256": hashlib.sha256(data).hexdigest(),
                                                                     "bytes": len(data), "sheet": sheet})
                except Exception as exc:  # noqa: BLE001
                    ui.show_error(exc, "Check the file format and encoding, or load large files into Snowflake.")

else:
    try:
        sf.get_connection()
    except sf.SnowflakeUnavailableError as exc:
        ui.show_error(exc, "Configure a Snowflake connection in .streamlit/secrets.toml or ~/.snowflake/connections.toml.")
        st.stop()

    @st.cache_data(ttl=300, show_spinner=False)
    def _dbs():
        return loaders.list_databases(sf.run_query)

    @st.cache_data(ttl=300, show_spinner=False)
    def _schemas(db):
        return loaders.list_schemas(sf.run_query, db)

    @st.cache_data(ttl=300, show_spinner=False)
    def _relations(db, schema):
        return loaders.list_relations(sf.run_query, db, schema)

    @st.cache_data(ttl=300, show_spinner=False)
    def _columns(db, schema, table):
        return loaders.list_columns(sf.run_query, db, schema, table)

    src = loaders.SnowflakeSource()
    columns_meta = []
    with st.container(border=True):
        if source == "Snowflake table or view":
            c1, c2, c3 = st.columns(3)
            src.database = c1.selectbox("Database", _dbs())
            src.schema = c2.selectbox("Schema", _schemas(src.database) if src.database else [])
            rels = _relations(src.database, src.schema) if src.schema else []
            rel_names = {r["name"]: r for r in rels}
            src.table = c3.selectbox("Table or view", list(rel_names),
                                     format_func=lambda n: f"{n} ({rel_names[n]['type'].lower()})")
            if src.table:
                r = rel_names[src.table]
                if r["rows"] is not None:
                    st.caption(f"Estimated {int(r['rows']):,} rows · {(r['bytes'] or 0) / 1e6:,.1f} MB (from metadata)")
                columns_meta = _columns(src.database, src.schema, src.table)
                names = [c["name"] for c in columns_meta]
                src.columns = st.multiselect("Columns to include (empty = all)", names)
        else:
            src.query = st.text_area("Read-only SQL query", height=150, placeholder="SELECT ... FROM db.schema.table WHERE ...",
                                     help="Single SELECT/WITH statement. Data-modifying statements are rejected.")
            try:
                if src.query:
                    loaders.validate_readonly_query(src.query)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()

        names = [c["name"] for c in columns_meta]
        if names:
            with st.expander("Filters", icon=":material/filter_alt:"):
                filters = st.data_editor(pd.DataFrame({"column": pd.Series(dtype=str), "op": pd.Series(dtype=str),
                                                       "value": pd.Series(dtype=str)}), num_rows="dynamic",
                                         column_config={"column": st.column_config.SelectboxColumn(options=names, required=True),
                                                        "op": st.column_config.SelectboxColumn(options=list(loaders.FILTER_OPS), required=True)},
                                         key="sf_filters", hide_index=True)
                src.filters = [r for r in filters.dropna(subset=["column", "op"]).to_dict("records")]
        c1, c2, c3 = st.columns(3)
        src.sampling = c1.selectbox("Sampling", loaders.SAMPLING_METHODS, index=1,
                                    help="Random: uniform sample. Stratified: preserves the distribution of a column. "
                                         "Temporal: most recent rows by a date column.")
        src.sample_size = int(c2.number_input("Sample size (rows)", 1000, MAX_IN_MEMORY_ROWS, DEFAULT_SAMPLE_ROWS, step=1000))
        src.seed = int(c3.number_input("Seed", 0, 10_000, 42))
        if src.sampling == "stratified":
            src.stratify_col = st.selectbox("Stratify by", names) if names else st.text_input("Stratify by column")
        if src.sampling == "temporal":
            src.time_col = st.selectbox("Date column", names) if names else st.text_input("Date column")

        with st.container(horizontal=True):
            do_preview = st.button("Preview", icon=":material/visibility:")
            do_import = st.button("Import sample", type="primary", icon=":material/download:")
        try:
            if do_preview:
                sql, params = loaders.build_preview_sql(src)
                csql, cparams = loaders.build_count_sql(src)
                with st.spinner("Querying Snowflake..."):
                    total = sf.run_query(csql, cparams)[0][0]
                    st.caption(f"{total:,} rows match the filters. Showing up to {PREVIEW_ROWS}.")
                    st.dataframe(sf.query_df(sql, params), hide_index=True)
            if do_import:
                sql, params = loaders.build_select_sql(src)
                with st.spinner("Sampling in Snowflake and downloading..."):
                    df = sf.query_df(sql, params)
                snapshot = {"sampling": src.sampling, "sample_size": src.sample_size, "seed": src.seed,
                            "filters": src.filters, "columns": src.columns,
                            "query_sha256": hashlib.sha256((src.query or "").encode()).hexdigest() if src.query else None}
                finish_import(df, src.table or "custom_query", "query" if src.query else "table", src.ref(), snapshot)
        except Exception as exc:  # noqa: BLE001
            ui.show_error(exc, "Check object privileges, column names and filter values.")

df = state.dataset()
if df is None:
    st.stop()

st.divider()
meta = st.session_state["dataset_meta"]
st.subheader(f"Current dataset: {meta['name']}")
with st.container(horizontal=True):
    st.metric("Records", f"{len(df):,}", border=True)
    st.metric("Columns", df.shape[1], border=True)
    st.metric("In-memory size", f"{df.memory_usage(deep=True).sum() / 1e6:,.1f} MB", border=True)
    st.metric("Missing cells", f"{int(df.isna().sum().sum()):,}", border=True)
schema_df = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values,
                          "missing": df.isna().sum().values, "unique": df.nunique().values})
c1, c2 = st.columns([1, 2])
c1.dataframe(schema_df, hide_index=True, height=360)
c2.dataframe(df.head(PREVIEW_ROWS), height=360)
st.page_link("app_pages/data_profiling.py", label="Continue to data profiling", icon=":material/arrow_forward:")

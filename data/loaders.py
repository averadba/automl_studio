"""Data import from files and Snowflake with bounded, push-down sampling."""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from config.settings import MAX_IN_MEMORY_ROWS, MAX_UPLOAD_MB, PREVIEW_ROWS
from utils.identifiers import fqn, quote_ident, validate_readonly_query

SAMPLING_METHODS = ["none", "random", "stratified", "temporal"]
FILTER_OPS = {"=": "=", "!=": "!=", ">": ">", ">=": ">=", "<": "<", "<=": "<=",
              "is null": "IS NULL", "is not null": "IS NOT NULL", "like": "LIKE"}


@dataclass
class SnowflakeSource:
    """Description of a Snowflake table/view or custom read-only query."""

    database: Optional[str] = None
    schema: Optional[str] = None
    table: Optional[str] = None
    query: Optional[str] = None
    columns: List[str] = field(default_factory=list)
    filters: List[Dict[str, Any]] = field(default_factory=list)  # {"column","op","value"}
    sampling: str = "none"
    sample_size: int = 100_000
    stratify_col: Optional[str] = None
    time_col: Optional[str] = None
    seed: int = 42

    def ref(self) -> str:
        return f"{self.database}.{self.schema}.{self.table}" if self.table else "custom_query"


def read_uploaded_file(name: str, data: bytes, sheet: Optional[str] = None) -> pd.DataFrame:
    """Parse an uploaded CSV, Excel or Parquet file."""
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File exceeds the {MAX_UPLOAD_MB} MB upload limit; load it into Snowflake instead.")
    lower = name.lower()
    buf = io.BytesIO(data)
    if lower.endswith(".csv"):
        df = pd.read_csv(buf, low_memory=False)
    elif lower.endswith((".xlsx", ".xls")):
        df = pd.read_excel(buf, sheet_name=sheet or 0)
    elif lower.endswith(".parquet"):
        df = pd.read_parquet(buf)
    else:
        raise ValueError("Unsupported file type. Use CSV, Excel or Parquet.")
    if len(df) > MAX_IN_MEMORY_ROWS:
        raise ValueError(f"File has {len(df):,} rows; the in-memory limit is {MAX_IN_MEMORY_ROWS:,}.")
    return sanitize_columns(df)


def sanitize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Treat column names as untrusted: coerce to unique, printable strings."""
    seen: Dict[str, int] = {}
    cols = []
    for c in df.columns:
        name = "".join(ch for ch in str(c).strip() if ch.isprintable())[:120] or "column"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    df.columns = cols
    return df


def coerce_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Parse object columns that look like dates (checked on a sample)."""
    for col in df.select_dtypes(include="object").columns:
        sample = df[col].dropna().astype(str).head(200)
        if sample.empty or not sample.str.match(r"^\d{4}-\d{2}-\d{2}").mean() > 0.9:
            continue
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().sum() >= 0.9 * df[col].notna().sum():
            df[col] = parsed
    return df


# ---- Snowflake source SQL --------------------------------------------------------

def _base_relation(src: SnowflakeSource) -> str:
    if src.query:
        return f"({validate_readonly_query(src.query)})"
    if not (src.database and src.schema and src.table):
        raise ValueError("Select a database, schema and table or view.")
    return fqn(src.database, src.schema, src.table)


def _where(src: SnowflakeSource) -> tuple[str, Dict[str, Any]]:
    clauses, params = [], {}
    for i, f in enumerate(src.filters):
        op = FILTER_OPS.get(str(f.get("op", "")).lower())
        if op is None:
            raise ValueError(f"Unsupported filter operator {f.get('op')!r}")
        col = quote_ident(f["column"])
        if op in ("IS NULL", "IS NOT NULL"):
            clauses.append(f"{col} {op}")
        else:
            clauses.append(f"{col} {op} %(f{i})s")
            params[f"f{i}"] = f.get("value")
    return (" WHERE " + " AND ".join(clauses)) if clauses else "", params


def build_count_sql(src: SnowflakeSource) -> tuple[str, Dict[str, Any]]:
    where, params = _where(src)
    return f"SELECT COUNT(*) AS N FROM {_base_relation(src)} AS src{where}", params


def build_select_sql(src: SnowflakeSource, limit: Optional[int] = None) -> tuple[str, Dict[str, Any]]:
    """Build a bounded SELECT with push-down filters and sampling."""
    cols = ", ".join(quote_ident(c) for c in src.columns) if src.columns else "*"
    where, params = _where(src)
    rel = f"{_base_relation(src)} AS src"
    n = int(min(limit or src.sample_size, MAX_IN_MEMORY_ROWS))
    params["n"] = n
    params["seed"] = int(src.seed)
    if src.sampling == "random":
        sql = f"SELECT {cols} FROM {rel}{where} ORDER BY HASH(RANDOM(%(seed)s)) LIMIT %(n)s"
    elif src.sampling == "stratified":
        if not src.stratify_col:
            raise ValueError("Stratified sampling requires a stratification column.")
        s = quote_ident(src.stratify_col)
        # proportional allocation: keep rows whose within-stratum random rank is below n * stratum share
        outer = "* EXCLUDE (_rn, _cnt, _tot)" if cols == "*" else cols
        sql = (f"SELECT {outer} FROM (SELECT src.*, ROW_NUMBER() OVER (PARTITION BY {s} ORDER BY RANDOM(%(seed)s)) AS _rn, "
               f"COUNT(*) OVER (PARTITION BY {s}) AS _cnt, COUNT(*) OVER () AS _tot FROM {rel}{where}) "
               f"WHERE _rn <= CEIL(%(n)s * _cnt / _tot)")
    elif src.sampling == "temporal":
        if not src.time_col:
            raise ValueError("Temporal sampling requires a date/time column.")
        sql = f"SELECT {cols} FROM {rel}{where} ORDER BY {quote_ident(src.time_col)} DESC LIMIT %(n)s"
    else:
        sql = f"SELECT {cols} FROM {rel}{where} LIMIT %(n)s"
    return sql, params


def build_preview_sql(src: SnowflakeSource) -> tuple[str, Dict[str, Any]]:
    preview = SnowflakeSource(**{**src.__dict__, "sampling": "none"})
    return build_select_sql(preview, limit=PREVIEW_ROWS)


def list_databases(run) -> List[str]:
    return [r[1] for r in run("SHOW DATABASES")]


def list_schemas(run, database: str) -> List[str]:
    return [r[1] for r in run(f"SHOW SCHEMAS IN DATABASE {quote_ident(database)}")]


def list_relations(run, database: str, schema: str) -> List[Dict[str, Any]]:
    rows = run(
        f"SELECT TABLE_NAME, TABLE_TYPE, ROW_COUNT, BYTES FROM {quote_ident(database)}.INFORMATION_SCHEMA.TABLES "
        "WHERE TABLE_SCHEMA = %(s)s ORDER BY TABLE_NAME", {"s": schema})
    return [{"name": r[0], "type": r[1], "rows": r[2], "bytes": r[3]} for r in rows]


def list_columns(run, database: str, schema: str, table: str) -> List[Dict[str, str]]:
    rows = run(
        f"SELECT COLUMN_NAME, DATA_TYPE FROM {quote_ident(database)}.INFORMATION_SCHEMA.COLUMNS "
        "WHERE TABLE_SCHEMA = %(s)s AND TABLE_NAME = %(t)s ORDER BY ORDINAL_POSITION", {"s": schema, "t": table})
    return [{"name": r[0], "type": r[1]} for r in rows]

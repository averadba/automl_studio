"""Metadata persistence with interchangeable Snowflake and local SQLite backends.

Both backends expose the same small table-oriented API so the service layer
does not depend on where metadata lives. JSON columns map to VARIANT/ARRAY in
Snowflake and TEXT in SQLite. All values are bound parameters; table and column
names come only from the static ``TABLES`` definition below.
"""
from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import threading
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config.settings import LOCAL_STORE_DIR, SF_DATABASE, SF_SCHEMA, SF_STAGE
from utils.logging_utils import get_logger

log = get_logger("storage")

# table -> (columns, json columns). Mirrors sql/01_setup.sql.
TABLES: Dict[str, tuple] = {
    "PROJECTS": (["PROJECT_ID", "NAME", "DESCRIPTION", "OWNER", "MEMBERS", "STATUS", "CONFIG",
                  "CREATED_AT", "UPDATED_AT"], {"MEMBERS", "CONFIG"}),
    "DATASETS": (["DATASET_ID", "PROJECT_ID", "NAME", "SOURCE_TYPE", "SOURCE_REF", "N_ROWS", "N_COLS",
                  "SCHEMA_INFO", "SNAPSHOT_INFO", "CREATED_BY", "CREATED_AT"], {"SCHEMA_INFO", "SNAPSHOT_INFO"}),
    "EXPERIMENTS": (["EXPERIMENT_ID", "PROJECT_ID", "NAME", "CREATED_BY", "STATUS", "PROBLEM_TYPE", "TARGET",
                     "CONFIG", "ENVIRONMENT", "DATASET_ID", "ARTIFACT_URI", "BEST_RUN_ID", "STARTED_AT",
                     "FINISHED_AT"], {"CONFIG", "ENVIRONMENT"}),
    "EXPERIMENT_RUNS": (["RUN_ID", "EXPERIMENT_ID", "ALGORITHM", "STATUS", "ERROR_MESSAGE", "TRAIN_SECONDS",
                         "INFERENCE_SECONDS", "CREATED_AT"], set()),
    "MODEL_METRICS": (["RUN_ID", "PARTITION", "METRIC", "VALUE"], set()),
    "MODEL_PARAMETERS": (["RUN_ID", "PARAM", "VALUE"], set()),
    "MODEL_FEATURES": (["RUN_ID", "FEATURE", "FEATURE_TYPE", "ROLE"], set()),
    "AUDIT_LOGS": (["EVENT_ID", "USER_NAME", "ACTION", "OBJECT_TYPE", "OBJECT_ID", "DETAILS", "CREATED_AT"],
                   {"DETAILS"}),
    "USER_SETTINGS": (["USER_NAME", "SETTINGS", "UPDATED_AT"], {"SETTINGS"}),
    "MODEL_VERSIONS": (["VERSION_ID", "MODEL_NAME", "VERSION", "RUN_ID", "EXPERIMENT_ID", "PROJECT_ID",
                        "LIFECYCLE_STATUS", "THRESHOLD", "CALIBRATION", "METADATA", "ARTIFACT_URI", "IS_CHAMPION",
                        "SF_REGISTRY_REF", "DESCRIPTION", "TAGS", "HISTORY", "REGISTERED_BY", "APPROVED_BY",
                        "CREATED_AT", "UPDATED_AT"], {"METADATA", "TAGS", "HISTORY"}),
    "MODEL_VALIDATIONS": (["VALIDATION_ID", "VERSION_ID", "PROJECT_ID", "RUN_ID", "VALIDATOR", "CHECKLIST",
                           "FINDINGS", "STATUS", "NOTES", "CREATED_AT", "UPDATED_AT"], {"CHECKLIST", "FINDINGS"}),
    "PREDICTION_RUNS": (["PREDICTION_RUN_ID", "PROJECT_ID", "VERSION_ID", "MODEL_NAME", "VERSION", "INPUT_REF",
                         "OUTPUT_REF", "N_ROWS", "THRESHOLD", "ARTIFACT_URI", "SUMMARY", "CREATED_BY", "CREATED_AT"],
                        {"SUMMARY"}),
    "MONITORING_RESULTS": (["MONITOR_ID", "PROJECT_ID", "VERSION_ID", "PREDICTION_RUN_ID", "MODEL_NAME", "VERSION",
                            "PERIOD", "CATEGORY", "METRIC", "FEATURE", "VALUE", "SEVERITY", "DETAILS", "CREATED_AT"],
                           {"DETAILS"}),
}


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _check(table: str, cols) -> None:
    if table not in TABLES:
        raise ValueError(f"Unknown table {table}")
    unknown = set(cols) - set(TABLES[table][0])
    if unknown:
        raise ValueError(f"Unknown columns for {table}: {unknown}")


class MetadataStore(ABC):
    """Backend-neutral persistence interface."""

    backend: str = "abstract"

    @abstractmethod
    def insert_many(self, table: str, rows: List[Dict[str, Any]]) -> None: ...

    @abstractmethod
    def update(self, table: str, key_col: str, key: Any, changes: Dict[str, Any]) -> None: ...

    @abstractmethod
    def select(self, table: str, where: Optional[Dict[str, Any]] = None,
               order_by: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def select_in(self, table: str, column: str, values: List[Any]) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def put_artifact(self, key: str, data: bytes) -> str: ...

    @abstractmethod
    def get_artifact(self, uri: str) -> bytes: ...

    def insert(self, table: str, row: Dict[str, Any]) -> None:
        self.insert_many(table, [row])

    def upsert(self, table: str, key_col: str, row: Dict[str, Any]) -> None:
        if self.select(table, {key_col: row[key_col]}, limit=1):
            self.update(table, key_col, row[key_col], {k: v for k, v in row.items() if k != key_col})
        else:
            self.insert(table, row)


class SQLiteStore(MetadataStore):
    """Local single-file backend used when Snowflake is not configured."""

    backend = "local"

    def __init__(self, root: Path = LOCAL_STORE_DIR) -> None:
        self.root = Path(root)
        self.artifact_dir = self.root / "artifacts"
        self.artifact_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.root / "metadata.db", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            for table, (cols, _) in TABLES.items():
                self._conn.execute(f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(cols)})")
                existing = {r[1] for r in self._conn.execute(f"PRAGMA table_info({table})")}
                for c in cols:
                    if c not in existing:  # additive migration for stores created by earlier versions
                        self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {c}")
            self._conn.commit()

    def _encode(self, table: str, row: Dict[str, Any]) -> Dict[str, Any]:
        json_cols = TABLES[table][1]
        return {k: (json.dumps(v, default=str) if k in json_cols and v is not None else v) for k, v in row.items()}

    def _decode(self, table: str, row: sqlite3.Row) -> Dict[str, Any]:
        json_cols = TABLES[table][1]
        out = dict(row)
        for k in json_cols:
            if out.get(k) is not None:
                out[k] = json.loads(out[k])
        return out

    def insert_many(self, table, rows):
        if not rows:
            return
        cols = list(rows[0].keys())
        _check(table, cols)
        sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
        with self._lock:
            self._conn.executemany(sql, [[self._encode(table, r)[c] for c in cols] for r in rows])
            self._conn.commit()

    def update(self, table, key_col, key, changes):
        _check(table, list(changes) + [key_col])
        enc = self._encode(table, changes)
        sets = ", ".join(f"{c} = ?" for c in enc)
        with self._lock:
            self._conn.execute(f"UPDATE {table} SET {sets} WHERE {key_col} = ?", [*enc.values(), key])
            self._conn.commit()

    def select(self, table, where=None, order_by=None, limit=None):
        where = where or {}
        _check(table, list(where) + ([order_by.split()[0]] if order_by else []))
        sql = f"SELECT * FROM {table}"
        if where:
            sql += " WHERE " + " AND ".join(f"{c} = ?" for c in where)
        if order_by:
            sql += f" ORDER BY {order_by}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._lock:
            rows = self._conn.execute(sql, list(where.values())).fetchall()
        return [self._decode(table, r) for r in rows]

    def select_in(self, table, column, values):
        _check(table, [column])
        if not values:
            return []
        sql = f"SELECT * FROM {table} WHERE {column} IN ({', '.join('?' for _ in values)})"
        with self._lock:
            rows = self._conn.execute(sql, list(values)).fetchall()
        return [self._decode(table, r) for r in rows]

    def put_artifact(self, key, data):
        path = self.artifact_dir / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return f"local://{key}"

    def get_artifact(self, uri):
        key = uri.removeprefix("local://")
        path = (self.artifact_dir / key).resolve()
        if self.artifact_dir.resolve() not in path.parents:
            raise ValueError("Artifact path escapes the artifact directory.")
        return path.read_bytes()


class SnowflakeStore(MetadataStore):
    """Snowflake backend storing metadata in AUTOML_STUDIO_DEV.APP and artifacts on a stage."""

    backend = "snowflake"

    def __init__(self, database: str = SF_DATABASE, schema: str = SF_SCHEMA) -> None:
        from services.snowflake_conn import get_connection

        self._get_conn = get_connection
        self.prefix = f"{database}.{schema}"
        self.stage = f"@{self.prefix}.{SF_STAGE}"
        self.select("PROJECTS", limit=1)  # fail fast if the schema is not installed

    def _exec(self, sql: str, params=None, many: bool = False):
        with self._get_conn().cursor() as cur:
            if many:
                cur.executemany(sql, params)
                return []
            cur.execute(sql, params)
            if cur.description is None:
                return []
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    def insert_many(self, table, rows):
        if not rows:
            return
        cols = list(rows[0].keys())
        _check(table, cols)
        json_cols = TABLES[table][1]
        exprs = [f"PARSE_JSON(%({c})s)" if c in json_cols else f"%({c})s" for c in cols]
        sql = f"INSERT INTO {self.prefix}.{table} ({', '.join(cols)}) SELECT {', '.join(exprs)}"
        payload = [{c: (json.dumps(r[c], default=str) if c in json_cols and r[c] is not None else r[c])
                    for c in cols} for r in rows]
        if any(c in json_cols for c in cols):
            for p in payload:  # INSERT ... SELECT does not support executemany batching
                self._exec(sql, p)
        else:
            vals = ", ".join(f"%({c})s" for c in cols)
            self._exec(f"INSERT INTO {self.prefix}.{table} ({', '.join(cols)}) VALUES ({vals})", payload, many=True)

    def update(self, table, key_col, key, changes):
        _check(table, list(changes) + [key_col])
        json_cols = TABLES[table][1]
        sets = ", ".join(f"{c} = PARSE_JSON(%({c})s)" if c in json_cols else f"{c} = %({c})s" for c in changes)
        params = {c: (json.dumps(v, default=str) if c in json_cols and v is not None else v)
                  for c, v in changes.items()}
        params["__key"] = key
        self._exec(f"UPDATE {self.prefix}.{table} SET {sets} WHERE {key_col} = %(__key)s", params)

    def _decode(self, table, row):
        for k in TABLES[table][1]:
            if isinstance(row.get(k), str):
                row[k] = json.loads(row[k])
        for k, v in row.items():
            if isinstance(v, datetime):
                row[k] = v.strftime("%Y-%m-%d %H:%M:%S")
        return row

    def select(self, table, where=None, order_by=None, limit=None):
        where = where or {}
        _check(table, list(where) + ([order_by.split()[0]] if order_by else []))
        sql = f"SELECT * FROM {self.prefix}.{table}"
        if where:
            sql += " WHERE " + " AND ".join(f"{c} = %({c})s" for c in where)
        if order_by:
            sql += f" ORDER BY {order_by}"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [self._decode(table, r) for r in self._exec(sql, where)]

    def select_in(self, table, column, values):
        _check(table, [column])
        if not values:
            return []
        params = {f"v{i}": v for i, v in enumerate(values)}
        sql = f"SELECT * FROM {self.prefix}.{table} WHERE {column} IN ({', '.join(f'%({k})s' for k in params)})"
        return [self._decode(table, r) for r in self._exec(sql, params)]

    def put_artifact(self, key, data):
        if not all(c.isalnum() or c in "_-./" for c in key):
            raise ValueError("Invalid artifact key.")
        folder, name = key.rsplit("/", 1) if "/" in key else ("", key)
        target = f"{self.stage}/{folder}" if folder else self.stage
        with self._get_conn().cursor() as cur:
            cur.execute(f"PUT 'file:///tmp/{name}' '{target}' AUTO_COMPRESS=FALSE OVERWRITE=TRUE",
                        file_stream=io.BytesIO(data))
        return f"{self.stage}/{key}"

    def get_artifact(self, uri):
        if not uri.startswith(self.stage + "/") or "'" in uri:
            raise ValueError("Artifact URI is outside the application stage.")
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp).as_posix()
            with self._get_conn().cursor() as cur:
                cur.execute(f"GET '{uri}' 'file://{local}/'")
            files = list(Path(tmp).iterdir())
            if not files:
                raise FileNotFoundError(uri)
            return files[0].read_bytes()

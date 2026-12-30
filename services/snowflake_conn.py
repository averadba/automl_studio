"""Snowflake connection management.

Credential resolution order (no credentials are ever hard-coded):
1. ``st.secrets["connections"]["snowflake"]`` (Streamlit Community Cloud / local secrets.toml)
2. Named connection from ``AUTOML_SF_CONNECTION`` env var or the default connection in
   ``~/.snowflake/connections.toml`` / ``config.toml`` (local development).
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from utils.logging_utils import get_logger

log = get_logger("snowflake")


class SnowflakeUnavailableError(RuntimeError):
    """Raised when no Snowflake connection can be established."""


def _secrets_params() -> Optional[Dict[str, Any]]:
    try:
        conns = st.secrets.get("connections", {})
        if "snowflake" in conns:
            return dict(conns["snowflake"])
    except Exception:  # noqa: BLE001 - no secrets file present
        return None
    return None


def connector_available() -> bool:
    try:
        import snowflake.connector  # noqa: F401
    except ImportError:
        return False
    return True


def _connect():
    import snowflake.connector

    params = _secrets_params()
    if params:
        log.info("Connecting to Snowflake using st.secrets")
        return snowflake.connector.connect(**params, client_session_keep_alive=True)
    name = os.environ.get("AUTOML_SF_CONNECTION")
    log.info("Connecting to Snowflake using local connection config (%s)", name or "default")
    # passing any other keyword disables the connector's default-connection lookup
    return snowflake.connector.connect(connection_name=name) if name else snowflake.connector.connect()


@st.cache_resource(show_spinner="Connecting to Snowflake...")
def _cached_connection():
    conn = _connect()
    warehouse = os.environ.get("AUTOML_SF_WAREHOUSE")
    with conn.cursor() as cur:
        if warehouse and cur.execute("SELECT CURRENT_WAREHOUSE()").fetchone()[0] is None:
            from utils.identifiers import quote_ident

            cur.execute(f"USE WAREHOUSE {quote_ident(warehouse)}")
    return conn


def get_connection():
    """Return a live connection, reconnecting if the cached one was closed."""
    if not connector_available():
        raise SnowflakeUnavailableError("snowflake-connector-python is not installed.")
    try:
        conn = _cached_connection()
        if conn.is_closed():
            _cached_connection.clear()
            conn = _cached_connection()
        return conn
    except SnowflakeUnavailableError:
        raise
    except Exception as exc:  # noqa: BLE001
        _cached_connection.clear()
        raise SnowflakeUnavailableError(f"Could not connect to Snowflake: {exc}") from exc


def run_query(sql: str, params: Optional[Any] = None) -> List[tuple]:
    """Execute a statement with bind parameters and return all rows."""
    with get_connection().cursor() as cur:
        cur.execute(sql, params)
        try:
            return cur.fetchall()
        except Exception:  # noqa: BLE001 - statements without result sets
            return []


def query_df(sql: str, params: Optional[Any] = None) -> pd.DataFrame:
    """Execute a SELECT and return a pandas DataFrame (caller bounds the size)."""
    with get_connection().cursor() as cur:
        cur.execute(sql, params)
        try:
            return cur.fetch_pandas_all()
        except Exception:  # noqa: BLE001 - fall back when arrow fetch is unsupported
            cols = [c[0] for c in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)


def current_snowflake_user() -> Optional[str]:
    try:
        return run_query("SELECT CURRENT_USER()")[0][0]
    except Exception:  # noqa: BLE001
        return None

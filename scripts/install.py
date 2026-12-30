"""Installer: applies sql/01_setup.sql with the configured Snowflake connection.

Usage:  python -m scripts.install   (uses st.secrets or ~/.snowflake connection config)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def split_statements(sql: str) -> list[str]:
    sql = re.sub(r"--[^\n]*", "", sql)
    return [s.strip() for s in sql.split(";") if s.strip()]


def run_install(connection=None) -> int:
    from services.snowflake_conn import get_connection

    conn = connection or get_connection()
    statements = [s for f in sorted((ROOT / "sql").glob("*.sql")) for s in split_statements(f.read_text())]
    with conn.cursor() as cur:
        for stmt in statements:
            cur.execute(stmt)
    return len(statements)


if __name__ == "__main__":
    import snowflake.connector

    conn = snowflake.connector.connect()  # default connection from ~/.snowflake config
    print(f"Executed {run_install(conn)} statements.")

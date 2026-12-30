"""Validation helpers for Snowflake identifiers and user-supplied SQL.

Identifiers interpolated into SQL always go through :func:`quote_ident`;
values are always passed as bind parameters.
"""
from __future__ import annotations

import re
import uuid

_FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|merge|create|alter|drop|truncate|grant|revoke|copy|put|get|"
    r"call|execute|use|undrop|comment|remove|rm|set|unset|begin|commit|rollback)\b",
    re.IGNORECASE,
)


class InvalidIdentifierError(ValueError):
    """Raised when a user-provided identifier fails validation."""


def new_id(prefix: str = "") -> str:
    """Return a short random identifier, optionally prefixed."""
    return f"{prefix}{uuid.uuid4().hex[:12]}"


def quote_ident(name: str) -> str:
    """Quote an identifier safely (doubles embedded quotes, rejects control chars)."""
    if not name or len(name) > 255 or any(ord(c) < 32 for c in name):
        raise InvalidIdentifierError(f"Invalid identifier: {name!r}")
    return '"' + name.replace('"', '""') + '"'


def fqn(*parts: str) -> str:
    """Build a fully qualified, quoted name from parts."""
    return ".".join(quote_ident(p) for p in parts)


def _strip_sql_comments_and_strings(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"'(?:[^']|'')*'", "''", sql)
    sql = re.sub(r'"(?:[^"]|"")*"', '""', sql)
    return sql


def validate_readonly_query(sql: str) -> str:
    """Validate that a custom query is a single read-only SELECT/WITH statement.

    Defence in depth only: the connecting role should also be read-only on
    source data. Returns the cleaned query without a trailing semicolon.
    """
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise ValueError("Query is empty.")
    body = _strip_sql_comments_and_strings(cleaned)
    if ";" in body:
        raise ValueError("Only a single statement is allowed.")
    if not re.match(r"^\s*(select|with)\b", body, re.IGNORECASE):
        raise ValueError("Only SELECT or WITH queries are allowed.")
    match = _FORBIDDEN_SQL.search(body)
    if match:
        raise ValueError(f"Keyword '{match.group(0).upper()}' is not allowed in read-only queries.")
    return cleaned

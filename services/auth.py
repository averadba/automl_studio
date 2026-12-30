"""Identity and project-level authorization.

Identity resolution:
* ``st.user`` when Streamlit authentication (``st.login``) is configured — required
  for multi-user deployments such as Streamlit Community Cloud.
* ``AUTOML_USER`` environment variable or the Snowflake ``CURRENT_USER()`` locally.

Authorization model (Phase 1): a project is readable by its owner and listed
members, and writable only by its owner. All service-layer reads go through
:func:`can_read` / :func:`require_read`.
"""
from __future__ import annotations

import getpass
import os
from typing import Any, Dict, Optional

import streamlit as st


class AccessDeniedError(PermissionError):
    """Raised when the current user may not access a project."""


def _streamlit_user() -> Optional[str]:
    try:
        if getattr(st.user, "is_logged_in", False):
            return st.user.get("email") or st.user.get("name")
    except Exception:  # noqa: BLE001 - auth not configured
        return None
    return None


def current_user() -> str:
    """Return the identity used for ownership and audit logging (cached per session)."""
    if "auth_user" in st.session_state:
        return st.session_state["auth_user"]
    user = _streamlit_user() or os.environ.get("AUTOML_USER")
    if not user:
        from services.snowflake_conn import current_snowflake_user

        user = current_snowflake_user() if st.session_state.get("storage_backend") == "snowflake" else None
    user = (user or getpass.getuser() or "local_user").upper()
    st.session_state["auth_user"] = user
    return user


def can_read(project: Dict[str, Any], user: str) -> bool:
    members = [m.upper() for m in (project.get("MEMBERS") or [])]
    return project.get("OWNER", "").upper() == user.upper() or user.upper() in members


def can_write(project: Dict[str, Any], user: str) -> bool:
    return project.get("OWNER", "").upper() == user.upper()


def require_read(project: Optional[Dict[str, Any]], user: str) -> Dict[str, Any]:
    if project is None or not can_read(project, user):
        raise AccessDeniedError("Project not found or you do not have access to it.")
    return project


def require_write(project: Optional[Dict[str, Any]], user: str) -> Dict[str, Any]:
    project = require_read(project, user)
    if not can_write(project, user):
        raise AccessDeniedError("Only the project owner can modify this project.")
    return project


# ---- governance roles -------------------------------------------------------------
ROLES = ("developer", "validator", "approver")


def project_roles(project: Dict[str, Any], user: str) -> set:
    """Owner is developer + admin; other members get the roles assigned in CONFIG['roles']."""
    if not can_read(project, user):
        return set()
    assigned = {k.upper(): set(v) for k, v in ((project.get("CONFIG") or {}).get("roles") or {}).items()}
    roles = set(assigned.get(user.upper(), set()))
    if can_write(project, user):
        roles |= {"owner", "developer", "admin"}
    return roles


def require_role(project: Dict[str, Any], user: str, *roles: str) -> None:
    if not project_roles(project, user) & set(roles):
        raise AccessDeniedError(f"This action requires one of the roles: {', '.join(roles)}.")

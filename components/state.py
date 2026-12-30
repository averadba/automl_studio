"""Session-state and service wiring for the UI layer.

Per-user data (datasets, experiment results) lives only in ``st.session_state``
and is never placed in a cross-session cache.
"""
from __future__ import annotations

import os
from typing import Any, Optional

import pandas as pd
import streamlit as st

from preprocessing.pipeline import PrepConfig
from services.projects import ProjectService
from services.storage import MetadataStore, SnowflakeStore, SQLiteStore
from utils.logging_utils import get_logger

log = get_logger("state")

DEFAULTS = {
    "ui_mode": "Beginner",
    "project": None,
    "dataset_df": None,
    "dataset_meta": None,
    "prep_config": None,
    "exp_config": None,
    "experiment": None,
    "storage_error": None,
}


def init_state() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)


@st.cache_resource(show_spinner=False)
def _local_store() -> SQLiteStore:
    return SQLiteStore()


@st.cache_resource(show_spinner="Connecting to the Snowflake metadata store...")
def _snowflake_store() -> SnowflakeStore:
    return SnowflakeStore()


def preferred_backend() -> str:
    return st.session_state.get("backend_choice") or os.environ.get("AUTOML_STORAGE", "auto")


def get_store() -> MetadataStore:
    """Snowflake when configured and installed (``auto``), else local SQLite."""
    choice = preferred_backend()
    if choice in ("auto", "snowflake"):
        try:
            store: MetadataStore = _snowflake_store()
            st.session_state["storage_backend"] = "snowflake"
            st.session_state["storage_error"] = None
            return store
        except Exception as exc:  # noqa: BLE001
            _snowflake_store.clear()
            st.session_state["storage_error"] = str(exc)
            log.warning("Snowflake metadata store unavailable, using local store: %s", exc)
    st.session_state["storage_backend"] = "local"
    return _local_store()


def get_service() -> ProjectService:
    from services.auth import current_user

    store = get_store()
    return ProjectService(store, current_user())


def get_registry():
    from registry.service import RegistryService

    return RegistryService(get_service())


def get_batch():
    from monitoring.service import BatchService

    return BatchService(get_registry())


def get_validation():
    from validation.workspace import ValidationService

    return ValidationService(get_service())


def user_settings() -> dict:
    """Per-user settings, loaded once per session from USER_SETTINGS."""
    if "user_settings" not in st.session_state:
        try:
            st.session_state["user_settings"] = get_service().get_settings()
        except Exception:  # noqa: BLE001
            st.session_state["user_settings"] = {}
    return st.session_state["user_settings"]


def save_user_settings(**values) -> None:
    st.session_state["user_settings"] = get_service().save_settings(**values)


def ai_enabled() -> bool:
    return bool(user_settings().get("ai_enabled")) and st.session_state.get("storage_backend") == "snowflake"


def persist_experiment() -> None:
    """Save derived runs / thresholds of the active experiment to the metadata store."""
    exp, project = experiment(), current_project()
    if exp is not None and project is not None:
        get_service().sync_experiment(project["PROJECT_ID"], exp)


def current_project() -> Optional[dict]:
    return st.session_state.get("project")


def set_project(project: Optional[dict]) -> None:
    """Switch project and clear state that belongs to the previous one."""
    st.session_state["project"] = project
    for k in ("dataset_df", "dataset_meta", "prep_config", "exp_config", "experiment"):
        st.session_state[k] = None


def set_dataset(df: pd.DataFrame, meta: dict) -> None:
    st.session_state["dataset_df"] = df
    st.session_state["dataset_meta"] = meta
    st.session_state["prep_config"] = PrepConfig()
    st.session_state["exp_config"] = None
    st.session_state["experiment"] = None


def dataset() -> Optional[pd.DataFrame]:
    return st.session_state.get("dataset_df")


def prep_config() -> PrepConfig:
    if st.session_state.get("prep_config") is None:
        st.session_state["prep_config"] = PrepConfig()
    return st.session_state["prep_config"]


def experiment() -> Any:
    return st.session_state.get("experiment")


def is_advanced() -> bool:
    return st.session_state.get("ui_mode") == "Advanced"

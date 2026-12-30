"""Runtime environment introspection (package availability, versions)."""
from __future__ import annotations

import importlib
import platform
from functools import lru_cache
from typing import Dict, Optional

from config.settings import APP_VERSION

TRACKED_PACKAGES = [
    "streamlit", "pandas", "numpy", "scipy", "sklearn", "plotly", "xgboost", "lightgbm",
    "catboost", "imblearn", "optuna", "shap", "snowflake.connector", "snowflake.snowpark",
    "snowflake.ml", "openpyxl", "pyarrow",
]


@lru_cache(maxsize=None)
def package_version(module: str) -> Optional[str]:
    """Return the installed version of ``module`` or None if unavailable."""
    try:
        mod = importlib.import_module(module)
    except Exception:  # noqa: BLE001 - any import failure means unavailable
        return None
    return str(getattr(mod, "__version__", "installed"))


def is_available(module: str) -> bool:
    return package_version(module) is not None


def environment_snapshot() -> Dict[str, Optional[str]]:
    """Versions recorded with each experiment for reproducibility."""
    snap: Dict[str, Optional[str]] = {pkg: package_version(pkg) for pkg in TRACKED_PACKAGES}
    snap["python"] = platform.python_version()
    snap["app_version"] = APP_VERSION
    return snap

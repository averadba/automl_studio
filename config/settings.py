"""Application-wide configuration constants.

Values can be overridden with environment variables so the same code runs
locally, on Streamlit Community Cloud and in Snowflake.
"""
from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "AutoML Studio"
APP_VERSION = "1.0.0"  # recorded with every experiment

ROOT_DIR = Path(__file__).resolve().parents[1]
LOCAL_STORE_DIR = Path(os.environ.get("AUTOML_LOCAL_STORE", ROOT_DIR / ".local_store"))

# Snowflake metadata location (dedicated development database).
SF_DATABASE = os.environ.get("AUTOML_SF_DATABASE", "AUTOML_STUDIO_DEV")
SF_SCHEMA = os.environ.get("AUTOML_SF_SCHEMA", "APP")
SF_STAGE = "ARTIFACTS"

# Bounded data movement limits.
PREVIEW_ROWS = 200
MAX_IN_MEMORY_ROWS = 1_000_000  # hard cap on rows pulled into pandas
DEFAULT_SAMPLE_ROWS = 100_000
MAX_UPLOAD_MB = 200

# Profiling heuristics (flags, not errors).
HIGH_CARDINALITY_RATIO = 0.5
HIGH_CARDINALITY_ABS = 50
ID_UNIQUE_RATIO = 0.95
RARE_CATEGORY_FRACTION = 0.01

# Above this many training rows, slow algorithms are not recommended.
LARGE_DATASET_ROWS = 50_000


class ProblemType:
    """Supported problem types. New types plug in via the modeling catalog."""

    BINARY = "binary_classification"
    MULTICLASS = "multiclass_classification"
    REGRESSION = "regression"


PROBLEM_LABELS = {
    ProblemType.BINARY: "Binary classification",
    ProblemType.MULTICLASS: "Multiclass classification",
    ProblemType.REGRESSION: "Regression",
}

CLASSIFICATION_TYPES = (ProblemType.BINARY, ProblemType.MULTICLASS)

# Designed for but not yet implemented (roadmap only).
FUTURE_PROBLEM_TYPES = ["Time series forecasting", "Survival analysis", "Clustering", "Anomaly detection"]

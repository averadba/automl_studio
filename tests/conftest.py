"""Shared pytest fixtures (synthetic data only)."""
import os
import sys
import tempfile
import warnings
from pathlib import Path

import pytest

# isolate every test run from real metadata: local backend in a throwaway directory
os.environ.setdefault("AUTOML_LOCAL_STORE", tempfile.mkdtemp(prefix="automl_test_"))
if os.environ.get("AUTOML_SF_INTEGRATION") != "1":
    os.environ["AUTOML_STORAGE"] = "local"
os.environ.setdefault("AUTOML_USER", "TEST_USER")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")


@pytest.fixture
def churn_df():
    from data.synthetic import customer_churn
    return customer_churn(n=800, seed=1)


@pytest.fixture
def sales_df():
    from data.synthetic import retail_sales
    return retail_sales(n=600, seed=2)


@pytest.fixture
def store(tmp_path):
    from services.storage import SQLiteStore
    return SQLiteStore(tmp_path)

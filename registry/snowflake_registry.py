"""Snowflake Model Registry integration (logging, listing and warehouse scoring).

Optional: requires the Snowflake backend, snowflake-ml-python and the
CREATE MODEL privilege on the metadata schema. Application-level lifecycle
metadata always lives in MODEL_VERSIONS regardless of this integration.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

import joblib

from config.settings import ROOT_DIR, SF_DATABASE, SF_SCHEMA
from registry.package import ScoringPackage
from utils.environment import package_version
from utils.identifiers import fqn, quote_ident

PIP_NAMES = {"sklearn": "scikit-learn", "pandas": "pandas", "numpy": "numpy", "scipy": "scipy",
             "xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost", "imblearn": "imbalanced-learn"}


def snowpark_session():
    from snowflake.snowpark import Session

    from services.snowflake_conn import get_connection

    return Session.builder.configs({"connection": get_connection()}).create()


def dependencies(pkg: ScoringPackage) -> list:
    """Pin the exact library versions the pipeline was trained with."""
    needed = ["sklearn", "pandas", "numpy", "scipy"]
    algo = pkg.algorithm
    if algo.startswith("xgb"):
        needed.append("xgboost")
    if algo.startswith("lgbm"):
        needed.append("lightgbm")
    if algo.startswith("cat"):
        needed.append("catboost")
    if "imblearn" in type(pkg.pipeline).__module__ or any("imblearn" in type(s).__module__ for s in
                                                            getattr(pkg.pipeline, "named_steps", {}).values()):
        needed.append("imblearn")
    return [f"{PIP_NAMES[m]}=={package_version(m)}" for m in needed if package_version(m)]


def registry_model_name(pkg: ScoringPackage) -> str:
    return "AUTOML_" + "".join(c if c.isalnum() else "_" for c in pkg.model_name).upper()


def log_package(pkg: ScoringPackage, sample: Optional[object] = None, database: str = SF_DATABASE,
                schema: str = SF_SCHEMA) -> str:
    """Log the package as a custom model; returns 'DB.SCHEMA.MODEL/VERSION'."""
    from snowflake.ml.model import custom_model
    from snowflake.ml.registry import Registry

    from registry.sf_model import StudioModel

    session = snowpark_session()
    reg = Registry(session=session, database_name=database, schema_name=schema)
    version = "V_" + "".join(c if c.isalnum() else "_" for c in pkg.version).upper()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "package.joblib")
        joblib.dump(pkg, path)
        model = StudioModel(custom_model.ModelContext(artifacts={"package": path}))
        sample_df = sample if sample is not None else pkg.baseline_features.head(20)
        mv = reg.log_model(
            model, model_name=registry_model_name(pkg), version_name=version, sample_input_data=sample_df,
            conda_dependencies=dependencies(pkg), target_platforms=["WAREHOUSE"],
            code_paths=[str(ROOT_DIR / "registry"), str(ROOT_DIR / "preprocessing"), str(ROOT_DIR / "modeling")],
            comment=f"AutoML Studio {pkg.model_name} v{pkg.version} ({pkg.algorithm}); threshold={pkg.threshold}",
            metrics={k: v for k, v in (pkg.metrics.get("test") or {}).items() if v is not None},
        )
    return f"{database}.{schema}.{registry_model_name(pkg)}/{mv.version_name}"


def score_table_in_snowflake(ref: str, source_fqn: tuple, output_table: str, output_schema: str = "PREDICTIONS",
                             database: str = SF_DATABASE) -> int:
    """Warehouse-native batch scoring with a logged model version; writes a new table."""
    from snowflake.ml.registry import Registry

    model_fqn, version = ref.split("/")
    db, sch, name = model_fqn.split(".")
    session = snowpark_session()
    mv = Registry(session=session, database_name=db, schema_name=sch).get_model(name).version(version)
    src = session.table(fqn(*source_fqn))
    out = mv.run(src, function_name="predict")
    target = f"{quote_ident(database)}.{quote_ident(output_schema)}.{quote_ident(output_table)}"
    out.write.save_as_table(target, mode="errorifexists")
    return session.table(target).count()

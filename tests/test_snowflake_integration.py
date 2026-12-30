"""Integration test against the Snowflake metadata store (opt-in).

Run with:  AUTOML_SF_INTEGRATION=1 pytest tests/test_snowflake_integration.py
Uses the configured connection and cleans up the rows it creates.
"""
import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("AUTOML_SF_INTEGRATION") != "1",
                                reason="Set AUTOML_SF_INTEGRATION=1 to run Snowflake integration tests.")


def test_snowflake_store_roundtrip():
    from data.synthetic import customer_churn
    from modeling.splitting import SplitConfig
    from modeling.trainer import ExperimentConfig, run_experiment
    from preprocessing.pipeline import PrepConfig
    from services.auth import AccessDeniedError
    from services.projects import ProjectService
    from services.storage import SnowflakeStore

    store = SnowflakeStore()
    svc = ProjectService(store, "INTEGRATION_TEST_USER")
    p = svc.create_project("integration test", "temporary")
    pid = p["PROJECT_ID"]
    try:
        df = customer_churn(n=300)
        ds = svc.register_dataset(pid, "churn", "synthetic", "customer_churn", df, {"seed": 7})
        assert svc.load_dataset(ds["DATASET_ID"]).shape == df.shape
        feats = [c for c in df.columns if c not in ("churned", "customer_id")]
        cfg = ExperimentConfig("it", "binary_classification", "churned", feats, ["logreg"], positive_class=1,
                               split=SplitConfig("stratified", 0.25, cv_folds=3))
        result = run_experiment(df, cfg, PrepConfig())
        svc.save_experiment(pid, result, ds["DATASET_ID"])
        exp = svc.list_experiments(pid)[0]
        assert exp["CONFIG"]["experiment"]["target"] == "churned"
        assert "cv_mean:roc_auc" in svc.list_runs(exp["EXPERIMENT_ID"]).columns
        assert svc.load_experiment(exp["EXPERIMENT_ID"]).best_run_id == result.best_run_id
        with pytest.raises(AccessDeniedError):
            ProjectService(store, "SOMEONE_ELSE").get_project(pid)
    finally:
        _cleanup(store, pid)


def _cleanup(store, pid):
    p = store.prefix
    exp_ids = [e["EXPERIMENT_ID"] for e in store.select("EXPERIMENTS", {"PROJECT_ID": pid})]
    run_ids = [r["RUN_ID"] for r in store.select_in("EXPERIMENT_RUNS", "EXPERIMENT_ID", exp_ids)]
    for table in ("MODEL_METRICS", "MODEL_PARAMETERS", "MODEL_FEATURES"):
        for rid in run_ids:
            store._exec(f"DELETE FROM {p}.{table} WHERE RUN_ID = %(r)s", {"r": rid})
    for eid in exp_ids:
        store._exec(f"DELETE FROM {p}.EXPERIMENT_RUNS WHERE EXPERIMENT_ID = %(e)s", {"e": eid})
    for table in ("EXPERIMENTS", "DATASETS", "PROJECTS"):
        store._exec(f"DELETE FROM {p}.{table} WHERE PROJECT_ID = %(p)s", {"p": pid})
    store._exec(f"DELETE FROM {p}.AUDIT_LOGS WHERE USER_NAME = 'INTEGRATION_TEST_USER'")
    store._exec(f"REMOVE {store.stage}/{pid}/")


def test_snowflake_model_registry_and_cortex():
    """Logs a scoring package to the Snowflake Model Registry, scores in the warehouse and calls Cortex."""
    import numpy as np
    import pandas as pd

    from ai.assistant import ask, experiment_context
    from data.synthetic import customer_churn
    from modeling.splitting import SplitConfig
    from modeling.trainer import ExperimentConfig, run_experiment
    from preprocessing.pipeline import PrepConfig
    from registry.package import build_package
    from registry.snowflake_registry import log_package, score_table_in_snowflake, snowpark_session

    df = customer_churn(n=400, seed=5)
    feats = [c for c in df.columns if c not in ("churned", "customer_id", "signup_date")]
    cfg = ExperimentConfig("it", "binary_classification", "churned", feats, ["logreg"], positive_class=1,
                           split=SplitConfig("stratified", 0.25, cv_folds=3))
    result = run_experiment(df, cfg, PrepConfig())
    run = next(r for r in result.runs if r.algorithm == "logreg")
    pkg = build_package(result, run, "it_churn", "1", "mv_it", threshold=0.4)
    session = snowpark_session()
    src = "AUTOML_IT_SOURCE"
    out = "AUTOML_IT_SCORES"
    try:
        ref = log_package(pkg)
        sample = df[feats].head(50).reset_index(drop=True)
        session.write_pandas(sample, src, database="AUTOML_STUDIO_DEV", schema="PREDICTIONS", auto_create_table=True,
                             overwrite=True, quote_identifiers=True)
        n = score_table_in_snowflake(ref, ("AUTOML_STUDIO_DEV", "PREDICTIONS", src), out)
        assert n == 50
        remote = session.table(f'AUTOML_STUDIO_DEV.PREDICTIONS."{out}"').to_pandas()
        local = pkg.predict(sample)
        assert np.allclose(np.sort(remote["PREDICTED_PROBABILITY"].to_numpy()), np.sort(local["PREDICTED_PROBABILITY"].to_numpy()),
                           atol=1e-6)
        res = ask("executive_summary", experiment_context(result, run))
        assert res["answer"]
    finally:
        for t in (src, out):
            session.sql(f'DROP TABLE IF EXISTS AUTOML_STUDIO_DEV.PREDICTIONS."{t}"').collect()
        session.sql("DROP MODEL IF EXISTS AUTOML_STUDIO_DEV.APP.AUTOML_IT_CHURN").collect()

"""Persistence and project-level authorization tests (local SQLite backend)."""
import pytest

from data.synthetic import customer_churn
from modeling.splitting import SplitConfig
from modeling.trainer import ExperimentConfig, run_experiment
from preprocessing.pipeline import PrepConfig
from services.auth import AccessDeniedError
from services.projects import ProjectService


def test_project_crud_and_archive(store):
    svc = ProjectService(store, "ALICE")
    p = svc.create_project("Churn", "desc", {"target": "churned"})
    assert svc.get_project(p["PROJECT_ID"])["CONFIG"]["target"] == "churned"
    dup = svc.duplicate_project(p["PROJECT_ID"])
    assert dup["NAME"].endswith("(copy)")
    svc.archive_project(p["PROJECT_ID"])
    assert p["PROJECT_ID"] not in [x["PROJECT_ID"] for x in svc.list_projects()]
    assert p["PROJECT_ID"] in [x["PROJECT_ID"] for x in svc.list_projects(include_archived=True)]
    with pytest.raises(ValueError):
        svc.create_project("   ")


def test_unauthorized_user_cannot_access(store):
    alice = ProjectService(store, "ALICE")
    p = alice.create_project("Secret", members=["bob"])
    mallory = ProjectService(store, "MALLORY")
    assert mallory.list_projects() == []
    with pytest.raises(AccessDeniedError):
        mallory.get_project(p["PROJECT_ID"])
    with pytest.raises(AccessDeniedError):
        mallory.list_experiments(p["PROJECT_ID"])
    bob = ProjectService(store, "BOB")
    assert bob.get_project(p["PROJECT_ID"])["NAME"] == "Secret"  # member can read
    with pytest.raises(AccessDeniedError):
        bob.update_project(p["PROJECT_ID"], name="hijacked")  # but not write


def test_dataset_and_experiment_roundtrip(store):
    svc = ProjectService(store, "ALICE")
    p = svc.create_project("E2E")
    df = customer_churn(n=400)
    ds = svc.register_dataset(p["PROJECT_ID"], "churn", "synthetic", "customer_churn", df, {"seed": 7})
    assert svc.load_dataset(ds["DATASET_ID"]).shape == df.shape
    feats = [c for c in df.columns if c not in ("churned", "customer_id")]
    cfg = ExperimentConfig("e", "binary_classification", "churned", feats, ["logreg"], positive_class=1,
                           split=SplitConfig("stratified", 0.25, cv_folds=3))
    result = run_experiment(df, cfg, PrepConfig())
    svc.save_experiment(p["PROJECT_ID"], result, ds["DATASET_ID"])
    exps = svc.list_experiments(p["PROJECT_ID"])
    assert len(exps) == 1 and exps[0]["CONFIG"]["experiment"]["target"] == "churned"
    runs = svc.list_runs(exps[0]["EXPERIMENT_ID"])
    assert "cv_mean:roc_auc" in runs.columns and len(runs) == 2
    loaded = svc.load_experiment(exps[0]["EXPERIMENT_ID"])
    assert loaded.best_run_id == result.best_run_id
    with pytest.raises(AccessDeniedError):
        ProjectService(store, "EVE").load_experiment(exps[0]["EXPERIMENT_ID"])
    with pytest.raises(AccessDeniedError):
        ProjectService(store, "EVE").load_dataset(ds["DATASET_ID"])


def test_artifact_path_traversal_blocked(store):
    with pytest.raises(ValueError):
        store.get_artifact("local://../../etc/passwd")

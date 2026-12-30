"""Independent model validation: checklist, evidence pack and sign-off."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from services.auth import AccessDeniedError, project_roles
from services.projects import ProjectService
from services.storage import utcnow
from utils.identifiers import new_id
from validation.leakage import findings_df

ITEM_STATUSES = ["Not started", "In progress", "Passed", "Failed", "Requires remediation"]

DEFAULT_CHECKLIST = [
    ("Data", "Dataset definition, population and time window are appropriate for the business use"),
    ("Data", "Target definition is correct and available at the intended prediction horizon"),
    ("Data", "Leakage assessment reviewed; potential findings resolved or justified"),
    ("Methodology", "Data splitting strategy matches how the model will be used (entity / time)"),
    ("Methodology", "Preprocessing is fitted on training data only and reproducible"),
    ("Methodology", "Baseline comparison and algorithm selection are justified"),
    ("Performance", "Cross-validation results are adequate and stable across folds"),
    ("Performance", "Final holdout results are consistent with cross-validation"),
    ("Performance", "Calibration is adequate for how probabilities are used"),
    ("Performance", "Decision threshold is justified by validation data and business costs"),
    ("Robustness", "Subgroup performance reviewed; insufficient samples identified"),
    ("Robustness", "Fairness considerations reviewed for relevant groups"),
    ("Explainability", "Key drivers are plausible and documented (associations, not causes)"),
    ("Governance", "Limitations, known risks and monitoring plan are documented"),
]


def default_checklist() -> List[Dict[str, Any]]:
    return [{"id": i, "area": a, "item": t, "status": "Not started", "comment": ""} for i, (a, t) in enumerate(DEFAULT_CHECKLIST)]


def overall_status(checklist: List[Dict[str, Any]]) -> str:
    statuses = [c["status"] for c in checklist]
    if all(s == "Not started" for s in statuses):
        return "Not started"
    if "Failed" in statuses:
        return "Failed"
    if "Requires remediation" in statuses:
        return "Requires remediation"
    if all(s == "Passed" for s in statuses):
        return "Passed"
    return "In progress"


class ValidationService:
    def __init__(self, projects: ProjectService) -> None:
        self.projects = projects
        self.store = projects.store
        self.user = projects.user

    def get(self, version: Dict[str, Any]) -> Dict[str, Any]:
        self.projects.get_project(version["PROJECT_ID"])
        rows = self.store.select("MODEL_VALIDATIONS", {"VERSION_ID": version["VERSION_ID"]}, limit=1)
        if rows:
            return rows[0]
        return {"VALIDATION_ID": None, "VERSION_ID": version["VERSION_ID"], "PROJECT_ID": version["PROJECT_ID"],
                "RUN_ID": version["RUN_ID"], "VALIDATOR": None, "CHECKLIST": default_checklist(), "FINDINGS": [],
                "STATUS": "Not started", "NOTES": ""}

    def save(self, version: Dict[str, Any], checklist: List[Dict[str, Any]], findings: List[Dict[str, Any]],
             notes: str) -> Dict[str, Any]:
        project = self.projects.get_project(version["PROJECT_ID"])
        if "validator" not in project_roles(project, self.user):
            raise AccessDeniedError("Only users with the validator role can record validation results.")
        if version["REGISTERED_BY"] == self.user:
            raise AccessDeniedError("Separation of duties: the model developer cannot validate their own model.")
        current = self.get(version)
        row = {"VERSION_ID": version["VERSION_ID"], "PROJECT_ID": version["PROJECT_ID"], "RUN_ID": version["RUN_ID"],
               "VALIDATOR": self.user, "CHECKLIST": checklist, "FINDINGS": findings,
               "STATUS": overall_status(checklist), "NOTES": notes, "UPDATED_AT": utcnow()}
        if current["VALIDATION_ID"]:
            self.store.update("MODEL_VALIDATIONS", "VALIDATION_ID", current["VALIDATION_ID"], row)
            vid = current["VALIDATION_ID"]
        else:
            vid = new_id("val_")
            self.store.insert("MODEL_VALIDATIONS", {"VALIDATION_ID": vid, **row, "CREATED_AT": utcnow()})
        self.projects.audit("VALIDATE", "MODEL_VERSION", version["VERSION_ID"], {"status": row["STATUS"]})
        return self.get(version)


def evidence(result, run) -> Dict[str, Any]:
    """Facts for the reviewer, all computed from stored experiment results."""
    cfg = result.config
    folds = pd.DataFrame(run.fold_metrics)
    m = cfg.metric
    cv_mean, cv_std = run.metrics["cv_mean"].get(m), run.metrics["cv_std"].get(m)
    test = run.metrics["test"].get(m)
    stability = {
        "metric": m, "cv_mean": cv_mean, "cv_std": cv_std,
        "coefficient_of_variation": (cv_std / abs(cv_mean)) if cv_mean else None,
        "fold_min": float(folds[m].min()) if m in folds else None, "fold_max": float(folds[m].max()) if m in folds else None,
        "train": run.metrics["train"].get(m), "final_test": test,
        "cv_to_test_difference": (test - cv_mean) if test is not None and cv_mean is not None else None,
    }
    return {
        "methodology": {"problem_type": cfg.problem_type, "target": cfg.target, "positive_class": str(cfg.positive_class),
                        "algorithm": run.name, "kind": getattr(run, "kind", "base"), "imbalance": getattr(run, "imbalance", "none"),
                        "calibration": getattr(run, "calibration", None), "threshold": getattr(run, "threshold", 0.5),
                        "notes": getattr(run, "notes", None)},
        "dataset": {"rows": int(len(result.data)), "train_rows": int(len(result.train_idx)), "test_rows": int(len(result.test_idx)),
                    "class_balance": pd.Series(result.y).value_counts(normalize=True).round(4).to_dict()
                    if cfg.is_classification else None},
        "splitting": cfg.split.to_dict(),
        "features": result.feature_types,
        "preprocessing": result.prep.describe(),
        "leakage": findings_df(result.leakage).to_dict("records"),
        "cv_results": {k: v for k, v in run.metrics["cv_mean"].items()},
        "holdout_results": {k: v for k, v in run.metrics["test"].items()},
        "stability": stability,
        "fold_metrics": folds.to_dict("records"),
        "environment": result.environment,
    }


def subgroup_performance(group: pd.Series, y: np.ndarray, score: np.ndarray, problem_type: str, threshold: float = 0.5,
                         min_n: int = 30, min_positives: int = 10) -> pd.DataFrame:
    """Per-group metrics with disparity ratios vs the largest group and sample-size flags."""
    from sklearn.metrics import roc_auc_score

    df = pd.DataFrame({"group": group.astype(str).to_numpy(), "y": y, "s": list(score) if np.ndim(score) > 1 else score})
    rows = []
    for g, d in df.groupby("group"):
        row: Dict[str, Any] = {"group": g, "n": len(d)}
        if problem_type == "binary_classification":
            yy, ss = d.y.to_numpy().astype(int), d.s.to_numpy(float)
            pred = (ss >= threshold).astype(int)
            pos = int(yy.sum())
            row.update({"positives": pos, "base_rate": yy.mean(), "selection_rate": pred.mean(),
                        "tpr": pred[yy == 1].mean() if pos else np.nan,
                        "fpr": pred[yy == 0].mean() if (yy == 0).any() else np.nan,
                        "precision": yy[pred == 1].mean() if pred.any() else np.nan,
                        "roc_auc": roc_auc_score(yy, ss) if 0 < pos < len(yy) else np.nan})
            row["sufficient_sample"] = len(d) >= min_n and pos >= min_positives
        elif problem_type == "multiclass_classification":
            pred = np.array([np.argmax(v) for v in d.s])
            row.update({"accuracy": float((pred == d.y.to_numpy()).mean())})
            row["sufficient_sample"] = len(d) >= min_n
        else:
            err = d.y.to_numpy(float) - d.s.to_numpy(float)
            row.update({"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())), "bias": float(err.mean())})
            row["sufficient_sample"] = len(d) >= min_n
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("n", ascending=False).reset_index(drop=True)
    if problem_type == "binary_classification" and len(out):
        ref = out.iloc[0]
        out["selection_rate_ratio"] = out.selection_rate / ref.selection_rate if ref.selection_rate else np.nan
        out["tpr_difference"] = out.tpr - ref.tpr
        out["fpr_difference"] = out.fpr - ref.fpr
    return out

"""Application model registry with governed lifecycle and optional Snowflake Model Registry logging."""
from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from registry.package import ScoringPackage, build_package
from services.auth import AccessDeniedError, project_roles, require_role
from services.projects import ProjectService
from services.storage import utcnow
from utils.identifiers import new_id

STATUSES = ["DEVELOPMENT", "PENDING_VALIDATION", "VALIDATED", "APPROVED", "PRODUCTION", "RETIRED"]
STATUS_LABELS = {"DEVELOPMENT": "Development", "PENDING_VALIDATION": "Pending validation", "VALIDATED": "Validated",
                 "APPROVED": "Approved for production", "PRODUCTION": "Production", "RETIRED": "Retired"}

# (from, to) -> roles allowed; separation of duties enforced separately
TRANSITIONS = {
    ("DEVELOPMENT", "PENDING_VALIDATION"): ("owner", "developer"),
    ("PENDING_VALIDATION", "DEVELOPMENT"): ("owner", "developer", "validator"),
    ("PENDING_VALIDATION", "VALIDATED"): ("validator",),
    ("VALIDATED", "APPROVED"): ("approver",),
    ("APPROVED", "PRODUCTION"): ("approver",),
    ("VALIDATED", "DEVELOPMENT"): ("validator", "approver"),
    ("APPROVED", "VALIDATED"): ("approver",),
}
INDEPENDENT = {"VALIDATED", "APPROVED", "PRODUCTION"}  # actor must differ from the registering developer


def artifact_key(uri: str) -> str:
    """Store-relative key for an artifact URI ('local://k' or '@DB.SCHEMA.STAGE/k')."""
    return uri.removeprefix("local://") if uri.startswith("local://") else uri.split("/", 1)[1]


class RegistryService:
    def __init__(self, projects: ProjectService) -> None:
        self.projects = projects
        self.store = projects.store
        self.user = projects.user

    # ---- registration --------------------------------------------------------------
    def register(self, project_id: str, result, run, model_name: str, version: str, description: str = "",
                 tags: Optional[Dict[str, str]] = None, threshold: Optional[float] = None) -> Dict[str, Any]:
        project = self.projects.get_project(project_id)
        require_role(project, self.user, "owner", "developer")
        if run.status != "COMPLETED" or run.pipeline is None:
            raise ValueError("Only completed models can be registered.")
        model_name = model_name.strip()
        if not model_name or not all(c.isalnum() or c in "_-" for c in model_name):
            raise ValueError("Model name must be non-empty and use letters, digits, '_' or '-'.")
        if any(v["MODEL_NAME"] == model_name and v["VERSION"] == version for v in self.list_versions(project_id)):
            raise ValueError(f"{model_name} version {version} already exists.")
        version_id = new_id("mv_")
        pkg = build_package(result, run, model_name, version, version_id, threshold)
        buf = io.BytesIO()
        joblib.dump(pkg, buf, compress=3)
        uri = self.store.put_artifact(f"{project_id}/models/{version_id}.joblib", buf.getvalue())
        now = utcnow()
        row = {
            "VERSION_ID": version_id, "MODEL_NAME": model_name, "VERSION": version, "RUN_ID": run.run_id,
            "EXPERIMENT_ID": result.experiment_id, "PROJECT_ID": project_id, "LIFECYCLE_STATUS": "DEVELOPMENT",
            "THRESHOLD": pkg.threshold, "CALIBRATION": pkg.calibration, "ARTIFACT_URI": uri, "IS_CHAMPION": False,
            "SF_REGISTRY_REF": None, "DESCRIPTION": description, "TAGS": tags or {},
            "METADATA": {"algorithm": run.name, "problem_type": pkg.problem_type, "metrics": pkg.metrics,
                         "positive_class": pkg.positive_class, "class_labels": pkg.class_labels,
                         "input_schema": pkg.input_schema(), "output_schema": pkg.output_columns(), "role": None, "kind": getattr(run, "kind", "base"),
                         "imbalance": getattr(run, "imbalance", "none"), "notes": getattr(run, "notes", None)},
            "HISTORY": [{"at": now, "by": self.user, "action": "REGISTERED", "status": "DEVELOPMENT"}],
            "REGISTERED_BY": self.user, "APPROVED_BY": None, "CREATED_AT": now, "UPDATED_AT": now,
        }
        self.store.insert("MODEL_VERSIONS", row)
        self.projects.audit("REGISTER", "MODEL_VERSION", version_id, {"model": model_name, "version": version})
        return row

    # ---- queries -------------------------------------------------------------------
    def list_versions(self, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        projects = [self.projects.get_project(project_id)] if project_id else self.projects.list_projects(include_archived=True)
        rows = self.store.select_in("MODEL_VERSIONS", "PROJECT_ID", [p["PROJECT_ID"] for p in projects])
        return sorted(rows, key=lambda r: str(r.get("CREATED_AT")), reverse=True)

    def get_version(self, version_id: str) -> Dict[str, Any]:
        rows = self.store.select("MODEL_VERSIONS", {"VERSION_ID": version_id}, limit=1)
        if not rows:
            raise KeyError(version_id)
        self.projects.get_project(rows[0]["PROJECT_ID"])  # authorization
        return rows[0]

    def load_package(self, version_id: str) -> ScoringPackage:
        v = self.get_version(version_id)
        return joblib.load(io.BytesIO(self.store.get_artifact(v["ARTIFACT_URI"])))

    def compare(self, version_ids: List[str]) -> pd.DataFrame:
        rows = []
        for vid in version_ids:
            v = self.get_version(vid)
            m = (v.get("METADATA") or {}).get("metrics", {})
            row = {"version": f"{v['MODEL_NAME']} v{v['VERSION']}", "status": v["LIFECYCLE_STATUS"],
                   "champion": bool(v.get("IS_CHAMPION")), "threshold": v.get("THRESHOLD"), "calibration": v.get("CALIBRATION")}
            row.update({f"cv_{k}": val for k, val in (m.get("cv_mean") or {}).items()})
            row.update({f"test_{k}": val for k, val in (m.get("test") or {}).items()})
            rows.append(row)
        return pd.DataFrame(rows).set_index("version").T if rows else pd.DataFrame()

    # ---- lifecycle -----------------------------------------------------------------
    def _update(self, v: Dict[str, Any], changes: Dict[str, Any], action: str, comment: str = "") -> Dict[str, Any]:
        history = list(v.get("HISTORY") or []) + [{"at": utcnow(), "by": self.user, "action": action,
                                                   "status": changes.get("LIFECYCLE_STATUS", v["LIFECYCLE_STATUS"]),
                                                   "comment": comment}]
        changes = {**changes, "HISTORY": history, "UPDATED_AT": utcnow()}
        self.store.update("MODEL_VERSIONS", "VERSION_ID", v["VERSION_ID"], changes)
        self.projects.audit(action, "MODEL_VERSION", v["VERSION_ID"], {"comment": comment, **{k: str(x) for k, x in changes.items() if k != "HISTORY"}})
        return self.get_version(v["VERSION_ID"])

    def allowed_transitions(self, version_id: str) -> List[str]:
        v = self.get_version(version_id)
        project = self.projects.get_project(v["PROJECT_ID"])
        roles = project_roles(project, self.user)
        out = [to for (frm, to), allowed in TRANSITIONS.items() if frm == v["LIFECYCLE_STATUS"] and roles & set(allowed)
               and not (to in INDEPENDENT and v["REGISTERED_BY"] == self.user)]
        if v["LIFECYCLE_STATUS"] != "RETIRED" and roles & {"owner", "approver"}:
            out.append("RETIRED")
        return out

    def transition(self, version_id: str, to: str, comment: str = "", confirm: bool = False,
                   validation_status: Optional[str] = None) -> Dict[str, Any]:
        v = self.get_version(version_id)
        project = self.projects.get_project(v["PROJECT_ID"])
        frm = v["LIFECYCLE_STATUS"]
        if to == "RETIRED":
            require_role(project, self.user, "owner", "approver")
            return self._update(v, {"LIFECYCLE_STATUS": "RETIRED", "IS_CHAMPION": False}, "RETIRE", comment)
        allowed = TRANSITIONS.get((frm, to))
        if not allowed:
            raise ValueError(f"Transition {frm} → {to} is not permitted.")
        require_role(project, self.user, *allowed)
        if to in INDEPENDENT and v["REGISTERED_BY"] == self.user:
            raise AccessDeniedError("Separation of duties: the registering developer cannot validate or approve this model.")
        if to == "VALIDATED" and validation_status != "Passed":
            raise ValueError("A completed validation with overall status 'Passed' is required.")
        if to == "PRODUCTION" and not confirm:
            raise ValueError("Promotion to production requires explicit confirmation.")
        changes: Dict[str, Any] = {"LIFECYCLE_STATUS": to}
        if to in ("APPROVED", "PRODUCTION"):
            changes["APPROVED_BY"] = self.user
        return self._update(v, changes, f"TRANSITION_{frm}_TO_{to}", comment)

    def set_role(self, version_id: str, role: Optional[str]) -> Dict[str, Any]:
        """Designate champion (one per model name) or challenger."""
        v = self.get_version(version_id)
        project = self.projects.get_project(v["PROJECT_ID"])
        require_role(project, self.user, "owner", "approver")
        if role == "champion":
            if v["LIFECYCLE_STATUS"] not in ("APPROVED", "PRODUCTION"):
                raise ValueError("Only approved or production versions can be champion.")
            for other in self.list_versions(v["PROJECT_ID"]):
                if other["MODEL_NAME"] == v["MODEL_NAME"] and other.get("IS_CHAMPION") and other["VERSION_ID"] != version_id:
                    self._update(other, {"IS_CHAMPION": False, "METADATA": {**(other.get("METADATA") or {}), "role": None}},
                                 "UNSET_CHAMPION")
        meta = {**(v.get("METADATA") or {}), "role": role}
        return self._update(v, {"IS_CHAMPION": role == "champion", "METADATA": meta}, f"SET_ROLE_{role or 'NONE'}".upper())

    def set_threshold(self, version_id: str, threshold: float) -> Dict[str, Any]:
        v = self.get_version(version_id)
        require_role(self.projects.get_project(v["PROJECT_ID"]), self.user, "owner", "developer")
        if v["LIFECYCLE_STATUS"] not in ("DEVELOPMENT",):
            raise ValueError("Thresholds can only change in Development; register a new version instead.")
        pkg = self.load_package(version_id)
        pkg.threshold = float(threshold)
        buf = io.BytesIO()
        joblib.dump(pkg, buf, compress=3)
        self.store.put_artifact(artifact_key(v["ARTIFACT_URI"]), buf.getvalue())
        return self._update(v, {"THRESHOLD": float(threshold)}, "SET_THRESHOLD")

    def record_snowflake_ref(self, version_id: str, ref: str) -> Dict[str, Any]:
        return self._update(self.get_version(version_id), {"SF_REGISTRY_REF": ref}, "SNOWFLAKE_REGISTRY_LOGGED")

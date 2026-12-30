"""Project, dataset and experiment persistence services (authorization enforced here)."""
from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from services.auth import require_read, require_write, can_read
from services.storage import MetadataStore, utcnow
from utils.identifiers import new_id

PROJECT_CONFIG_FIELDS = [
    "business_objective", "dataset_ref", "target", "problem_type", "prediction_unit",
    "observation_date", "prediction_horizon", "selected_model", "validation_status",
]


class ProjectService:
    """CRUD for projects plus dataset/experiment records scoped to a project."""

    def __init__(self, store: MetadataStore, user: str) -> None:
        self.store = store
        self.user = user

    # ---- audit -----------------------------------------------------------------
    def audit(self, action: str, obj_type: str, obj_id: str, details: Optional[Dict] = None) -> None:
        self.store.insert("AUDIT_LOGS", {
            "EVENT_ID": new_id("evt_"), "USER_NAME": self.user, "ACTION": action, "OBJECT_TYPE": obj_type,
            "OBJECT_ID": obj_id, "DETAILS": details or {}, "CREATED_AT": utcnow(),
        })

    # ---- projects --------------------------------------------------------------
    def create_project(self, name: str, description: str = "", config: Optional[Dict] = None,
                       members: Optional[List[str]] = None) -> Dict[str, Any]:
        if not name.strip():
            raise ValueError("Project name is required.")
        now = utcnow()
        row = {
            "PROJECT_ID": new_id("prj_"), "NAME": name.strip(), "DESCRIPTION": description, "OWNER": self.user,
            "MEMBERS": [m.strip().upper() for m in (members or []) if m.strip()], "STATUS": "ACTIVE",
            "CONFIG": config or {}, "CREATED_AT": now, "UPDATED_AT": now,
        }
        self.store.insert("PROJECTS", row)
        self.audit("CREATE", "PROJECT", row["PROJECT_ID"], {"name": name})
        return row

    def get_project(self, project_id: str) -> Dict[str, Any]:
        rows = self.store.select("PROJECTS", {"PROJECT_ID": project_id}, limit=1)
        return require_read(rows[0] if rows else None, self.user)

    def list_projects(self, include_archived: bool = False) -> List[Dict[str, Any]]:
        rows = self.store.select("PROJECTS", order_by="UPDATED_AT DESC")
        return [r for r in rows if can_read(r, self.user) and (include_archived or r.get("STATUS") != "ARCHIVED")]

    def update_project(self, project_id: str, **changes: Any) -> Dict[str, Any]:
        require_write(self.get_project(project_id), self.user)
        allowed = {"NAME", "DESCRIPTION", "MEMBERS", "STATUS", "CONFIG"}
        changes = {k.upper(): v for k, v in changes.items() if k.upper() in allowed}
        changes["UPDATED_AT"] = utcnow()
        self.store.update("PROJECTS", "PROJECT_ID", project_id, changes)
        self.audit("UPDATE", "PROJECT", project_id, {"fields": sorted(changes)})
        return self.get_project(project_id)

    def update_project_config(self, project_id: str, **config: Any) -> Dict[str, Any]:
        project = self.get_project(project_id)
        merged = {**(project.get("CONFIG") or {}), **config}
        return self.update_project(project_id, config=merged)

    def duplicate_project(self, project_id: str) -> Dict[str, Any]:
        src = self.get_project(project_id)
        return self.create_project(f"{src['NAME']} (copy)", src.get("DESCRIPTION") or "", dict(src.get("CONFIG") or {}))

    def archive_project(self, project_id: str, archived: bool = True) -> Dict[str, Any]:
        return self.update_project(project_id, status="ARCHIVED" if archived else "ACTIVE")

    # ---- datasets --------------------------------------------------------------
    def register_dataset(self, project_id: str, name: str, source_type: str, source_ref: str,
                         df: pd.DataFrame, snapshot_info: Dict[str, Any]) -> Dict[str, Any]:
        """Record dataset metadata and persist a parquet snapshot for reproducibility."""
        require_write(self.get_project(project_id), self.user)
        dataset_id = new_id("ds_")
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        uri = self.store.put_artifact(f"{project_id}/datasets/{dataset_id}.parquet", buf.getvalue())
        row = {
            "DATASET_ID": dataset_id, "PROJECT_ID": project_id, "NAME": name, "SOURCE_TYPE": source_type,
            "SOURCE_REF": source_ref, "N_ROWS": int(len(df)), "N_COLS": int(df.shape[1]),
            "SCHEMA_INFO": {c: str(t) for c, t in df.dtypes.items()},
            "SNAPSHOT_INFO": {**snapshot_info, "artifact_uri": uri}, "CREATED_BY": self.user, "CREATED_AT": utcnow(),
        }
        self.store.insert("DATASETS", row)
        self.update_project_config(project_id, dataset_ref=dataset_id)
        self.audit("CREATE", "DATASET", dataset_id, {"source_type": source_type, "rows": len(df)})
        return row

    def list_datasets(self, project_id: str) -> List[Dict[str, Any]]:
        self.get_project(project_id)
        return self.store.select("DATASETS", {"PROJECT_ID": project_id}, order_by="CREATED_AT DESC")

    def load_dataset(self, dataset_id: str) -> pd.DataFrame:
        rows = self.store.select("DATASETS", {"DATASET_ID": dataset_id}, limit=1)
        if not rows:
            raise KeyError(dataset_id)
        self.get_project(rows[0]["PROJECT_ID"])  # authorization
        data = self.store.get_artifact(rows[0]["SNAPSHOT_INFO"]["artifact_uri"])
        return pd.read_parquet(io.BytesIO(data))

    # ---- experiments -----------------------------------------------------------
    def save_experiment(self, project_id: str, result: "Any", dataset_id: Optional[str]) -> str:
        """Persist an ExperimentResult: metadata rows, per-run metrics and the artifact bundle."""
        require_write(self.get_project(project_id), self.user)
        exp_id = result.experiment_id
        buf = io.BytesIO()
        joblib.dump(result, buf, compress=3)
        uri = self.store.put_artifact(f"{project_id}/experiments/{exp_id}.joblib", buf.getvalue())
        self.store.insert("EXPERIMENTS", {
            "EXPERIMENT_ID": exp_id, "PROJECT_ID": project_id, "NAME": result.name, "CREATED_BY": self.user,
            "STATUS": result.status, "PROBLEM_TYPE": result.config.problem_type, "TARGET": result.config.target,
            "CONFIG": result.config_dict(), "ENVIRONMENT": result.environment, "DATASET_ID": dataset_id,
            "ARTIFACT_URI": uri, "BEST_RUN_ID": result.best_run_id, "STARTED_AT": result.started_at,
            "FINISHED_AT": result.finished_at,
        })
        self._insert_runs(result, result.runs)
        self.update_project_config(project_id, target=result.config.target, problem_type=result.config.problem_type)
        self.audit("CREATE", "EXPERIMENT", exp_id, {"runs": len(result.runs)})
        return uri

    def _insert_runs(self, result: Any, run_list: List[Any]) -> None:
        exp_id = result.experiment_id
        runs, metrics, params, features = [], [], [], []
        for run in run_list:
            runs.append({"RUN_ID": run.run_id, "EXPERIMENT_ID": exp_id, "ALGORITHM": run.algorithm,
                         "STATUS": run.status, "ERROR_MESSAGE": run.error, "TRAIN_SECONDS": run.train_seconds,
                         "INFERENCE_SECONDS": run.inference_seconds, "CREATED_AT": utcnow()})
            for part, values in run.metrics.items():
                metrics += [{"RUN_ID": run.run_id, "PARTITION": part, "METRIC": m, "VALUE": float(v)}
                            for m, v in values.items() if v is not None]
            params += [{"RUN_ID": run.run_id, "PARAM": k, "VALUE": str(v)} for k, v in run.params.items()]
            features += [{"RUN_ID": run.run_id, "FEATURE": f, "FEATURE_TYPE": t, "ROLE": "input"}
                         for f, t in result.feature_types.items()]
        for table, rows in (("EXPERIMENT_RUNS", runs), ("MODEL_METRICS", metrics),
                            ("MODEL_PARAMETERS", params), ("MODEL_FEATURES", features)):
            self.store.insert_many(table, rows)

    def sync_experiment(self, project_id: str, result: Any) -> None:
        """Persist derived runs (tuned, calibrated, imbalance variants) and updated thresholds."""
        require_write(self.get_project(project_id), self.user)
        exp = self.store.select("EXPERIMENTS", {"EXPERIMENT_ID": result.experiment_id}, limit=1)
        if not exp:
            self.save_experiment(project_id, result, None)
            return
        buf = io.BytesIO()
        joblib.dump(result, buf, compress=3)
        self.store.put_artifact(f"{project_id}/experiments/{result.experiment_id}.joblib", buf.getvalue())
        known = {r["RUN_ID"] for r in self.store.select("EXPERIMENT_RUNS", {"EXPERIMENT_ID": result.experiment_id})}
        new = [r for r in result.runs if r.run_id not in known]
        self._insert_runs(result, new)
        self.store.update("EXPERIMENTS", "EXPERIMENT_ID", result.experiment_id, {"BEST_RUN_ID": result.best_run_id})
        self.audit("UPDATE", "EXPERIMENT", result.experiment_id, {"new_runs": len(new)})

    # ---- user settings -----------------------------------------------------------
    def get_settings(self) -> Dict[str, Any]:
        rows = self.store.select("USER_SETTINGS", {"USER_NAME": self.user}, limit=1)
        return (rows[0].get("SETTINGS") or {}) if rows else {}

    def save_settings(self, **settings: Any) -> Dict[str, Any]:
        merged = {**self.get_settings(), **settings}
        self.store.upsert("USER_SETTINGS", "USER_NAME", {"USER_NAME": self.user, "SETTINGS": merged, "UPDATED_AT": utcnow()})
        return merged

    def list_experiments(self, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        projects = [self.get_project(project_id)] if project_id else self.list_projects(include_archived=True)
        ids = [p["PROJECT_ID"] for p in projects]
        rows = self.store.select_in("EXPERIMENTS", "PROJECT_ID", ids)
        return sorted(rows, key=lambda r: str(r.get("STARTED_AT")), reverse=True)

    def list_runs(self, experiment_id: str) -> pd.DataFrame:
        exp = self.store.select("EXPERIMENTS", {"EXPERIMENT_ID": experiment_id}, limit=1)
        if not exp:
            raise KeyError(experiment_id)
        self.get_project(exp[0]["PROJECT_ID"])
        runs = pd.DataFrame(self.store.select("EXPERIMENT_RUNS", {"EXPERIMENT_ID": experiment_id}))
        if runs.empty:
            return runs
        metrics = pd.DataFrame(self.store.select_in("MODEL_METRICS", "RUN_ID", runs["RUN_ID"].tolist()))
        if not metrics.empty:
            wide = metrics.assign(COL=metrics["PARTITION"] + ":" + metrics["METRIC"]).pivot_table(
                index="RUN_ID", columns="COL", values="VALUE")
            runs = runs.merge(wide, left_on="RUN_ID", right_index=True, how="left")
        return runs

    def load_experiment(self, experiment_id: str) -> Any:
        exp = self.store.select("EXPERIMENTS", {"EXPERIMENT_ID": experiment_id}, limit=1)
        if not exp:
            raise KeyError(experiment_id)
        self.get_project(exp[0]["PROJECT_ID"])
        return joblib.load(io.BytesIO(self.store.get_artifact(exp[0]["ARTIFACT_URI"])))

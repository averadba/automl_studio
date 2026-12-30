"""Batch scoring and monitoring persistence."""
from __future__ import annotations

import io
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from monitoring.drift import MonitorThresholds, run_monitor
from registry.service import RegistryService
from services.auth import require_role
from services.storage import utcnow
from utils.identifiers import new_id

SCORABLE = ("VALIDATED", "APPROVED", "PRODUCTION", "DEVELOPMENT", "PENDING_VALIDATION")


def safe_table_name(name: str) -> str:
    name = name.strip().upper()
    if not name or len(name) > 200 or not all(c.isalnum() or c == "_" for c in name) or name[0].isdigit():
        raise ValueError("Table name must start with a letter and contain only letters, digits and underscores.")
    return name


class BatchService:
    def __init__(self, registry: RegistryService) -> None:
        self.registry = registry
        self.projects = registry.projects
        self.store = registry.store
        self.user = registry.user

    def score(self, version_id: str, df: pd.DataFrame, input_ref: str, threshold: Optional[float] = None,
              column_map: Optional[Dict[str, str]] = None, save_table: Optional[str] = None) -> Dict[str, Any]:
        v = self.registry.get_version(version_id)
        project = self.projects.get_project(v["PROJECT_ID"])
        require_role(project, self.user, "owner", "developer", "approver", "validator")
        if v["LIFECYCLE_STATUS"] == "RETIRED":
            raise ValueError("Retired model versions cannot be used for scoring.")
        pkg = self.registry.load_package(version_id)
        data = df.rename(columns={src: dst for dst, src in (column_map or {}).items() if src and src != dst})
        check = pkg.validate_input(data)
        if not check["ok"]:
            raise ValueError(f"Missing required columns: {', '.join(check['missing'])}")
        t = float(v["THRESHOLD"] if threshold is None else threshold)
        preds = pkg.predict(data, threshold=t)
        run_id = new_id("pr_")
        out = pd.concat([data.reset_index(drop=True), preds.reset_index(drop=True)], axis=1)
        out["PREDICTION_RUN_ID"] = run_id
        # snapshot of model inputs + scores for monitoring (bounded)
        snap = pd.concat([pkg.model_inputs(data).reset_index(drop=True),
                          pd.DataFrame({"__score": pkg.score_column(preds).to_numpy()})], axis=1)
        buf = io.BytesIO()
        snap.head(1_000_000).to_parquet(buf, index=False)
        uri = self.store.put_artifact(f"{v['PROJECT_ID']}/predictions/{run_id}.parquet", buf.getvalue())
        output_ref = None
        if save_table:
            output_ref = self._write_snowflake(out, safe_table_name(save_table))
        score = pkg.score_column(preds)
        summary = {"n": int(len(out)), "score_mean": float(score.mean()), "score_std": float(score.std()),
                   "validation": {k: check[k] for k in ("extra", "type_issues")}, "threshold": t}
        if pkg.problem_type == "binary_classification":
            summary["positive_rate"] = float((preds["PREDICTED_PROBABILITY"] >= t).mean())
        self.store.insert("PREDICTION_RUNS", {
            "PREDICTION_RUN_ID": run_id, "PROJECT_ID": v["PROJECT_ID"], "VERSION_ID": version_id, "MODEL_NAME": v["MODEL_NAME"],
            "VERSION": v["VERSION"], "INPUT_REF": input_ref, "OUTPUT_REF": output_ref, "N_ROWS": int(len(out)),
            "THRESHOLD": t, "ARTIFACT_URI": uri, "SUMMARY": summary, "CREATED_BY": self.user, "CREATED_AT": utcnow()})
        self.projects.audit("SCORE", "MODEL_VERSION", version_id, {"rows": len(out), "output": output_ref})
        return {"run_id": run_id, "predictions": out, "summary": summary, "output_ref": output_ref, "check": check}

    def _write_snowflake(self, df: pd.DataFrame, table: str) -> str:
        if self.store.backend != "snowflake":
            raise ValueError("Saving to Snowflake requires the Snowflake metadata backend.")
        from snowflake.connector.pandas_tools import write_pandas

        from config.settings import SF_DATABASE
        from services.snowflake_conn import get_connection

        df = df.copy()
        df.columns = [str(c).upper() for c in df.columns]
        ok, _, nrows, _ = write_pandas(get_connection(), df, table, database=SF_DATABASE, schema="PREDICTIONS",
                                       auto_create_table=True, overwrite=False, quote_identifiers=True)
        if not ok:
            raise RuntimeError("write_pandas reported a failure.")
        return f"{SF_DATABASE}.PREDICTIONS.{table}"

    def list_runs(self, version_id: Optional[str] = None, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
        versions = [self.registry.get_version(version_id)] if version_id else self.registry.list_versions(project_id)
        rows = self.store.select_in("PREDICTION_RUNS", "VERSION_ID", [v["VERSION_ID"] for v in versions])
        return sorted(rows, key=lambda r: str(r["CREATED_AT"]), reverse=True)

    def load_snapshot(self, prediction_run: Dict[str, Any]) -> pd.DataFrame:
        self.registry.get_version(prediction_run["VERSION_ID"])  # authorization
        return pd.read_parquet(io.BytesIO(self.store.get_artifact(prediction_run["ARTIFACT_URI"])))

    # ---- monitoring ----------------------------------------------------------------
    def monitor(self, version_id: str, current_run: Dict[str, Any], reference_run: Optional[Dict[str, Any]] = None,
                actuals: Optional[np.ndarray] = None, th: Optional[MonitorThresholds] = None,
                persist: bool = True) -> Dict[str, Any]:
        pkg = self.registry.load_package(version_id)
        cur = self.load_snapshot(current_run)
        ref = ref_scores = None
        if reference_run is not None:
            r = self.load_snapshot(reference_run)
            ref, ref_scores = r.drop(columns="__score"), r["__score"].to_numpy()
        report = run_monitor(pkg, cur.drop(columns="__score"), cur["__score"].to_numpy(), ref, ref_scores, actuals, th)
        report["reference"] = reference_run["PREDICTION_RUN_ID"] if reference_run else "training baseline"
        if persist:
            self._persist(version_id, current_run, report)
        return report

    def _persist(self, version_id: str, run: Dict[str, Any], report: Dict[str, Any]) -> None:
        v = self.registry.get_version(version_id)
        mid, now = new_id("mon_"), utcnow()
        base = {"MONITOR_ID": mid, "PROJECT_ID": v["PROJECT_ID"], "VERSION_ID": version_id,
                "PREDICTION_RUN_ID": run["PREDICTION_RUN_ID"], "MODEL_NAME": v["MODEL_NAME"], "VERSION": v["VERSION"],
                "PERIOD": f"{report['reference']} → {run['PREDICTION_RUN_ID']}", "CREATED_AT": now}
        rows = [{**base, "CATEGORY": "volume", "METRIC": "relative_change", "FEATURE": None,
                 "VALUE": float(report["volume"]["relative_change"]), "SEVERITY": report["volume"]["severity"], "DETAILS": report["volume"]},
                {**base, "CATEGORY": "prediction_drift", "METRIC": "psi", "FEATURE": None,
                 "VALUE": None if np.isnan(report["prediction"]["psi"]) else float(report["prediction"]["psi"]),
                 "SEVERITY": report["prediction"]["severity"], "DETAILS": report["prediction"]}]
        for r in report["drift"].to_dict("records"):
            rows.append({**base, "CATEGORY": "feature_drift", "METRIC": "psi", "FEATURE": r["feature"],
                         "VALUE": None if pd.isna(r["psi"]) else float(r["psi"]), "SEVERITY": r["severity"],
                         "DETAILS": {"p_value": r["p_value"], "test": r["test"], "missing_current": r["missing_current"]}})
        if report["performance"]:
            p = report["performance"]
            rows.append({**base, "CATEGORY": "performance", "METRIC": p["metric"], "FEATURE": None,
                         "VALUE": p["current"], "SEVERITY": p["severity"],
                         "DETAILS": {k: v for k, v in p.items() if k != "metrics"}})
        self.store.insert_many("MONITORING_RESULTS", rows)

    def alerts(self, project_id: Optional[str] = None) -> pd.DataFrame:
        versions = self.registry.list_versions(project_id)
        rows = self.store.select_in("MONITORING_RESULTS", "VERSION_ID", [v["VERSION_ID"] for v in versions])
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        return df[df.SEVERITY.isin(["warning", "critical"])].sort_values("CREATED_AT", ascending=False)

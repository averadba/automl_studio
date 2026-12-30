"""Executive, technical and validation reports rendered as HTML, Excel or PDF.

Every report states the exact model (experiment, run, registered version) it
describes and keeps cross-validation results separate from final holdout
test results. AI-generated text, when included, is labelled as such.
"""
from __future__ import annotations

import html
import io
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from config.settings import APP_NAME, APP_VERSION, PROBLEM_LABELS
from evaluation.metrics import metric_catalog
from validation.leakage import findings_df

Block = Union[str, pd.DataFrame]
KINDS = {"executive": "Executive summary", "technical": "Technical model report", "validation": "Model validation report"}


@dataclass
class Report:
    title: str
    subtitle: str
    sections: List[tuple] = field(default_factory=list)  # (heading, [blocks])

    def add(self, heading: str, *blocks: Block) -> None:
        self.sections.append((heading, [b for b in blocks if b is not None]))


def _metrics_table(run, problem_type: str) -> pd.DataFrame:
    cat = metric_catalog(problem_type)
    return pd.DataFrame({
        "Metric": [cat[m][0] for m in cat],
        "Cross-validation mean": [run.metrics["cv_mean"].get(m) for m in cat],
        "CV std": [run.metrics["cv_std"].get(m) for m in cat],
        "Final holdout test": [run.metrics["test"].get(m) for m in cat],
    }).round(4)


def build_report(kind: str, project: Dict[str, Any], result, run, version: Optional[Dict[str, Any]] = None,
                 validation: Optional[Dict[str, Any]] = None, evidence: Optional[Dict[str, Any]] = None,
                 importance: Optional[pd.DataFrame] = None, ai_text: Optional[str] = None) -> Report:
    cfg = result.config
    pcfg = project.get("CONFIG") or {}
    ident = (f"Project {project['NAME']} · experiment {result.experiment_id} · run {run.run_id} ({run.name})"
             + (f" · registered {version['MODEL_NAME']} v{version['VERSION']} [{version['LIFECYCLE_STATUS']}]" if version else
                " · not registered"))
    rep = Report(f"{KINDS[kind]}: {project['NAME']}", ident)
    rep.add("Model evaluated", f"This report describes {ident}. Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC "
            f"by {APP_NAME} {APP_VERSION}.")
    overview = pd.DataFrame([
        ("Problem type", PROBLEM_LABELS.get(cfg.problem_type)), ("Target", cfg.target),
        ("Positive class", str(cfg.positive_class) if cfg.positive_class is not None else "—"),
        ("Rows (after preparation)", f"{len(result.data):,}"), ("Training rows", f"{len(result.train_idx):,}"),
        ("Final holdout rows", f"{len(result.test_idx):,}"), ("Features", len(cfg.features)),
        ("Selected model", run.name), ("Decision threshold", getattr(run, "threshold", 0.5)),
        ("Calibration", getattr(run, "calibration", None) or "none")], columns=["Item", "Value"]).astype(str)
    metrics = _metrics_table(run, cfg.problem_type)
    m = cfg.metric
    if kind == "executive":
        rep.add("Business objective", pcfg.get("business_objective") or project.get("DESCRIPTION") or "Not documented.")
        rep.add("Dataset and model overview", overview)
        cv, test = run.metrics["cv_mean"].get(m), run.metrics["test"].get(m)
        rep.add("Key performance", f"Optimization metric {m}: cross-validation mean {cv:.4f}" if cv is not None else "",
                f"Final holdout test {m}: {test:.4f} (reported once; not used for model selection)." if test is not None else "",
                metrics)
        if ai_text:
            rep.add("Business implications (AI-generated interpretation — verify before use)", ai_text)
        rep.add("Important limitations", *_limitations(result, run))
    elif kind == "technical":
        rep.add("Experiment configuration", overview, pd.DataFrame(sorted(cfg.split.to_dict().items()), columns=["Split setting", "Value"]).astype(str))
        rep.add("Data preparation", "\n".join(f"- {s}" for s in result.prep.describe()))
        rep.add("Feature inventory", pd.DataFrame(sorted(result.feature_types.items()), columns=["Feature", "Type"]))
        board = result.leaderboard()
        cols = [c for c in ["rank", "model", "status", "kind", m, f"{m}_std", "train_seconds", "error"] if c in board.columns]
        rep.add("Algorithms evaluated (ranked on cross-validation)", board[cols].round(4))
        rep.add("Hyperparameters", pd.DataFrame(sorted((k, str(v)) for k, v in run.params.items()), columns=["Parameter", "Value"]))
        rep.add("Evaluation metrics", metrics)
        rep.add("Calibration and threshold", f"Calibration: {getattr(run, 'calibration', None) or 'none'}. "
                f"Decision threshold: {getattr(run, 'threshold', 0.5):.2f}. {getattr(run, 'notes', '') or ''}")
        if importance is not None:
            rep.add("Explainability (associations, not causal effects)", importance.head(20).round(5))
        if ai_text:
            rep.add("Documentation draft (AI-generated — verify before use)", ai_text)
        rep.add("Reproducibility", pd.DataFrame(sorted((k, str(v)) for k, v in result.environment.items()), columns=["Component", "Version"]),
                f"Random seed {cfg.split.seed}. Dataset snapshot and fitted pipeline are stored with the experiment artifact.")
    else:
        val = validation or {}
        rep.add("Validation status", f"Overall status: {val.get('STATUS', 'Not started')}. Validator: {val.get('VALIDATOR') or '—'}. "
                f"Model developer: {version.get('REGISTERED_BY') if version else '—'}.")
        if val.get("CHECKLIST"):
            rep.add("Independent review checklist", pd.DataFrame(val["CHECKLIST"])[["area", "item", "status", "comment"]])
        rep.add("Methodology", overview, "\n".join(f"- {s}" for s in result.prep.describe()))
        ev = evidence or {}
        if ev.get("stability"):
            rep.add("Stability", pd.DataFrame(sorted(ev["stability"].items()), columns=["Measure", "Value"]).astype(str))
        rep.add("Leakage assessment", findings_df(result.leakage))
        rep.add("Model performance — validation (cross-validation) vs final test", metrics)
        if val.get("FINDINGS"):
            rep.add("Findings", pd.DataFrame(val["FINDINGS"]))
        if val.get("NOTES"):
            rep.add("Validator notes", val["NOTES"])
        if ai_text:
            rep.add("Suggested review questions (AI-generated)", ai_text)
        rep.add("Limitations", *_limitations(result, run))
    return rep


def _limitations(result, run) -> List[str]:
    out = []
    lk = findings_df(result.leakage)
    n_pot = int((lk.status == "potential").sum())
    n_conf = int((lk.status == "confirmed").sum())
    if n_conf or n_pot:
        out.append(f"Leakage assessment: {n_conf} confirmed and {n_pot} potential findings require review.")
    if getattr(run, "kind", "base") == "tuned":
        out.append("Hyperparameters were tuned on training folds; the cross-validation estimate is optimistic.")
    out.append("Model outputs reflect statistical associations in historical data and do not establish causality.")
    out.append("Performance may degrade if the population or data-generating process changes; monitor in production.")
    out += [w for w in run.warnings]
    return out


# ---- renderers ------------------------------------------------------------------------

def to_html(rep: Report) -> str:
    parts = [f"<html><head><meta charset='utf-8'><title>{html.escape(rep.title)}</title><style>"
             "body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:24px auto;color:#1B2733}"
             "h1{color:#11567F}h2{border-bottom:1px solid #ddd;padding-bottom:4px;margin-top:28px}"
             "table{border-collapse:collapse;font-size:13px;margin:8px 0}td,th{border:1px solid #ddd;padding:4px 8px;text-align:left}"
             "th{background:#F4F7FA}.sub{color:#666}</style></head><body>",
             f"<h1>{html.escape(rep.title)}</h1><p class='sub'>{html.escape(rep.subtitle)}</p>"]
    for heading, blocks in rep.sections:
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        for b in blocks:
            if isinstance(b, pd.DataFrame):
                parts.append(b.to_html(index=False, escape=True, na_rep="—"))
            elif b:
                parts.append("".join(f"<p>{html.escape(line)}</p>" for line in str(b).split("\n") if line.strip()))
    parts.append("</body></html>")
    return "".join(parts)


def to_excel(rep: Report) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        summary = [(rep.title, ""), (rep.subtitle, "")]
        for heading, blocks in rep.sections:
            summary.append((heading, ""))
            summary += [("", str(b)) for b in blocks if not isinstance(b, pd.DataFrame)]
        pd.DataFrame(summary, columns=["Section", "Text"]).to_excel(w, sheet_name="Summary", index=False)
        n = 0
        for heading, blocks in rep.sections:
            for b in blocks:
                if isinstance(b, pd.DataFrame):
                    n += 1
                    name = f"{n:02d} " + "".join(c for c in heading if c.isalnum() or c == " ")[:26]
                    b.to_excel(w, sheet_name=name, index=False)
    return buf.getvalue()


def _latin(s: Any) -> str:
    text = str(s).replace("—", "-").replace("–", "-").replace("→", "->").replace("≥", ">=").replace("≤", "<=").replace("·", "|")
    return text.encode("latin-1", "replace").decode("latin-1")


def to_pdf(rep: Report) -> bytes:
    from fpdf import FPDF

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(True, margin=12)
    pdf.add_page()

    def text(h: float, s: str) -> None:
        pdf.multi_cell(0, h, s, new_x="LMARGIN", new_y="NEXT")

    pdf.set_font("Helvetica", "B", 15)
    text(8, _latin(rep.title))
    pdf.set_font("Helvetica", "", 8)
    text(4, _latin(rep.subtitle))
    for heading, blocks in rep.sections:
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 11)
        text(6, _latin(heading))
        for b in blocks:
            pdf.set_x(pdf.l_margin)
            if isinstance(b, pd.DataFrame):
                df = b.head(40).astype(str)
                ncol = min(len(df.columns), 7)
                df = df.iloc[:, :ncol]
                pdf.set_font("Helvetica", "", 7)
                with pdf.table(col_widths=tuple([1] * ncol), text_align="LEFT", line_height=4) as table:
                    table.row([_latin(c)[:40] for c in df.columns])
                    for row in df.itertuples(index=False):
                        table.row([_latin(v)[:60] for v in row])
                if len(b) > 40 or len(b.columns) > 7:
                    pdf.set_x(pdf.l_margin)
                    pdf.set_font("Helvetica", "I", 7)
                    text(4, "(table truncated in PDF; see Excel/HTML for full content)")
            elif b:
                pdf.set_font("Helvetica", "", 9)
                text(5, _latin(b))
    return bytes(pdf.output())

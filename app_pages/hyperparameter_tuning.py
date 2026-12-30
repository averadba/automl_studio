"""Hyperparameter tuning with random, grid or Bayesian (Optuna) search on training folds."""
import pandas as pd
import plotly.express as px
import streamlit as st

from components import state, ui
from evaluation.metrics import higher_is_better, metric_catalog
from modeling.catalog import CATALOG
from modeling.trainer import add_run
from tuning.tuner import SEARCH_SPACES, TuneConfig, tune

ui.page_header("Hyperparameter tuning", "Optimise hyperparameters on training folds; the final test set is never used.")
ui.require_project()
exp = ui.require_experiment()
cfg = exp.config
metrics = metric_catalog(cfg.problem_type)

run = ui.run_picker(exp, "Model to tune", key="tune_run",
                    where=lambda r: r.algorithm in SEARCH_SPACES and getattr(r, "kind", "base") in ("base", "imbalance"))
space = SEARCH_SPACES[run.algorithm]

c1, c2, c3, c4 = st.columns(4)
method = c1.selectbox("Method", ["optuna", "random", "grid"], format_func={"optuna": "Bayesian (Optuna TPE)",
                      "random": "Random search", "grid": "Grid search"}.__getitem__)
n_trials = c2.number_input("Trials", 2, 500, 25, help="For grid search: maximum grid points evaluated.")
folds = c3.number_input("CV folds", 2, 10, 3, help="Folds drawn from the training partition only.")
timeout = c4.number_input("Max minutes", 1, 240, 10)
c1, c2, c3 = st.columns(3)
metric = c1.selectbox("Optimization metric", list(metrics), index=list(metrics).index(cfg.metric), format_func=lambda m: metrics[m][0])
seed = c2.number_input("Random seed", 0, 1_000_000, cfg.split.seed)
prune = c3.toggle("Early stopping (prune weak trials)", True, disabled=method != "optuna",
                  help="Optuna median pruning stops trials whose running fold average falls behind.")
grid_points = st.slider("Grid points per numeric parameter", 2, 6, 3) if method == "grid" else 3

st.markdown("**Search space**")
space_df = pd.DataFrame([{"parameter": p, "type": s[0], "low": s[1] if s[0] != "cat" else None,
                          "high": s[2] if s[0] != "cat" else None, "log": bool(s[3]) if s[0] == "float" and len(s) > 3 else False,
                          "choices": ", ".join(map(str, s[1])) if s[0] == "cat" else "", "include": True}
                         for p, s in space.items()])
edited = st.data_editor(space_df, hide_index=True, key=f"space_{run.algorithm}", disabled=["parameter", "type"],
                        column_config={"low": st.column_config.NumberColumn(format="%.6g"),
                                       "high": st.column_config.NumberColumn(format="%.6g")})


def _parse_space(df: pd.DataFrame) -> dict:
    out = {}
    for r in df.itertuples():
        if not r.include:
            continue
        if r.type == "cat":
            vals = [v.strip() for v in str(r.choices).split(",") if v.strip()]
            out[r.parameter] = ("cat", [float(v) if v.replace(".", "", 1).isdigit() else v for v in vals])
        elif r.type == "int":
            out[r.parameter] = ("int", int(r.low), int(r.high))
        else:
            out[r.parameter] = ("float", float(r.low), float(r.high), bool(r.log))
        if r.type != "cat" and r.low >= r.high:
            raise ValueError(f"{r.parameter}: low must be below high.")
    return out


if st.button("Start tuning", type="primary", icon=":material/tune:"):
    try:
        sp = _parse_space(edited)
        bar = st.progress(0.0, text="Starting...")

        def on_trial(e):
            bar.progress(min(e["n"] / e["total"], 1.0), text=f"Trial {e['n']}/{e['total']}"
                         + (f" · score {e['score']:.4f}" if e["score"] is not None else " · pruned/failed"))

        with st.spinner("Searching..."):
            res = tune(exp, run, TuneConfig(method, int(n_trials), int(timeout * 60), int(folds), int(seed), metric, sp,
                                            grid_points, prune), on_trial)
        st.session_state["tune_result"] = res
        if res.run is not None:
            add_run(exp, res.run)
        state.persist_experiment()
        st.toast("Tuned model added to the leaderboard.", icon=":material/check:")
    except Exception as exc:  # noqa: BLE001
        ui.show_error(exc, "Check the search space bounds and the time budget.")

res = st.session_state.get("tune_result")
if res is not None and res.run is not None and res.run.base_run_id == run.run_id:
    label = metrics[res.metric][0]
    hib = higher_is_better(res.metric)
    tuned_cv = res.run.metrics["cv_mean"].get(res.metric)
    with st.container(horizontal=True):
        st.metric(f"Before tuning ({label}, CV)", ui.fmt_metric(res.baseline_score), border=True)
        st.metric(f"Best trial ({folds}-fold)", ui.fmt_metric(res.best_score), border=True)
        st.metric("Tuned model (experiment CV)", ui.fmt_metric(tuned_cv),
                  delta=None if tuned_cv is None or res.baseline_score is None else f"{tuned_cv - res.baseline_score:+.4f}",
                  delta_color="normal" if hib else "inverse", border=True)
        st.metric("Computational cost", f"{res.seconds:,.1f} s · {len(res.trials)} trials", border=True)
    st.caption(res.run.notes)
    trials = res.trials.copy()
    done = trials.dropna(subset=["score"])
    if len(done):
        done = done.assign(best_so_far=done.score.cummax() if hib else done.score.cummin())
        fig = px.scatter(done, x="trial", y="score", labels={"score": label}, title="Optimization history")
        fig.add_scatter(x=done.trial, y=done.best_so_far, mode="lines", name="Best so far")
        st.plotly_chart(fig, alt="Trial scores and best score so far")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Best hyperparameters**")
        st.json(res.best_params)
    with c2:
        if res.importance:
            imp = pd.DataFrame(list(res.importance.items()), columns=["parameter", "importance"])
            st.plotly_chart(px.bar(imp, x="importance", y="parameter", orientation="h", title="Parameter importance (fANOVA)"),
                            alt="Parameter importance from Optuna")
        else:
            st.caption("Parameter importance needs at least 4 completed trials and 2 parameters.")
    st.dataframe(trials, hide_index=True)
ui.explain("cv", "holdout")

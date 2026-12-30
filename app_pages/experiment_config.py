"""Experiment configuration: problem, target, features, splitting, metric and models."""
from datetime import datetime

import pandas as pd
import streamlit as st

from components import state, ui
from config.settings import CLASSIFICATION_TYPES, FUTURE_PROBLEM_TYPES, PROBLEM_LABELS, ProblemType
from evaluation.metrics import DEFAULT_METRIC, metric_catalog
from modeling import catalog
from modeling.splitting import SplitConfig
from modeling.trainer import ExperimentConfig

ui.page_header("Experiment configuration", "Define what to predict, how to validate and which algorithms to compare.")
ui.workflow_stepper("Setup")
project = ui.require_project()
df = ui.require_dataset()
prep = state.prep_config()
advanced = state.is_advanced()
pcfg = project.get("CONFIG") or {}
prev: ExperimentConfig | None = st.session_state.get("exp_config")

available_cols = [c for c in df.columns if c not in prep.exclude]
date_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def _suggest_problem(s: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(s) and s.nunique() > 15:
        return ProblemType.REGRESSION
    return ProblemType.BINARY if s.nunique() == 2 else ProblemType.MULTICLASS


with st.container(border=True):
    st.markdown("**Problem definition**")
    c1, c2 = st.columns(2)
    default_target = prev.target if prev else pcfg.get("target")
    target = c1.selectbox("Target variable", available_cols,
                          index=available_cols.index(default_target) if default_target in available_cols else len(available_cols) - 1)
    suggested = _suggest_problem(df[target])
    types = list(PROBLEM_LABELS)
    problem = c2.selectbox("Problem type", types, index=types.index(prev.problem_type if prev and prev.target == target else suggested),
                           format_func=lambda k: PROBLEM_LABELS[k], help=f"Suggested from the target: {PROBLEM_LABELS[suggested]}. "
                           f"Planned future types: {', '.join(FUTURE_PROBLEM_TYPES)}.")
    positive = None
    if problem == ProblemType.BINARY:
        classes = sorted(df[target].dropna().unique().tolist(), key=str)
        if len(classes) != 2:
            st.error(f"Binary classification needs exactly 2 classes; `{target}` has {len(classes)}.")
            st.stop()
        guess = pcfg.get("positive_class")
        idx = [str(c) for c in classes].index(str(guess)) if guess is not None and str(guess) in map(str, classes) else 1
        positive = st.segmented_control("Positive class", classes, default=classes[idx], required=True,
                                        help="The outcome of interest. Probabilities and metrics refer to this class.")
        counts = df[target].value_counts(normalize=True)
        st.caption(f"Positive rate: {counts.get(positive, 0):.1%}")
    features = st.multiselect("Features", [c for c in available_cols if c != target],
                              default=[f for f in (prev.features if prev else available_cols) if f in available_cols and f != target],
                              help="Variables excluded in Data preparation are not listed.")

mode = st.segmented_control("Experiment mode", ["quick", "standard", "advanced"], default=prev.mode if prev else "standard",
                            format_func=str.title, required=True,
                            help="Quick: 4 fast algorithms, 3 folds. Standard: broad comparison with 5-fold CV. "
                                 "Advanced: full control over models and validation.")

with st.container(border=True):
    st.markdown("**Data splitting and validation**")
    is_clf = problem in CLASSIFICATION_TYPES
    strategies = ["stratified", "random", "group", "time"] if is_clf else ["random", "group", "time"]
    c1, c2, c3 = st.columns(3)
    strategy = c1.selectbox("Split strategy", strategies, help="How the final holdout test set (and CV folds) are formed. "
                            "Group keeps each entity in one partition; time trains on the past and tests on the future.")
    test_size = c2.slider("Final test size", 0.05, 0.5, 0.2, 0.05,
                          help="Held out until the end; never used for ranking, tuning, calibration or thresholds.")
    seed = c3.number_input("Random seed", 0, 1_000_000, 42)
    c1, c2, c3 = st.columns(3)
    validation = c1.selectbox("Validation scheme", ["cv", "holdout"], format_func=lambda v: {"cv": "Cross-validation", "holdout": "Validation holdout"}[v],
                              disabled=not advanced and mode != "advanced")
    folds = c2.number_input("CV folds", 2, 20, 3 if mode == "quick" else 5, disabled=validation != "cv")
    val_size = c3.slider("Validation size (of training)", 0.1, 0.4, 0.2, 0.05, disabled=validation != "holdout")
    group_col = time_col = None
    if strategy == "group":
        group_col = st.selectbox("Grouping identifier", [c for c in df.columns if c != target])
    if strategy == "time":
        if not date_cols:
            st.error("No datetime columns detected. Cast a column to datetime in Data preparation.")
            st.stop()
        time_col = st.selectbox("Time column", date_cols)
    ui.explain("holdout", "cv", "stratified", "group", "time")

entity_col = obs_col = event_col = cutoff = horizon = None
if advanced or mode == "advanced":
    with st.expander("Leakage prevention settings", icon=":material/shield:"):
        others = [None] + [c for c in df.columns if c != target]
        fmt = lambda c: "— none —" if c is None else c  # noqa: E731
        c1, c2 = st.columns(2)
        entity_col = c1.selectbox("Entity identifier", others, format_func=fmt, help="Checks entity overlap between partitions.")
        obs_col = c2.selectbox("Observation date column", [None] + date_cols, format_func=fmt,
                               help="Date at which the prediction is made; date features later than this are flagged.")
        event_col = c1.selectbox("Target event date column", [None] + date_cols, format_func=fmt)
        horizon = c2.text_input("Prediction horizon", pcfg.get("prediction_horizon", ""))
        use_cutoff = st.toggle("Feature availability cutoff date")
        cutoff = str(st.date_input("Cutoff", datetime.today())) if use_cutoff else None

with st.container(border=True):
    st.markdown("**Optimization and models**")
    metrics = metric_catalog(problem)
    metric_keys = list(metrics)
    c1, c2 = st.columns(2)
    metric = c1.selectbox("Optimization metric", metric_keys, index=metric_keys.index(DEFAULT_METRIC[problem]),
                          format_func=lambda m: metrics[m][0], help="Models are ranked by this metric on validation folds.")
    budget = c2.number_input("Maximum training time (minutes)", 1, 240, 10 if mode == "quick" else 30,
                             help="Models not started before the budget expires are skipped (a running model is not interrupted).")
    preset = catalog.preset_models(mode, problem, len(df))
    specs = {s.key: s for s in catalog.models_for(problem)}
    if mode == "quick":
        models = preset
        st.caption("Models: " + ", ".join(specs[k].name for k in models if k in specs))
    else:
        models = st.multiselect("Models", list(specs), default=[k for k in preset if k in specs], format_func=lambda k: specs[k].name,
                                help="The baseline model is always included.")
    for note in catalog.recommendation_notes(problem, len(df)):
        st.caption(f":material/info: {note}")
    imbalance = "none"
    if is_clf and (advanced or mode == "advanced"):
        from modeling.imbalance import LABELS as IMB_LABELS, METHODS as IMB_METHODS

        imbalance = st.selectbox("Class imbalance handling", IMB_METHODS, format_func=lambda m: IMB_LABELS[m],
                                 help="Resampling is applied only inside training folds (never to validation or test data). "
                                      "Compare strategies afterwards in Class imbalance.")

name = st.text_input("Experiment name", f"{target} · {mode} · {datetime.now():%Y-%m-%d %H:%M}")
if st.button("Save configuration", type="primary", icon=":material/save:"):
    if not features:
        st.error("Select at least one feature.")
    else:
        split = SplitConfig(strategy=strategy, test_size=float(test_size), validation=validation, validation_size=float(val_size),
                            cv_folds=int(folds), group_col=group_col, time_col=time_col, seed=int(seed))
        st.session_state["exp_config"] = ExperimentConfig(
            name=name, problem_type=problem, target=target, features=features, models=models, split=split, metric=metric,
            positive_class=positive, mode=mode, imbalance=imbalance, max_total_seconds=int(budget * 60),
            entity_col=entity_col, observation_date_col=obs_col, target_event_date_col=event_col,
            prediction_horizon=horizon, cutoff_date=cutoff)
        st.toast("Experiment configuration saved.", icon=":material/check:")
if st.session_state.get("exp_config") is not None:
    st.page_link("app_pages/model_training.py", label="Continue to model training", icon=":material/arrow_forward:")

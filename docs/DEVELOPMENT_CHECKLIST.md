# Development checklist

Legend: [x] done and verified · [~] implemented, verification pending · [ ] pending

Verification key: **U** unit/integration tests (pytest) · **UI** AppTest workflow · **SF** live Snowflake test

## Phase 1 — Functional MVP

| Area | Status | Evidence |
| --- | --- | --- |
| Environment inspection, Snowflake schema & installer | [x] | `sql/01_setup.sql`, `sql/02_phase2_5.sql` applied to `AUTOML_STUDIO_DEV` (SF) |
| Layout, navigation, Beginner/Advanced mode, themes | [x] | UI |
| Project workspace (create/open/edit/duplicate/archive, access control) | [x] | U, UI |
| Data import (demo, files, Snowflake tables/views, read-only SQL, sampling) | [x] | U, UI |
| Data profiling and EDA | [x] | UI |
| Data preparation (all listed transforms, held-out preview) | [x] | U, UI |
| Experiment configuration, splitting and leakage prevention | [x] | U, UI |
| Model training (14 classification + 13 regression algorithms) | [x] | U, UI |
| Leaderboard, evaluation, experiment history | [x] | U, UI |

## Phase 2 — Advanced modeling

| Area | Status | Evidence |
| --- | --- | --- |
| Class imbalance: none, class weights, random over/undersampling, SMOTE, SMOTENC | [x] | U (resampling only on training folds; validation/test sizes unchanged), UI |
| Original vs adjusted distributions; strategy comparison on OOF metrics | [x] | UI |
| Hyperparameter tuning: random, grid, Optuna TPE with pruning; editable search spaces | [x] | U (test set never in tuning folds), UI |
| Optimization history, best params, trial table, parameter importance, before/after, cost | [x] | UI |
| Threshold optimization: slider 0–1 by 0.01, live metrics/confusion matrix, costs, capacity | [x] | U (matches independent confusion matrices), UI |
| Recommended thresholds: max F1/F-beta, min precision/recall, Youden, min cost, capacity | [x] | U |
| Threshold saved with model and used for binary decisions | [x] | U, UI |
| Calibration: sigmoid / isotonic with independent internal folds; curves, Brier, log loss | [x] | U (isotonic improves NB Brier), UI |
| SHAP (tree / linear / permutation explainers), beeswarm, mean abs SHAP, waterfall | [x] | U, UI |
| Permutation importance, native importance, PDP and ICE | [x] | U, UI |
| Output-scale labelling; calibrated models explained via the uncalibrated base | [x] | U |
| What-if analysis with immutable/identifier protection and saved scenarios | [x] | U, UI |

## Phase 3 — Governance

| Area | Status | Evidence |
| --- | --- | --- |
| Experiment tracking incl. derived runs; compare / duplicate / reload | [x] | U, UI |
| Model validation workspace: evidence, stability, leakage, CV vs holdout, checklist with 5 statuses | [x] | U, UI |
| Subgroup performance and fairness disparities with sample-size flags | [x] | U |
| Developer / validator / approver roles with separation of duties | [x] | U (developer cannot validate or approve own model) |
| Application model registry: versions, schemas, threshold, calibration, metrics, tags, history | [x] | U, UI |
| Lifecycle Development → Pending validation → Validated → Approved → Production → Retired | [x] | U |
| Champion / challenger designation, version comparison | [x] | U |
| Snowflake Model Registry logging (custom model, pinned dependencies) | [~] | Implemented; live test `tests/test_snowflake_integration.py` requires an interactive Snowflake login |
| Reports: executive, technical, validation in HTML / Excel / PDF | [x] | U, UI |

## Phase 4 — Operationalization

| Area | Status | Evidence |
| --- | --- | --- |
| Batch predictions: file or Snowflake input, column mapping, schema validation | [x] | U, UI |
| Same fitted preprocessing/calibration/threshold; probability, class, threshold, version, timestamp | [x] | U (scores equal pipeline output; package reproduces test predictions) |
| Save to Snowflake (`AUTOML_STUDIO_DEV.PREDICTIONS`), CSV/Excel download | [~] | Download verified (UI); Snowflake write requires the Snowflake backend + live login |
| Warehouse-native scoring with a logged registry version | [~] | Implemented; covered by the live integration test |
| Monitoring: volume, schema, missingness, PSI, KS / chi-square, prediction drift | [x] | U, UI |
| Performance and calibration when outcomes are available; target drift | [x] | U |
| Reference = training baseline, previous or any scoring period; configurable thresholds | [x] | U, UI |
| Data drift vs performance deterioration kept separate; no automatic retraining | [x] | U |

## Phase 5 — AI integration

| Area | Status | Evidence |
| --- | --- | --- |
| Cortex AI assistant (chat + 10 task presets) grounded in computed results | [x] | U (guardrails); AI_COMPLETE verified via SQL in this account (claude-sonnet-4-6, llama3.3-70b) |
| AI interpretations in explainability, validation and reports (labelled) | [x] | UI (disabled state); live call requires Snowflake backend |
| Numeric hallucination check against computed context | [x] | U |
| No raw rows sent; context declared as untrusted data; opt-in consent setting | [x] | U |

## Pending / known limitations

- Live Snowflake integration tests (registry logging, warehouse scoring, Cortex through the app, write_pandas) need a non-interactive credential (key pair / PAT) or a manual run: `AUTOML_SF_INTEGRATION=1 pytest tests/test_snowflake_integration.py`.
- Training, tuning and explanation run in the app process (≤ 1M rows); Snowflake ML Jobs for very large data are not implemented.
- Internal calibration folds do not respect groups for group-based splits (warning shown).

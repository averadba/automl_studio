# Architecture

## Environment findings (2026-12-30)

| Area | Finding | Consequence |
| --- | --- | --- |
| Local Python | Base Anaconda is Python 3.8 / Streamlit 1.11 (no `st.navigation`) | Dedicated `automl_studio` conda env, Python 3.11 |
| Packages | Streamlit 1.69, sklearn 1.9, xgboost 3.2, lightgbm 4.7, catboost 1.2, shap 0.51, optuna 5.1, imblearn, snowflake-ml-python 2.12 installed | All requested algorithms available |
| Snowflake | Account on AWS us-east-2, X-Small warehouses, Anaconda channel offers the same stack | Code is compatible with Snowflake runtimes |
| Auth | Local connection uses browser SSO; Windows Credential Manager rejects the SSO token cache | Do not install `keyring` locally; use key-pair/PAT for deployments |
| Deployment target | Streamlit Community Cloud | Credentials via `st.secrets`, identity via `st.login`, persistence in Snowflake |

## Layers

| Layer | Modules | Depends on Streamlit? |
| --- | --- | --- |
| UI | `app.py`, `app_pages/*`, `components/*` | yes |
| Services (persistence, auth, Snowflake) | `services/*` | only for `st.secrets` / `st.user` / connection cache |
| Domain logic | `data`, `profiling`, `preprocessing`, `modeling`, `evaluation`, `validation` | no |

Domain modules are pure Python and covered by plain pytest; UI is covered by AppTest.

## Data flow

```
source (demo | file | Snowflake table/view | read-only SQL)
  └─ bounded load (push-down filters + random/stratified/temporal sampling in Snowflake)
       └─ dataset snapshot (parquet artifact + DATASETS row)
            └─ profile (flags only)
            └─ PrepConfig ──┐
            └─ ExperimentConfig ─┴─ trainer.prepare_experiment
                   deterministic ops → drop missing target → encode target (positive=1)
                   → holdout split (train | test) → leakage assessment
               trainer._train_one (per model, failures isolated)
                   CV/holdout folds within train: clone(Pipeline[prep, model]).fit → OOF predictions
                   refit on train → train/test predictions → metrics
               ExperimentResult → EXPERIMENTS / EXPERIMENT_RUNS / MODEL_* rows + joblib artifact
```

## Metadata model (`AUTOML_STUDIO_DEV.APP`)

| Table | Key | Purpose |
| --- | --- | --- |
| PROJECTS | PROJECT_ID | Owner, members (ARRAY), status, CONFIG (objective, target, horizon, preferred models) |
| DATASETS | DATASET_ID → PROJECT_ID | Source reference, schema, snapshot info incl. artifact URI, seed, filters, query hash |
| EXPERIMENTS | EXPERIMENT_ID → PROJECT_ID | Full config (experiment + preprocessing), environment versions, artifact URI, best run |
| EXPERIMENT_RUNS | RUN_ID → EXPERIMENT_ID | Algorithm, status, error, timings |
| MODEL_METRICS | RUN_ID, PARTITION, METRIC | Partitions: `cv_mean`, `cv_std`, `oof`, `train`, `test`, `timing` |
| MODEL_PARAMETERS | RUN_ID, PARAM | Hyperparameters |
| MODEL_FEATURES | RUN_ID, FEATURE | Feature inventory and types |
| AUDIT_LOGS | EVENT_ID | Every create/update with user and details |
| MODEL_VALIDATIONS, MODEL_VERSIONS, PREDICTION_RUNS, MONITORING_RESULTS, USER_SETTINGS | — | Created now, used from Phase 3/4 |

Artifacts: `@AUTOML_STUDIO_DEV.APP.ARTIFACTS/<project_id>/{datasets,experiments}/...` (SSE-encrypted).

## Security

- No credentials in code; `st.secrets` or local connection files only.
- Identifiers interpolated into SQL pass through `quote_ident`; all values are bind parameters; filter
  operators are whitelisted; custom SQL must be a single read-only `SELECT`/`WITH` statement (defence in
  depth — the app role should also be read-only on source data).
- Metadata store table/column names come from a static whitelist.
- Authorization in the service layer: readers = owner + members; writers = owner. Datasets and experiments
  are authorized through their project. Artifact paths are confined to the store root/stage.
- Per-user data lives only in `st.session_state`; cross-session caches hold only connections and object
  listings.
- Imported column names are sanitized; dataset content is never executed or sent to AI services.

## Compute considerations

- In-process training cost ≈ models × (folds + 1) fits. Quick mode: 4 models × 4 fits; Standard: ~10 × 6.
- Above 50k rows, models with super-linear cost (SVM, KNN, sklearn GradientBoosting) are not preselected.
- Snowflake sampling queries scan the source once; `ORDER BY RANDOM()` sorts the filtered set — on very
  large tables prefer filters or `SAMPLE` clauses (planned) and an appropriately sized warehouse.
- Extension point for Snowflake-native training: `modeling.trainer.run_experiment` is a pure function of
  (DataFrame, configs) and can be submitted as an ML Job on a compute pool without UI changes.

## Extending

- New algorithm: add a `ModelSpec` to `modeling/catalog.py`.
- New problem type: add to `config.settings.ProblemType`, a metric set in `evaluation/metrics.py`, an output
  mapping in `trainer.predict_output`, and catalog entries.
- New module page: add a script in `app_pages/` and register it in `app.py`.

## Phases 2-5 design

| Concern | Design |
| --- | --- |
| Derived runs | Tuned, calibrated and imbalance variants are `RunResult`s with `kind` and `base_run_id`, evaluated by the same `trainer.evaluate_template` (CV on training folds, refit, score test) and appended to the experiment; `ProjectService.sync_experiment` persists new runs. |
| Imbalance | `modeling.imbalance.build_model_pipeline` returns an imblearn `Pipeline([PrepStep, sampler, model])`; samplers run only in `fit`. SMOTENC uses a `FrameImputer` first so categorical columns stay visible. |
| Tuning | `tuning.tuner.tune`: random, grid or Optuna TPE with median pruning across folds. All trials are recorded in one Optuna study (parameter importance for every method). |
| Thresholds | `threshold.optimizer` computes the full 0.00-1.00 table from out-of-fold probabilities; the chosen value is stored on the run and copied into the registered package. |
| Calibration | `CalibratedClassifierCV(cv=k)` wrapped in the outer CV, so calibrators never see their own training predictions and OOF metrics are honest. |
| Explainability | SHAP explainer chosen per model (tree / linear / permutation) on the transformed matrix; output scale is reported. Calibrated models are explained through the uncalibrated base. |
| Scoring package | `registry.package.ScoringPackage`: deterministic ops + fitted pipeline + class mapping + threshold + schemas + training baseline sample. Imports only `preprocessing`, so it is also shipped to Snowflake as a custom model (`registry.sf_model.StudioModel`) with exact dependency pins. |
| Lifecycle | `registry.service.TRANSITIONS` defines allowed moves per role; `INDEPENDENT` states require an actor different from the registering developer; production needs explicit confirmation; `HISTORY` keeps every action. |
| Monitoring | `monitoring.drift.run_monitor` compares a prediction run snapshot with the training baseline or another run: PSI, KS / chi-square, missingness, schema, volume, prediction drift; performance only when outcomes are supplied. |
| AI | `ai.assistant` builds aggregated context, wraps it as untrusted data, calls `AI_COMPLETE` with bind parameters and verifies every number in the answer against the context. |

New tables/columns: see `sql/02_phase2_5.sql` (MODEL_VERSIONS, MODEL_VALIDATIONS, PREDICTION_RUNS, MONITORING_RESULTS extended; `AUTOML_STUDIO_DEV.PREDICTIONS` schema for scored outputs).

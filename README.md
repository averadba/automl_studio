# AutoML Studio

A modular, low-code machine learning workbench built with Streamlit and integrated with Snowflake. It covers
the full model lifecycle: data import, profiling, leakage-safe preprocessing, multi-algorithm training, class
imbalance, tuning, threshold optimization, calibration, explainability and what-if analysis, independent
validation, a governed model registry, reports, batch predictions, drift monitoring and a grounded Cortex AI assistant.

> **Status: Phases 1–5 implemented.** Items whose live Snowflake verification is still pending are marked in
> [docs/DEVELOPMENT_CHECKLIST.md](docs/DEVELOPMENT_CHECKLIST.md).

## Quick start

```powershell
conda env create -f environment.yml      # or: conda create -n automl_studio python=3.11; pip install -r requirements.txt
conda activate automl_studio
streamlit run app.py
```

Open the app, choose a demo dataset on **Home → Quick start with a demo**, and follow the guided workflow:
Import → Prepare → Setup → Train → Evaluate → Validate → Register → Predict → Monitor.

### Governance roles

The project owner is developer and admin. In **Project workspace → Governance roles** the owner assigns
`validator` and `approver` roles to members. The registering developer can never validate or approve their
own version, and production promotion needs explicit confirmation by an approver. For local testing without
sign-in, **Settings → Act as another user** switches identity (hidden when authentication is configured).

### AI assistant

Off by default. Enable it in **Settings** (Snowflake backend + `SNOWFLAKE.CORTEX_USER`). Only aggregated
results are sent to `AI_COMPLETE`; every number in a response is checked against the computed results, and
unmatched numbers are flagged.

### Metadata storage

| Backend | When | Where |
| --- | --- | --- |
| Snowflake | A connection is configured and `AUTOML_STUDIO_DEV.APP` is installed | Tables + `@ARTIFACTS` stage |
| Local | Fallback, or `AUTOML_STORAGE=local` | `.local_store/` (SQLite + artifact files) |

Install the Snowflake schema once (idempotent; touches only `AUTOML_STUDIO_DEV`):

```powershell
python -m scripts.install            # uses your default ~/.snowflake connection
```

or use **Settings → Snowflake installation**. Scripts: [sql/01_setup.sql](sql/01_setup.sql) and
[sql/02_phase2_5.sql](sql/02_phase2_5.sql) (additive columns, `PREDICTIONS` schema, Cortex grant).

### Configuration (environment variables)

| Variable | Purpose | Default |
| --- | --- | --- |
| `AUTOML_STORAGE` | `auto`, `snowflake` or `local` | `auto` |
| `AUTOML_SF_CONNECTION` | Named connection in `~/.snowflake/connections.toml` | default connection |
| `AUTOML_SF_WAREHOUSE` | Warehouse to use when the connection has none | — |
| `AUTOML_SF_DATABASE` / `AUTOML_SF_SCHEMA` | Metadata location | `AUTOML_STUDIO_DEV` / `APP` |
| `AUTOML_LOCAL_STORE` | Local store directory | `./.local_store` |
| `AUTOML_USER` | Identity when no sign-in is configured (local dev) | Snowflake/OS user |

## Deploying to Streamlit Community Cloud

1. Push the repository (`.streamlit/secrets.toml` and `.local_store/` are git-ignored).
2. Set the app's Python version to 3.11 and entrypoint to `app.py`; `requirements.txt` is picked up automatically.
3. Paste secrets based on [.streamlit/secrets.toml.example](.streamlit/secrets.toml.example): a Snowflake
   **service user** with the least-privilege `AUTOML_STUDIO_APP` role (key-pair or PAT auth).
4. **Configure `[auth]`** (OIDC) so each visitor signs in; the app then gates on `st.login` and uses
   `st.user.email` as the identity for project ownership and access checks. Without `[auth]` every visitor
   shares one identity, so do not deploy publicly without it.
5. Community Cloud's filesystem is ephemeral: use the Snowflake backend for persistence.
6. The service role also needs `SELECT` on any source tables users should import; grant it explicitly.

## Architecture

```
app.py                 entrypoint: page config, sign-in gate, grouped st.navigation, sidebar context
app_pages/             one script per module (UI only)
components/            session state wiring, shared UI blocks, glossary of statistical concepts
config/settings.py     constants and env-driven configuration
services/              Snowflake connection, metadata store (Snowflake | SQLite), auth, project services
data/                  file/Snowflake loaders with push-down sampling; synthetic demo datasets
profiling/             dataset and variable profiling, issue flags
preprocessing/         PrepConfig, custom transformers, sklearn pipeline builder
modeling/              algorithm catalog, splitting/CV, imbalance pipelines, experiment trainer
tuning/                random / grid / Optuna search on training folds
threshold/             threshold metrics, business costs, recommendations
calibration/           sigmoid / isotonic calibration with nested folds
explainability/        SHAP, permutation/native importance, PDP/ICE, what-if
evaluation/            metrics and Plotly chart builders
validation/            leakage assessment, validation workspace, subgroup/fairness analysis
registry/              scoring package, governed registry service, Snowflake Model Registry integration
monitoring/            drift statistics, batch scoring service, monitoring persistence
reporting/             executive / technical / validation reports (HTML, Excel, PDF)
ai/                    grounded Cortex AI_COMPLETE assistant with numeric verification
scripts/install.py     Snowflake installer (applies every sql/*.sql)
sql/                   database, role, stage, metadata tables and migrations
tests/                 unit, integration (opt-in Snowflake) and AppTest UI tests
docs/                  architecture notes and development checklist
```

Details, data model and design decisions: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

### Leakage-prevention guarantees (tested)

- Deterministic row-wise operations (exclude, rename, cast, de-duplicate, engineered features) run before
  splitting; **every learned step runs inside a sklearn `Pipeline`** refitted on each training fold.
- The final holdout test set is carved out first and is used only to report final metrics; ranking uses
  cross-validation/validation metrics.
- Binary decisions use the explicit positive-class probability column and a threshold, never `predict()`.
- Group and time-based splits keep entities and time order separated in both the holdout and CV folds.
- Resampling (SMOTE etc.) runs inside an imblearn pipeline, so only training folds are resampled.
- Tuning, thresholds and calibration use training folds / out-of-fold predictions only; the final test set is
  reported, never used for selection.
- Registered packages reproduce the experiment's test predictions exactly and are reused for batch scoring.

## Testing

```powershell
pytest tests                                                   # 121 tests: unit + AppTest UI workflows
$env:AUTOML_SF_INTEGRATION="1"; pytest tests/test_snowflake_integration.py   # live Snowflake (interactive login)
```

## Known limitations

- Training, tuning and SHAP run in the Streamlit process (in-memory, up to 1M rows; Snowflake sources are
  sampled in the warehouse first). Batch scoring of full tables can run in Snowflake via a logged registry version.
- The time budget is checked between models, folds and trials; a fit already in progress is not interrupted.
- Internal calibration folds do not respect groups under group-based splits (the app warns).
- Experiment artifacts store the prepared dataset with the fitted pipelines for reproducible evaluation;
  large experiments produce large artifacts.
- Snowflake Model Registry logging and warehouse scoring are implemented but their live test needs a
  non-interactive credential or a manual run (see the checklist).

"""End-to-end training tests, including leakage-safety guarantees."""
import io

import joblib
import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from config.settings import ProblemType
from modeling import catalog
from modeling.splitting import SplitConfig
from modeling.trainer import ExperimentConfig, predict_output, run_experiment
from preprocessing.pipeline import PrepConfig

FIT_LOG: list = []


class SpyClassifier(BaseEstimator, ClassifierMixin):
    """Records the row index of every dataset it is fitted on."""

    def fit(self, X, y):
        FIT_LOG.append(np.asarray(getattr(X, "index", range(len(X)))))
        self.classes_ = np.unique(y)
        self.p_ = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p_), np.full(len(X), self.p_)])


class Boom(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        raise RuntimeError("intentional failure")


@pytest.fixture
def extra_models(monkeypatch):
    specs = dict(catalog.CATALOG)
    specs["spy"] = catalog.ModelSpec("spy", "Spy", catalog.CLF, lambda s, b: SpyClassifier())
    specs["boom"] = catalog.ModelSpec("boom", "Boom", catalog.CLF, lambda s, b: Boom())
    monkeypatch.setattr("modeling.trainer.CATALOG", specs)
    FIT_LOG.clear()


def _cfg(df, models, **kw):
    feats = [c for c in df.columns if c not in ("churned", "customer_id")]
    return ExperimentConfig("t", ProblemType.BINARY, "churned", feats, models, positive_class=1,
                            split=SplitConfig("stratified", 0.25, cv_folds=3), **kw)


def test_test_set_never_used_for_fitting(churn_df, extra_models):
    # preprocessing passthrough of the index requires a DataFrame -> the spy sees the transformed array,
    # so we verify through the trainer's split bookkeeping and the spy's fit sizes instead.
    result = run_experiment(churn_df, _cfg(churn_df, ["spy"]), PrepConfig())
    n_train = len(result.train_idx)
    sizes = [len(ix) for ix in FIT_LOG]
    assert max(sizes) == n_train  # the final refit uses exactly the training partition
    assert all(s < n_train for s in sizes[:-1])  # fold fits use subsets of training rows
    assert not set(result.train_idx) & set(result.test_idx)


def test_preprocessing_statistics_come_from_training_partition(churn_df):
    result = run_experiment(churn_df, _cfg(churn_df, ["logreg"]), PrepConfig(numeric_imputer="mean", scaler="standard"))
    run = next(r for r in result.runs if r.algorithm == "logreg")
    num_pipe = run.pipeline.named_steps["prep"].named_steps["columns"].named_transformers_["num"]
    cols = result.feature_groups["numeric"]
    train_means = result.data.iloc[result.train_idx][cols].mean().to_numpy()
    full_means = result.data[cols].mean().to_numpy()
    assert np.allclose(num_pipe.named_steps["impute"].statistics_, train_means)
    assert not np.allclose(train_means, full_means)


def test_failure_isolated_and_baseline_always_included(churn_df, extra_models):
    result = run_experiment(churn_df, _cfg(churn_df, ["boom", "logreg"]), PrepConfig())
    status = {r.algorithm: r.status for r in result.runs}
    assert status["boom"] == "FAILED" and status["logreg"] == "COMPLETED" and status["dummy_clf"] == "COMPLETED"
    assert result.status == "COMPLETED" and result.best_run_id is not None


def test_ranking_uses_validation_not_test(churn_df):
    result = run_experiment(churn_df, _cfg(churn_df, ["logreg", "rf_clf"]), PrepConfig())
    board = result.leaderboard()
    vals = board["roc_auc"].dropna().tolist()
    assert vals == sorted(vals, reverse=True)
    assert result.best_run_id == board.iloc[0]["run_id"]


def test_positive_class_probability_column(churn_df):
    result = run_experiment(churn_df, _cfg(churn_df, ["logreg"]), PrepConfig())
    run = next(r for r in result.runs if r.algorithm == "logreg")
    X = result.data[result.config.features].iloc[result.test_idx]
    p = predict_output(run.pipeline, X, ProblemType.BINARY)
    proba = run.pipeline.predict_proba(X)
    assert np.allclose(p, proba[:, list(run.pipeline.classes_).index(1)])
    # positives should receive higher scores on average
    y = result.y[result.test_idx]
    assert p[y == 1].mean() > p[y == 0].mean()


def test_serialization_reproduces_predictions(churn_df):
    result = run_experiment(churn_df, _cfg(churn_df, ["hgb_clf"]), PrepConfig())
    buf = io.BytesIO()
    joblib.dump(result, buf)
    restored = joblib.load(io.BytesIO(buf.getvalue()))
    run, run2 = (next(r for r in res.runs if r.algorithm == "hgb_clf") for res in (result, restored))
    X = result.data[result.config.features].iloc[result.test_idx]
    assert np.allclose(predict_output(run.pipeline, X, ProblemType.BINARY),
                       predict_output(run2.pipeline, X, ProblemType.BINARY), atol=1e-12)


def test_regression_and_time_budget(sales_df):
    feats = [c for c in sales_df.columns if c != "weekly_sales"]
    cfg = ExperimentConfig("r", ProblemType.REGRESSION, "weekly_sales", feats, ["ridge", "rf_reg"],
                           split=SplitConfig("time", 0.2, time_col="week_start", cv_folds=3), max_total_seconds=0)
    result = run_experiment(sales_df, cfg, PrepConfig())
    assert all(r.status == "SKIPPED" for r in result.runs)
    cfg.max_total_seconds = 600
    result = run_experiment(sales_df, cfg, PrepConfig())
    ridge = next(r for r in result.runs if r.algorithm == "ridge")
    assert ridge.status == "COMPLETED" and ridge.metrics["cv_mean"]["r2"] > 0.5


def test_multiclass(patient=None):
    from data.synthetic import patient_segments
    df = patient_segments(n=600)
    feats = [c for c in df.columns if c not in ("care_pathway", "patient_ref")]
    cfg = ExperimentConfig("m", ProblemType.MULTICLASS, "care_pathway", feats, ["logreg"],
                           split=SplitConfig("stratified", 0.2, cv_folds=3))
    result = run_experiment(df, cfg, PrepConfig())
    run = next(r for r in result.runs if r.algorithm == "logreg")
    assert run.test_pred.shape == (len(result.test_idx), 3)
    assert np.allclose(run.test_pred.sum(axis=1), 1)

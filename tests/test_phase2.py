"""Phase 2: imbalance, tuning, thresholds, calibration, explainability, what-if."""
import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm
from sklearn.base import BaseEstimator, ClassifierMixin

from config.settings import ProblemType
from modeling import catalog
from modeling.imbalance import resampled_distribution
from modeling.splitting import SplitConfig
from modeling.trainer import ExperimentConfig, add_run, run_experiment
from preprocessing.pipeline import PrepConfig

FIT_SIZES: list = []
PREDICT_SIZES: list = []


class Spy(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        FIT_SIZES.append((len(X), float(np.mean(y))))
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        PREDICT_SIZES.append(len(X))
        return np.column_stack([np.full(len(X), 0.6), np.full(len(X), 0.4)])


@pytest.fixture
def credit():
    from data.synthetic import credit_default
    return credit_default(n=1500, seed=3)


def _cfg(df, target, models, **kw):
    feats = [c for c in df.columns if c not in (target, "customer_id", "application_id")]
    return ExperimentConfig("t", ProblemType.BINARY, target, feats, models, positive_class=1,
                            split=SplitConfig("stratified", 0.25, cv_folds=3), **kw)


@pytest.fixture(scope="module")
def churn_result():
    from data.synthetic import customer_churn
    df = customer_churn(n=900, seed=4)
    return df, run_experiment(df, _cfg(df, "churned", ["logreg", "rf_clf", "nb_clf"]), PrepConfig())


def test_oversampling_only_affects_training_folds(credit, monkeypatch):
    specs = dict(catalog.CATALOG)
    specs["spy"] = catalog.ModelSpec("spy", "Spy", catalog.CLF, lambda s, b: Spy())
    monkeypatch.setattr("modeling.trainer.CATALOG", specs)
    FIT_SIZES.clear(); PREDICT_SIZES.clear()
    result = run_experiment(credit, _cfg(credit, "default_flag", ["spy"], imbalance="random_oversample"), PrepConfig())
    spy = next(r for r in result.runs if r.algorithm == "spy")
    assert spy.status == "COMPLETED"
    n_train = len(result.train_idx)
    # fits see balanced (resampled) data larger than the fold / training partition ...
    assert all(abs(rate - 0.5) < 1e-9 for _, rate in FIT_SIZES)
    assert FIT_SIZES[-1][0] > n_train
    # ... while validation folds and the test set are predicted at their original sizes
    fold_val_sizes = sorted(len(b) for _, b in __import__("modeling.trainer", fromlist=["x"]).training_folds(result))
    assert sorted(PREDICT_SIZES[:3]) == fold_val_sizes
    assert len(result.test_idx) in PREDICT_SIZES
    assert len(spy.test_pred) == len(result.test_idx)


@pytest.mark.parametrize("method", ["class_weight", "random_undersample", "smote", "smotenc"])
def test_imbalance_methods_train(credit, method):
    result = run_experiment(credit, _cfg(credit, "default_flag", ["logreg"], imbalance=method), PrepConfig())
    run = next(r for r in result.runs if r.algorithm == "logreg")
    assert run.status == "COMPLETED", run.error
    assert run.imbalance == method


def test_resampled_distribution(credit):
    from modeling.trainer import prepare_experiment
    res = prepare_experiment(credit, _cfg(credit, "default_flag", ["logreg"]), PrepConfig())
    X = res.data[res.config.features].iloc[res.train_idx]
    dist = resampled_distribution(X, res.y[res.train_idx], res.prep, res.feature_groups, "smote")
    assert dist.adjusted.nunique() == 1 and dist.original.sum() == len(res.train_idx)


def test_tuning_never_uses_test(churn_result, monkeypatch):
    from modeling import splitting
    from tuning import tuner

    df, result = churn_result
    test = set(result.test_idx)
    real = splitting.validation_folds

    def guarded(*a, **k):
        for fit, val in real(*a, **k):
            assert not (set(fit) | set(val)) & test
            yield fit, val

    monkeypatch.setattr(tuner, "validation_folds", guarded)
    base = next(r for r in result.runs if r.algorithm == "rf_clf")
    for method in ("random", "grid", "optuna"):
        tr = tuner.tune(result, base, tuner.TuneConfig(method=method, n_trials=4, cv_folds=2,
                                                       space={"n_estimators": ("int", 20, 60), "max_depth": ("int", 2, 6)}))
        assert tr.run.status == "COMPLETED" and tr.run.kind == "tuned" and len(tr.trials) >= 1
        assert set(tr.best_params) <= {"n_estimators", "max_depth"}


def test_threshold_recommendations_match_brute_force():
    from threshold.optimizer import BusinessCosts, confusion_at, recommend, threshold_table

    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 800)
    p = np.clip(0.35 * y + 0.65 * rng.random(800), 0, 1)
    for t in (0.2, 0.5, 0.73):
        tn, fp, fn, tp = skm.confusion_matrix(y, (p >= t).astype(int)).ravel()
        assert confusion_at(y, p, t) == {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    costs = BusinessCosts(cost_fp=1, cost_fn=4, max_positive=200)
    table = threshold_table(y, p, costs)
    rec = recommend(table, costs, min_precision=0.6).set_index("criterion")
    f1s = [skm.f1_score(y, (p >= t).astype(int), zero_division=0) for t in table.threshold]
    assert rec.loc["Maximum F1", "threshold"] == table.threshold[int(np.argmax(f1s))]
    costs_bf = [((p >= t) & (y == 0)).sum() * 1 + ((p < t) & (y == 1)).sum() * 4 for t in table.threshold]
    assert rec.loc["Minimum expected business cost", "threshold"] == table.threshold[int(np.argmin(costs_bf))]
    cap = rec.loc["Capacity ≤ 200 positives (min cost)"]
    assert (p >= cap.threshold).sum() <= 200


def test_calibration_independent_and_improves_nb(churn_result):
    from calibration.calibrator import calibrate

    _, result = churn_result
    nb = next(r for r in result.runs if r.algorithm == "nb_clf")
    cal = calibrate(result, nb, "isotonic")
    assert cal.status == "COMPLETED" and cal.calibration == "isotonic" and cal.base_run_id == nb.run_id
    assert cal.metrics["oof"]["brier"] < nb.metrics["oof"]["brier"]
    add_run(result, cal)
    with pytest.raises(ValueError):
        calibrate(result, cal, "sigmoid")


@pytest.mark.parametrize("algo", ["logreg", "rf_clf", "nb_clf"])
def test_shap_and_importances(churn_result, algo):
    from explainability.explain import compute_shap, mean_abs_shap, native_importance, pdp_ice_fig, waterfall_fig

    _, result = churn_result
    run = next(r for r in result.runs if r.algorithm == algo)
    X = result.data[result.config.features]
    res = compute_shap(run, X.iloc[result.test_idx], X.iloc[result.train_idx], ProblemType.BINARY, max_rows=40)
    assert res.values.shape == (40, len(res.feature_names))
    assert res.scale
    assert len(mean_abs_shap(res)) > 0
    waterfall_fig(res, 0)
    if algo != "nb_clf":
        assert native_importance(run) is not None
    pdp_ice_fig(run.pipeline, X.iloc[result.train_idx], "tenure_months", False, "1", max_rows=50)
    pdp_ice_fig(run.pipeline, X.iloc[result.train_idx], "plan", True, "1", max_rows=50)


def test_whatif_blocks_identifiers(churn_result):
    from explainability.whatif import describe_output, eligible_features, predict_rows

    df, result = churn_result
    feats = list(result.config.features)
    result.config.features = feats + ["customer_id"]
    result.data["customer_id"] = np.arange(len(result.data))
    try:
        elig = eligible_features(result, immutable=["region"])
        assert "customer_id" not in elig and "region" not in elig and "tenure_months" in elig
    finally:
        result.config.features = feats
    run = next(r for r in result.runs if r.algorithm == "logreg")
    row = result.data[feats].iloc[[result.test_idx[0]]].copy()
    p0 = predict_rows(run, row, ProblemType.BINARY, 2)
    row["support_tickets"] = 15
    p1 = predict_rows(run, row, ProblemType.BINARY, 2)
    assert p1[0] != p0[0]
    assert describe_output(p1, ProblemType.BINARY, ["0", "1"], 0.5)["predicted_class"] in ("0", "1")

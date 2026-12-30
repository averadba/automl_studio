"""Algorithm catalog with availability checks and mode presets.

Adding an algorithm = adding one :class:`ModelSpec`. Optional libraries are
imported lazily so a missing package removes that model instead of breaking
the application.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from config.settings import CLASSIFICATION_TYPES, LARGE_DATASET_ROWS, ProblemType
from utils.environment import is_available

CLF, REG = "classification", "regression"


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    task: str  # classification | regression
    factory: Callable[[int, bool], Any]  # (seed, balanced) -> estimator
    package: str = "sklearn"
    cost: int = 1  # 1 cheap .. 3 expensive
    scales_to_large: bool = True
    supports_class_weight: bool = False
    is_baseline: bool = False
    description: str = ""

    @property
    def available(self) -> bool:
        return is_available(self.package)


def _cw(balanced: bool) -> Optional[str]:
    return "balanced" if balanced else None


# ---- factories (lazy imports) -----------------------------------------------------

def _xgb_clf(seed, bal):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=300, learning_rate=0.08, max_depth=6, subsample=0.9, colsample_bytree=0.9,
                         random_state=seed, n_jobs=-1, tree_method="hist", eval_metric="logloss", verbosity=0)


def _xgb_reg(seed, bal):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=300, learning_rate=0.08, max_depth=6, subsample=0.9, colsample_bytree=0.9,
                        random_state=seed, n_jobs=-1, tree_method="hist", verbosity=0)


def _lgbm_clf(seed, bal):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=seed,
                          class_weight=_cw(bal), verbose=-1, n_jobs=-1)


def _lgbm_reg(seed, bal):
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=-1)


def _cat_clf(seed, bal):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(iterations=400, depth=6, random_seed=seed, verbose=0, allow_writing_files=False,
                              auto_class_weights="Balanced" if bal else None, thread_count=-1)


def _cat_reg(seed, bal):
    from catboost import CatBoostRegressor
    return CatBoostRegressor(iterations=400, depth=6, random_seed=seed, verbose=0, allow_writing_files=False,
                             thread_count=-1)


def _sk(path: str, **kw):
    def factory(seed, bal, _path=path, _kw=kw):
        import importlib
        mod, cls = _path.rsplit(".", 1)
        klass = getattr(importlib.import_module(mod), cls)
        params = dict(_kw)
        import inspect
        sig = inspect.signature(klass)
        if "random_state" in sig.parameters:
            params.setdefault("random_state", seed)
        if bal and "class_weight" in sig.parameters:
            params["class_weight"] = "balanced"
        return klass(**params)
    return factory


SPECS: List[ModelSpec] = [
    # classification
    ModelSpec("dummy_clf", "Dummy classifier (baseline)", CLF, _sk("sklearn.dummy.DummyClassifier", strategy="prior"),
              is_baseline=True, description="Predicts class priors; every model must beat it."),
    ModelSpec("logreg", "Logistic regression", CLF, _sk("sklearn.linear_model.LogisticRegression", max_iter=2000),
              supports_class_weight=True, description="Linear, interpretable, well-calibrated baseline."),
    ModelSpec("dtree_clf", "Decision tree", CLF, _sk("sklearn.tree.DecisionTreeClassifier", max_depth=8, min_samples_leaf=5),
              supports_class_weight=True),
    ModelSpec("rf_clf", "Random forest", CLF, _sk("sklearn.ensemble.RandomForestClassifier", n_estimators=300, n_jobs=-1,
                                                  min_samples_leaf=2), cost=2, supports_class_weight=True),
    ModelSpec("et_clf", "Extra trees", CLF, _sk("sklearn.ensemble.ExtraTreesClassifier", n_estimators=300, n_jobs=-1,
                                                min_samples_leaf=2), cost=2, supports_class_weight=True),
    ModelSpec("gb_clf", "Gradient boosting", CLF, _sk("sklearn.ensemble.GradientBoostingClassifier"), cost=2,
              scales_to_large=False),
    ModelSpec("ada_clf", "AdaBoost", CLF, _sk("sklearn.ensemble.AdaBoostClassifier"), cost=2),
    ModelSpec("hgb_clf", "HistGradientBoosting", CLF, _sk("sklearn.ensemble.HistGradientBoostingClassifier"),
              supports_class_weight=True, description="Fast histogram boosting; strong default for tabular data."),
    ModelSpec("xgb_clf", "XGBoost", CLF, _xgb_clf, package="xgboost", cost=2),
    ModelSpec("lgbm_clf", "LightGBM", CLF, _lgbm_clf, package="lightgbm", supports_class_weight=True),
    ModelSpec("cat_clf", "CatBoost", CLF, _cat_clf, package="catboost", cost=3, supports_class_weight=True),
    ModelSpec("nb_clf", "Gaussian naive Bayes", CLF, _sk("sklearn.naive_bayes.GaussianNB")),
    ModelSpec("knn_clf", "K-nearest neighbors", CLF, _sk("sklearn.neighbors.KNeighborsClassifier", n_neighbors=15, n_jobs=-1),
              cost=2, scales_to_large=False),
    ModelSpec("svm_clf", "Support vector machine (RBF)", CLF, _sk("sklearn.svm.SVC", probability=True), cost=3,
              scales_to_large=False, supports_class_weight=True, description="Quadratic cost in rows; small data only."),
    # regression
    ModelSpec("dummy_reg", "Dummy regressor (baseline)", REG, _sk("sklearn.dummy.DummyRegressor", strategy="mean"),
              is_baseline=True, description="Predicts the training mean."),
    ModelSpec("linreg", "Linear regression", REG, _sk("sklearn.linear_model.LinearRegression")),
    ModelSpec("ridge", "Ridge regression", REG, _sk("sklearn.linear_model.Ridge", alpha=1.0)),
    ModelSpec("lasso", "Lasso regression", REG, _sk("sklearn.linear_model.Lasso", alpha=0.01, max_iter=5000)),
    ModelSpec("enet", "Elastic net", REG, _sk("sklearn.linear_model.ElasticNet", alpha=0.01, l1_ratio=0.5, max_iter=5000)),
    ModelSpec("dtree_reg", "Decision tree regressor", REG, _sk("sklearn.tree.DecisionTreeRegressor", max_depth=8, min_samples_leaf=5)),
    ModelSpec("rf_reg", "Random forest regressor", REG, _sk("sklearn.ensemble.RandomForestRegressor", n_estimators=300,
                                                            n_jobs=-1, min_samples_leaf=2), cost=2),
    ModelSpec("et_reg", "Extra trees regressor", REG, _sk("sklearn.ensemble.ExtraTreesRegressor", n_estimators=300,
                                                          n_jobs=-1, min_samples_leaf=2), cost=2),
    ModelSpec("gb_reg", "Gradient boosting regressor", REG, _sk("sklearn.ensemble.GradientBoostingRegressor"), cost=2,
              scales_to_large=False),
    ModelSpec("hgb_reg", "HistGradientBoosting regressor", REG, _sk("sklearn.ensemble.HistGradientBoostingRegressor")),
    ModelSpec("xgb_reg", "XGBoost regressor", REG, _xgb_reg, package="xgboost", cost=2),
    ModelSpec("lgbm_reg", "LightGBM regressor", REG, _lgbm_reg, package="lightgbm"),
    ModelSpec("cat_reg", "CatBoost regressor", REG, _cat_reg, package="catboost", cost=3),
]
CATALOG: Dict[str, ModelSpec] = {s.key: s for s in SPECS}

PRESETS = {
    "quick": {CLF: ["dummy_clf", "logreg", "rf_clf", "hgb_clf"], REG: ["dummy_reg", "ridge", "rf_reg", "hgb_reg"]},
    "standard": {CLF: ["dummy_clf", "logreg", "dtree_clf", "rf_clf", "et_clf", "hgb_clf", "xgb_clf", "lgbm_clf", "nb_clf"],
                 REG: ["dummy_reg", "linreg", "ridge", "lasso", "enet", "rf_reg", "et_reg", "hgb_reg", "xgb_reg", "lgbm_reg"]},
}


def task_of(problem_type: str) -> str:
    return CLF if problem_type in CLASSIFICATION_TYPES else REG


def models_for(problem_type: str, available_only: bool = True) -> List[ModelSpec]:
    task = task_of(problem_type)
    return [s for s in SPECS if s.task == task and (s.available or not available_only)]


def preset_models(mode: str, problem_type: str, n_rows: int) -> List[str]:
    """Default model selection for a mode, dropping models unsuited to large data."""
    task = task_of(problem_type)
    keys = PRESETS.get(mode, PRESETS["standard"])[task] if mode in PRESETS else [s.key for s in models_for(problem_type)]
    keys = [k for k in keys if CATALOG[k].available]
    if n_rows > LARGE_DATASET_ROWS:
        keys = [k for k in keys if CATALOG[k].scales_to_large]
    return keys


def recommendation_notes(problem_type: str, n_rows: int) -> List[str]:
    notes = []
    if n_rows > LARGE_DATASET_ROWS:
        slow = [s.name for s in models_for(problem_type) if not s.scales_to_large]
        if slow:
            notes.append(f"{n_rows:,} rows: not recommended due to compute cost — {', '.join(slow)}.")
    missing = [s.name for s in models_for(problem_type, available_only=False) if not s.available]
    if missing:
        notes.append(f"Unavailable (package not installed): {', '.join(missing)}.")
    return notes


def baseline_key(problem_type: str) -> str:
    return "dummy_clf" if task_of(problem_type) == CLF else "dummy_reg"


def is_binary(problem_type: str) -> bool:
    return problem_type == ProblemType.BINARY

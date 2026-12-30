import numpy as np
import pandas as pd
import pytest

from preprocessing.pipeline import (EngineeredFeature, PrepConfig, apply_dataset_operations, build_preprocessor,
                                    preview_transformation, split_feature_types)
from preprocessing.transformers import FrequencyEncoder, OutlierClipper, RareCategoryGrouper, SafeBoxCox


def _frame():
    return pd.DataFrame({"num": [1.0, 2.0, np.nan, 100.0, 5.0, 6.0], "cat": ["a", "a", "b", None, "c", "a"],
                         "d": pd.to_datetime(["2024-01-01"] * 6)})


@pytest.mark.parametrize("strategy,expected", [("median", 2.0), ("mean", 8 / 3)])
def test_imputer_learns_from_training_rows_only(strategy, expected):
    df = _frame()
    train = df.iloc[[0, 1, 2, 4]]  # [1, 2, nan, 5]
    cfg = PrepConfig(numeric_imputer=strategy, scaler="none")
    pre = build_preprocessor(cfg, {"numeric": ["num"], "categorical": [], "datetime": []}).fit(train)
    out = pre.transform(df.iloc[[2]])
    assert out[0, 0] == pytest.approx(expected)  # the 100.0 in non-training rows has no influence


def test_scaler_fitted_on_train_only():
    df = pd.DataFrame({"x": [0.0, 1.0, 2.0, 1000.0]})
    pre = build_preprocessor(PrepConfig(scaler="standard"), {"numeric": ["x"], "categorical": [], "datetime": []})
    pre.fit(df.iloc[:3])
    scaler = pre.named_steps["columns"].named_transformers_["num"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(1.0)


def test_constant_categorical_and_onehot_unknown():
    df = _frame()
    cfg = PrepConfig(categorical_imputer="constant", encoder="onehot")
    pre = build_preprocessor(cfg, split_feature_types(df, ["num", "cat", "d"])).fit(df)
    out = pre.transform(pd.DataFrame({"num": [1.0], "cat": ["zzz_unseen"], "d": pd.to_datetime(["2025-05-05"])}))
    assert np.isfinite(out).all()


def test_rare_grouper_and_frequency_encoder():
    X = pd.DataFrame({"c": ["a"] * 98 + ["b", "c"]})
    g = RareCategoryGrouper(0.05).fit(X)
    assert set(g.transform(X)["c"]) == {"a", "__rare__"}
    fe = FrequencyEncoder().fit(X)
    assert fe.transform(pd.DataFrame({"c": ["a", "new"]})).ravel().tolist() == [0.98, 0.0]


def test_outlier_clipper_and_boxcox():
    X = np.array([[1.0], [2.0], [3.0], [4.0], [100.0]])
    clipped = OutlierClipper("iqr").fit(X).transform(X)
    assert clipped.max() < 100
    out = SafeBoxCox().fit(np.array([[-1.0], [0.0], [3.0], [8.0]])).transform(np.array([[-5.0], [2.0]]))
    assert np.isfinite(out).all()


def test_dataset_operations_deterministic():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [2, 2, 0], "c": ["x", "x", "y"]})
    cfg = PrepConfig(exclude=["c"], rename={"a": "alpha"}, drop_duplicates=True,
                     engineered=[EngineeredFeature("ratio_ab", "ratio", "a", "b")])
    out = apply_dataset_operations(df, cfg)
    assert list(out.columns) == ["alpha", "b", "ratio_ab"] and len(out) == 2
    assert np.isnan(out.loc[1, "ratio_ab"])  # division by zero -> NaN, not inf


def test_invalid_feature_op_rejected():
    with pytest.raises(ValueError):
        apply_dataset_operations(pd.DataFrame({"a": [1], "b": [2]}),
                                 PrepConfig(engineered=[EngineeredFeature("x", "__import__", "a", "b")]))


@pytest.mark.parametrize("encoder", ["onehot", "ordinal", "frequency"])
@pytest.mark.parametrize("transform", ["none", "log", "yeo-johnson", "box-cox"])
def test_all_options_build_and_transform(churn_df, encoder, transform):
    feats = [c for c in churn_df.columns if c not in ("churned", "customer_id")]
    cfg = PrepConfig(encoder=encoder, transform=transform, outlier_method="percentile", rare_min_frequency=0.02,
                     add_missing_indicators=True, pca_components=3 if encoder == "ordinal" else 0)
    prev = preview_transformation(churn_df, feats, cfg)
    assert np.isfinite(prev.to_numpy()).all()


def test_config_roundtrip():
    cfg = PrepConfig(engineered=[EngineeredFeature("n", "sum", "a", "b")], scaler="robust")
    assert PrepConfig.from_dict(cfg.to_dict()) == cfg

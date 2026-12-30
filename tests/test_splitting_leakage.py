import numpy as np
import pandas as pd
import pytest

from modeling.splitting import SplitConfig, holdout_split, validation_folds
from validation.leakage import assess_leakage


def _df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x": rng.normal(size=n), "g": rng.integers(0, 40, n),
                         "t": pd.date_range("2024-01-01", periods=n, freq="D"),
                         "y": (rng.random(n) < 0.2).astype(int)})


def test_stratified_preserves_rate():
    df = _df()
    tr, te = holdout_split(df, df.y.to_numpy(), SplitConfig("stratified", 0.25), True)
    assert abs(df.y.iloc[tr].mean() - df.y.iloc[te].mean()) < 0.03
    assert len(set(tr) & set(te)) == 0 and len(tr) + len(te) == len(df)


def test_group_split_no_entity_overlap():
    df = _df()
    cfg = SplitConfig("group", 0.25, group_col="g", cv_folds=4)
    tr, te = holdout_split(df, df.y.to_numpy(), cfg, True)
    assert not set(df.g.iloc[tr]) & set(df.g.iloc[te])
    for a, b in validation_folds(df, df.y.to_numpy(), tr, cfg, True):
        assert not set(df.g.iloc[a]) & set(df.g.iloc[b])


def test_time_split_out_of_time():
    df = _df().sample(frac=1, random_state=3).reset_index(drop=True)
    cfg = SplitConfig("time", 0.2, time_col="t", cv_folds=3)
    tr, te = holdout_split(df, df.y.to_numpy(), cfg, True)
    assert df.t.iloc[tr].max() < df.t.iloc[te].min()
    for a, b in validation_folds(df, df.y.to_numpy(), tr, cfg, True):
        assert df.t.iloc[a].max() < df.t.iloc[b].min()


@pytest.mark.parametrize("strategy,validation", [("stratified", "cv"), ("random", "cv"), ("random", "holdout"),
                                                 ("group", "cv"), ("time", "cv")])
def test_validation_folds_never_touch_test(strategy, validation):
    df = _df()
    cfg = SplitConfig(strategy, 0.2, validation=validation, group_col="g", time_col="t", cv_folds=3)
    tr, te = holdout_split(df, df.y.to_numpy(), cfg, True)
    test = set(te)
    for a, b in validation_folds(df, df.y.to_numpy(), tr, cfg, True):
        assert not (set(a) | set(b)) & test


def test_invalid_split_config():
    with pytest.raises(ValueError):
        SplitConfig("group", 0.2).validate(_df(), True)
    with pytest.raises(ValueError):
        SplitConfig("random", 0.9).validate(_df(), True)


def test_leakage_confirmed_and_potential():
    df = _df()
    df["y_copy"] = df["y"].map({0: "no", 1: "yes"})  # relabelled target -> confirmed
    df["post_outcome_score"] = np.where(df.y == 1, 1.0, np.nan)  # missingness aligned -> potential
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)  # duplicates
    feats = ["x", "y_copy", "post_outcome_score", "g"]
    tr, te = np.arange(0, 300), np.arange(300, len(df))
    tr = np.concatenate([tr, []]).astype(int)
    te = np.concatenate([te, [0, 1]]).astype(int)  # force a duplicate observation into test
    findings = assess_leakage(df, "y", feats, tr, te, split_strategy="random", entity_col="g", time_col="t")
    by = {(f.check, f.column): f.status for f in findings}
    assert by[("Target-derived feature", "y_copy")] == "confirmed"
    assert by[("Missingness aligned with target", "post_outcome_score")] == "potential"
    assert any(f.check.startswith("Duplicate") and f.status == "confirmed" for f in findings)
    assert by[("Entity overlap", "g")] == "potential"
    assert by[("Temporal ordering", "t")] == "potential"


def test_cutoff_date_confirmed():
    df = _df()
    findings = assess_leakage(df, "y", ["x", "t"], np.arange(300), np.arange(300, 400), split_strategy="random",
                              cutoff_date="2024-06-01")
    assert any(f.check == "Feature after availability cutoff" and f.status == "confirmed" for f in findings)

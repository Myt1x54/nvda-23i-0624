import numpy as np
import pandas as pd

from nvda.features import FEATURES, add_features, build_dataset, training_rows


def frame(n=120, seed=0):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    dates = pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame({"date": dates, "open": close * 0.99, "high": close * 1.02, "low": close * 0.97,
                         "close": close, "volume": rng.integers(1e6, 5e6, n)})


def test_features_do_not_use_future_rows():
    """Changing rows after t must not change features at t."""
    df = frame()
    base = add_features(df)
    t = 80
    mutated = df.copy()
    mutated.loc[t + 1 :, ["open", "high", "low", "close"]] *= 3.0
    mutated.loc[t + 1 :, "volume"] *= 10
    after = add_features(mutated)
    pd.testing.assert_frame_equal(base.loc[:t, FEATURES], after.loc[:t, FEATURES])


def test_label_is_next_close_and_ties_down():
    df = frame(60)
    df.loc[56, "close"] = df.loc[55, "close"]  # tie
    ds = build_dataset(df)
    row55 = ds[ds["date"] == df.loc[55, "date"]].iloc[0]
    assert row55["label"] == 0.0
    for i in range(51, 55):
        r = ds[ds["date"] == df.loc[i, "date"]].iloc[0]
        assert r["label"] == float(df.loc[i + 1, "close"] > df.loc[i, "close"])


def test_last_row_has_no_label_and_is_excluded_from_training():
    df = frame()
    ds = build_dataset(df)
    assert np.isnan(ds["label"].iloc[-1])
    tr = training_rows(ds)
    assert tr["date"].iloc[-1] == df["date"].iloc[-2]
    assert tr["label"].notna().all()


def test_train_cutoff_never_exceeds_as_of(tmp_path):
    from nvda.registry import Registry

    df = frame(450, seed=3)
    cand = Registry(tmp_path).train_candidate(df, "x" * 64, "test", kind="logreg")
    assert cand["status"] == "TRAINED"
    as_of = df["date"].iloc[-1]
    assert cand["trained_through"] <= as_of
    assert cand["label_cutoff"] < cand["trained_through"]
    assert cand["holdout_end"] == cand["label_cutoff"]

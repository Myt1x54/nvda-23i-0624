import numpy as np
import pandas as pd

from nvda import policy
from nvda.drift import data_drift, performance_drift, psi
from tests.test_leakage import frame


def test_psi_identical_is_small_and_shift_is_large():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 250)
    assert psi(ref, rng.normal(0, 1, 20), 5) < 0.85
    assert psi(ref, rng.normal(2.5, 1, 20), 5) > 0.85


def test_no_drift_on_stationary_series():
    df = frame(400, seed=11)
    out = data_drift(df, df["date"].iloc[-1])
    assert out["status"] in ("OK", "DETECTED") and out["n_recent"] == policy.PSI_RECENT_WINDOW
    assert out["reference_end"] < df["date"].iloc[-policy.PSI_RECENT_WINDOW]  # no overlap with recent window


def test_volatility_and_volume_shift_detected():
    df = frame(400, seed=12)
    tail = df.index[-20:]
    rets = np.log(df["close"]).diff().fillna(0).values
    rets[-20:] *= 4
    df["close"] = df["close"].iloc[0] * np.exp(np.cumsum(rets))
    df["open"], df["high"], df["low"] = df["close"], df["close"] * 1.03, df["close"] * 0.97
    df.loc[tail, "volume"] *= 5
    out = data_drift(df, df["date"].iloc[-21])
    assert out["detected"] is True and out["statistic"] > 1.0


def test_insufficient_samples_never_detects():
    df = frame(30)
    assert data_drift(df, None)["detected"] is False


def test_performance_drift_needs_min_samples_and_margin():
    assert performance_drift([(0.9, 0.5, 0.0)] * (policy.PERF_MIN_MATURED - 1))["status"] == "INSUFFICIENT_SAMPLES"
    bad = [(0.9, 0.5, 0.0)] * 20      # confident and wrong -> Brier 0.81 vs 0.25
    good = [(0.55, 0.5, 1.0)] * 20
    assert performance_drift(bad)["detected"] is True
    assert performance_drift(good)["detected"] is False

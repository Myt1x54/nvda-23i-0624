"""Drift / bias detection (D11-D13). Pure functions so they are easy to test."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from nvda import policy


def drift_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stationary drift features (raw log-volume trends over years, so volume is taken relative to its own past)."""
    lr = np.log(df["close"]).diff()
    lv = np.log1p(df["volume"].astype(float))
    return pd.DataFrame({
        "date": df["date"].values,
        "ret_1": lr.values,
        "abs_ret": lr.abs().values,
        "vol_rel": (lv - lv.rolling(60).mean().shift(1)).values,
    })


def psi(ref: np.ndarray, cur: np.ndarray, bins: int = policy.PSI_BINS) -> float:
    """Population Stability Index with reference-quantile bins; eps-smoothed, open-ended outer bins."""
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) < bins or len(cur) == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    k = len(edges) + 1
    # Laplace (+0.5) smoothing: with only ~20 recent samples an empty bin must not dominate the statistic (B4)
    rc = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=k) + 0.5
    cc = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=k) + 0.5
    r, c = rc / rc.sum(), cc / cc.sum()
    return float(np.sum((c - r) * np.log(c / r)))


def data_drift(df_valid: pd.DataFrame, trained_through: str | None) -> dict[str, Any]:
    """Compare the most recent PSI_RECENT_WINDOW bars after trained_through-reference with the reference window."""
    f = drift_features(df_valid)
    cur = f.tail(policy.PSI_RECENT_WINDOW)
    ref_mask = (f["date"] <= trained_through) if trained_through else pd.Series(True, index=f.index)
    ref_mask &= ~f.index.isin(cur.index)
    ref = f[ref_mask].tail(policy.PSI_REFERENCE_WINDOW)
    out: dict[str, Any] = {"method": "PSI", "threshold": policy.PSI_THRESHOLD,
                           "feature_thresholds": policy.PSI_THRESHOLDS, "bins": policy.PSI_BINS,
                           "reference_window": policy.PSI_REFERENCE_WINDOW,
                           "recent_window": policy.PSI_RECENT_WINDOW, "n_reference": int(len(ref)), "n_recent": int(len(cur)),
                           "reference_end": str(ref["date"].iloc[-1]) if len(ref) else None,
                           "recent_end": str(cur["date"].iloc[-1]) if len(cur) else None}
    if len(ref) < policy.PSI_BINS * 5 or len(cur) < policy.PSI_RECENT_WINDOW:
        out.update({"status": "INSUFFICIENT_SAMPLES", "detected": False, "psi": {}, "statistic": None})
        return out
    vals = {k: psi(ref[k].values, cur[k].values) for k in policy.PSI_FEATURES}
    norm = {k: v / policy.PSI_THRESHOLDS[k] for k, v in vals.items() if np.isfinite(v)}
    stat = max(norm.values(), default=float("nan"))
    detected = bool(np.isfinite(stat) and stat > policy.PSI_THRESHOLD)
    out.update({"status": "DETECTED" if detected else "OK", "detected": detected,
                "psi": {k: round(v, 4) for k, v in vals.items()}, "statistic": round(stat, 4) if np.isfinite(stat) else None,
                "worst_feature": max(norm, key=norm.get) if norm else None})
    return out


def performance_drift(matured: list[tuple[float | None, float | None, float]]) -> dict[str, Any]:
    """Systematic prediction error on matured outcomes: rolling model Brier vs causal-baseline Brier."""
    rows = [(p, b, y) for p, b, y in matured if p is not None and b is not None][-policy.PERF_WINDOW:]
    out: dict[str, Any] = {"method": "rolling_brier_vs_baseline", "min_samples": policy.PERF_MIN_MATURED,
                           "window": policy.PERF_WINDOW, "margin": policy.PERF_BRIER_MARGIN, "n": len(rows)}
    if len(rows) < policy.PERF_MIN_MATURED:
        out.update({"status": "INSUFFICIENT_SAMPLES", "detected": False, "model_brier": None, "baseline_brier": None})
        return out
    p, b, y = (np.array(x, dtype=float) for x in zip(*rows))
    mb, bb = float(np.mean((p - y) ** 2)), float(np.mean((b - y) ** 2))
    detected = mb - bb > policy.PERF_BRIER_MARGIN
    out.update({"status": "DETECTED" if detected else "OK", "detected": bool(detected), "model_brier": round(mb, 4),
                "baseline_brier": round(bb, 4), "statistic": round(mb - bb, 4), "threshold": policy.PERF_BRIER_MARGIN,
                "accuracy": round(float(np.mean((p > 0.5) == (y == 1))), 4)})
    return out


def unsafe_input(df_valid: pd.DataFrame) -> dict[str, Any]:
    """D17: extreme latest return (beyond UNSAFE_RETURN_SIGMA x trailing vol) -> DRIFT_UNSAFE abstention."""
    lr = np.log(df_valid["close"]).diff().dropna()
    if len(lr) < 61:
        return {"unsafe": False, "z": None}
    sd = lr.iloc[-61:-1].std()
    z = float(abs(lr.iloc[-1]) / sd) if sd > 0 else 0.0
    return {"unsafe": bool(z > policy.UNSAFE_RETURN_SIGMA), "z": round(z, 2), "threshold": policy.UNSAFE_RETURN_SIGMA}

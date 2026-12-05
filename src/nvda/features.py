"""Causal features and labels (D9, D10).

Every feature at row t uses only rows <= t. Label at row t = 1 if close[t+1] > close[t] else 0 (ties DOWN);
the last row has no label (NaN) and must never be used for fitting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_1", "ret_2", "ret_5", "ret_10",
    "vol_5", "vol_20",
    "range_hl", "body",
    "vol_z20",
    "ma10_ratio", "ma50_ratio",
]
MIN_HISTORY = 51  # rows needed before the first complete feature row (ma50 + 1 return)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """df: validated, date-sorted frame with date,open,high,low,close,volume."""
    out = df.copy()
    c = out["close"]
    lr = np.log(c).diff()
    out["ret_1"] = lr
    out["ret_2"] = np.log(c).diff(2)
    out["ret_5"] = np.log(c).diff(5)
    out["ret_10"] = np.log(c).diff(10)
    out["vol_5"] = lr.rolling(5).std()
    out["vol_20"] = lr.rolling(20).std()
    out["range_hl"] = (out["high"] - out["low"]) / c
    out["body"] = (c - out["open"]) / c
    lv = np.log1p(out["volume"].astype(float))
    out["vol_z20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std().replace(0, np.nan)
    out["ma10_ratio"] = c / c.rolling(10).mean() - 1
    out["ma50_ratio"] = c / c.rolling(50).mean() - 1
    return out


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    nxt = out["close"].shift(-1)
    out["label"] = np.where(nxt.isna(), np.nan, (nxt > out["close"]).astype(float))
    return out


def build_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Feature + label frame; rows with incomplete features dropped. The final row keeps label=NaN."""
    out = add_label(add_features(df))
    return out.dropna(subset=FEATURES).reset_index(drop=True)


def training_rows(ds: pd.DataFrame) -> pd.DataFrame:
    """Only rows with a matured (known) label."""
    return ds.dropna(subset=["label"]).reset_index(drop=True)


def latest_feature_row(df: pd.DataFrame) -> pd.DataFrame | None:
    """Feature row for the most recent bar (the one we predict from), or None if history is too short."""
    if len(df) < MIN_HISTORY:
        return None
    feats = add_features(df).iloc[[-1]]
    if feats[FEATURES].isna().any(axis=None):
        return None
    return feats

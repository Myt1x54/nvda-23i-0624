"""Data ingestion, normalization, validation and canonical hashing.

Rows are never repaired or imputed: an invalid row is excluded and reported with its reasons (D5).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import date as _date
from pathlib import Path
from typing import Any

import pandas as pd

COLUMNS = ["date", "open", "high", "low", "close", "volume"]
PRICE_COLS = ["open", "high", "low", "close"]


def canonical_sha256(bars: list[dict[str, Any]]) -> str | None:
    """Spec reference hash of the *received* bars: sorted by date (stable), sorted keys, compact, no NaN.

    Returns None if the snapshot cannot be serialized (e.g. NaN/inf), allowed only for INVALID_DATA abstentions.
    """
    ordered = sorted(bars, key=lambda b: str(b.get("date", "")))
    try:
        text = json.dumps(ordered, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (ValueError, TypeError):
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _row_errors(row: dict[str, Any]) -> list[str]:
    errs: list[str] = []
    d = row.get("date")
    try:
        if not isinstance(d, str) or len(d) != 10:
            raise ValueError
        _date.fromisoformat(d)
    except ValueError:
        errs.append("invalid_date")
    for c in PRICE_COLS:
        v = row.get(c)
        if not _is_finite_number(v):
            errs.append(f"{c}_not_finite")
        elif v <= 0:
            errs.append(f"{c}_not_positive")
    vol = row.get("volume")
    if not _is_finite_number(vol):
        errs.append("volume_not_finite")
    elif float(vol) != int(vol):
        errs.append("volume_fractional")
    elif vol < 0:
        errs.append("volume_negative")
    if not any(e.startswith(("open", "high", "low", "close")) for e in errs):
        o, h, l, c = (row[k] for k in PRICE_COLS)
        if h < max(o, c, l):
            errs.append("high_below_ohlc")
        if l > min(o, c, h):
            errs.append("low_above_ohlc")
    return errs


@dataclass
class ValidationReport:
    valid: pd.DataFrame
    invalid: list[dict[str, Any]] = field(default_factory=list)  # {"row": raw, "errors": [...]}

    @property
    def n_invalid(self) -> int:
        return len(self.invalid)

    def summary(self) -> dict[str, Any]:
        return {
            "n_valid": int(len(self.valid)),
            "n_invalid": self.n_invalid,
            "invalid": [{"date": i["row"].get("date"), "errors": i["errors"]} for i in self.invalid[:50]],
        }


def validate_bars(bars: list[dict[str, Any]]) -> ValidationReport:
    """Validate raw bar dicts. Duplicate dates are invalid as a group (we cannot know which is right)."""
    counts: dict[Any, int] = {}
    for b in bars:
        counts[b.get("date")] = counts.get(b.get("date"), 0) + 1
    good, bad = [], []
    for b in bars:
        errs = _row_errors(b)
        if counts.get(b.get("date"), 0) > 1:
            errs.append("duplicate_date")
        if errs:
            bad.append({"row": b, "errors": errs})
        else:
            good.append({k: b[k] for k in COLUMNS})
    df = pd.DataFrame(good, columns=COLUMNS)
    if not df.empty:
        df[PRICE_COLS] = df[PRICE_COLS].astype(float)
        df["volume"] = df["volume"].astype("int64")
        df = df.sort_values("date", kind="stable").reset_index(drop=True)
    return ValidationReport(valid=df, invalid=bad)


def _clean_value(v: Any) -> Any:
    """numpy scalar -> python scalar; NaN -> None (so it fails validation instead of being hashed as NaN)."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    v = v.item() if hasattr(v, "item") else v
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def load_csv_bars(path: str | Path) -> list[dict[str, Any]]:
    """Read the development CSV into raw bar dicts (same shape as the API). Missing required column -> error."""
    df = pd.read_csv(path, dtype={"date": str})
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    bars = []
    for rec in df[COLUMNS].to_dict(orient="records"):
        bars.append({k: _clean_value(v) for k, v in rec.items()})
    return bars


def load_valid_frame(path: str | Path) -> tuple[pd.DataFrame, ValidationReport]:
    rep = validate_bars(load_csv_bars(path))
    return rep.valid, rep

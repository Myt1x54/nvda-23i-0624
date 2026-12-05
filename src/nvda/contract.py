"""Prediction envelope (shared integration contract v1)."""
from __future__ import annotations

import math
from typing import Any

REASON_CODES = {"OK", "INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
KEYS = ["schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
        "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
        "drift_detected", "reason_code"]


def direction_for(p: float) -> str:
    return "UP" if p > 0.5 else "DOWN"


def build_envelope(*, roll_no: str, session_id: str | None, event_id: str | None, as_of: str | None,
                   target_date: str | None, probability_up: float | None, manifest: dict | None,
                   data_sha256: str | None, drift_detected: bool, reason_code: str = "OK") -> dict[str, Any]:
    if reason_code not in REASON_CODES:
        raise ValueError(reason_code)
    predicted = reason_code == "OK"
    if predicted:
        if probability_up is None or not math.isfinite(probability_up) or not 0.0 <= probability_up <= 1.0:
            raise ValueError(f"invalid probability {probability_up}")
        if data_sha256 is None:
            raise ValueError("data_sha256 required for PREDICTED")
        probability_up = round(float(probability_up), 6)
    m = manifest or {}
    return {
        "schema_version": "1.0",
        "roll_no": str(roll_no),
        "session_id": session_id,
        "event_id": event_id,
        "symbol": "NVDA",
        "as_of": as_of,
        "target_date": target_date,
        "status": "PREDICTED" if predicted else "ABSTAINED",
        "direction": direction_for(probability_up) if predicted else None,
        "probability_up": probability_up if predicted else None,
        "model_version": m.get("model_version"),
        "model_sha256": m.get("model_sha256"),
        "trained_through": m.get("trained_through"),
        "data_sha256": data_sha256,
        "drift_detected": bool(drift_detected),
        "reason_code": reason_code,
    }

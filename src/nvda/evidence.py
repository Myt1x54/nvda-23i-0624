"""Append-only JSON Lines evidence (predictions.jsonl, agent_events.jsonl, agent_receipts.jsonl) + raw snapshots."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_lock = threading.Lock()


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Evidence:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "snapshots").mkdir(parents=True, exist_ok=True)

    def _append(self, name: str, obj: dict[str, Any]) -> None:
        line = json.dumps(obj, ensure_ascii=False, default=str)
        with _lock, open(self.root / name, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()

    def prediction_attempt(self, *, roll_no, session_id, event_id, attempt_no, payload, http_status, receipt, error) -> None:
        self._append("predictions.jsonl", {
            "timestamp_utc": utcnow(), "roll_no": roll_no, "session_id": session_id, "event_id": event_id,
            "attempt_no": attempt_no, "payload": payload, "http_status": http_status, "receipt": receipt, "error": error})

    def agent_event(self, *, roll_no, session_id, event_id, action, outcome, model_version, details) -> dict:
        rec = {"timestamp_utc": utcnow(), "roll_no": roll_no, "session_id": session_id, "event_id": event_id,
               "action": action, "outcome": outcome, "model_version": model_version, "details": details}
        self._append("agent_events.jsonl", rec)
        return rec

    def agent_receipt(self, *, payload, http_status, receipt, error) -> None:
        self._append("agent_receipts.jsonl", {"timestamp_utc": utcnow(), "payload": payload,
                                              "http_status": http_status, "receipt": receipt, "error": error})

    def save_snapshot(self, key: str, raw: Any) -> str:
        """Store the exact received snapshot (never overwritten: repaired later snapshots get their own file)."""
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)
        p = self.root / "snapshots" / f"{safe}.json"
        n = 1
        while p.exists():
            p = self.root / "snapshots" / f"{safe}.{n}.json"
            n += 1
        p.write_text(json.dumps(raw, ensure_ascii=False, default=str), encoding="utf-8")
        return str(p.relative_to(self.root))

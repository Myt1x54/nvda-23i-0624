"""Durable agent state in SQLite (D2). Survives restarts; guarantees one decision per event."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
  session_id TEXT NOT NULL, event_id TEXT NOT NULL, as_of TEXT, target_date TEXT,
  payload TEXT NOT NULL, receipt TEXT, state TEXT NOT NULL,            -- PENDING | ACCEPTED | FAILED
  probability_up REAL, baseline_p REAL, outcome REAL,                   -- outcome set when label matures
  created_utc TEXT, updated_utc TEXT, attempts INTEGER DEFAULT 0,
  PRIMARY KEY (session_id, event_id));
CREATE TABLE IF NOT EXISTS bars (
  date TEXT PRIMARY KEY, open REAL, high REAL, low REAL, close REAL, volume INTEGER, source_event TEXT);
CREATE TABLE IF NOT EXISTS evidence (
  evidence_id TEXT PRIMARY KEY, payload TEXT NOT NULL, receipt TEXT, state TEXT NOT NULL, attempts INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS kv (key TEXT PRIMARY KEY, value TEXT);
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    # ---- kv ----
    def get(self, key: str, default: Any = None) -> Any:
        r = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else default

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self.db.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (key, json.dumps(value)))

    # ---- events / submissions ----
    def get_event(self, session_id: str, event_id: str) -> dict | None:
        cur = self.db.execute("SELECT * FROM events WHERE session_id=? AND event_id=?", (session_id, event_id))
        r = cur.fetchone()
        if not r:
            return None
        d = dict(zip([c[0] for c in cur.description], r))
        d["payload"] = json.loads(d["payload"])
        d["receipt"] = json.loads(d["receipt"]) if d["receipt"] else None
        return d

    def save_decision(self, payload: dict, baseline_p: float | None, now: str) -> bool:
        """Persist the decision BEFORE sending. Returns False if a decision already exists (never overwritten)."""
        with self._lock:
            try:
                self.db.execute(
                    "INSERT INTO events (session_id,event_id,as_of,target_date,payload,state,probability_up,baseline_p,created_utc,updated_utc)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (payload["session_id"], payload["event_id"], payload["as_of"], payload["target_date"],
                     json.dumps(payload), "PENDING", payload["probability_up"], baseline_p, now, now))
                return True
            except sqlite3.IntegrityError:
                return False

    def mark(self, session_id: str, event_id: str, state: str, receipt: dict | None, now: str) -> None:
        with self._lock:
            self.db.execute("UPDATE events SET state=?, receipt=COALESCE(?,receipt), updated_utc=?, attempts=attempts+1"
                            " WHERE session_id=? AND event_id=?",
                            (state, json.dumps(receipt) if receipt else None, now, session_id, event_id))

    def pending_events(self, session_id: str) -> list[dict]:
        rows = self.db.execute("SELECT event_id FROM events WHERE session_id=? AND state='PENDING'", (session_id,)).fetchall()
        return [self.get_event(session_id, r[0]) for r in rows]

    def last_event(self) -> dict | None:
        r = self.db.execute("SELECT session_id,event_id FROM events ORDER BY created_utc DESC, rowid DESC LIMIT 1").fetchone()
        return self.get_event(*r) if r else None

    def count_events(self, session_id: str) -> int:
        return self.db.execute("SELECT COUNT(*) FROM events WHERE session_id=?", (session_id,)).fetchone()[0]

    # ---- matured labels ----
    def unsettled(self) -> list[tuple[str, str, str, float | None, float | None]]:
        return self.db.execute("SELECT session_id,event_id,as_of,probability_up,baseline_p FROM events "
                               "WHERE outcome IS NULL AND state='ACCEPTED'").fetchall()

    def settle(self, session_id: str, event_id: str, outcome: float) -> None:
        with self._lock:
            self.db.execute("UPDATE events SET outcome=? WHERE session_id=? AND event_id=?", (outcome, session_id, event_id))

    def matured(self, limit: int) -> list[tuple[float | None, float | None, float]]:
        """(probability_up, baseline_p, outcome) for the most recent settled events, oldest first."""
        rows = self.db.execute("SELECT probability_up,baseline_p,outcome FROM events WHERE outcome IS NOT NULL "
                               "ORDER BY as_of DESC LIMIT ?", (limit,)).fetchall()
        return rows[::-1]

    # ---- bar history (valid bars only; latest snapshot authoritative for covered dates, D6) ----
    def merge_bars(self, valid_rows: list[dict], covered_dates: set[str], source_event: str | None) -> None:
        with self._lock:
            self.db.execute("BEGIN")
            if covered_dates:
                q = ",".join("?" * len(covered_dates))
                self.db.execute(f"DELETE FROM bars WHERE date IN ({q})", tuple(covered_dates))
            self.db.executemany("INSERT OR REPLACE INTO bars VALUES (?,?,?,?,?,?,?)",
                                [(r["date"], r["open"], r["high"], r["low"], r["close"], int(r["volume"]), source_event)
                                 for r in valid_rows])
            self.db.execute("COMMIT")

    def all_bars(self) -> list[dict]:
        cur = self.db.execute("SELECT date,open,high,low,close,volume FROM bars ORDER BY date")
        return [dict(zip(["date", "open", "high", "low", "close", "volume"], r)) for r in cur.fetchall()]

    # ---- central evidence outbox ----
    def add_evidence(self, evidence_id: str, payload: dict) -> bool:
        with self._lock:
            try:
                self.db.execute("INSERT INTO evidence (evidence_id,payload,state) VALUES (?,?,'PENDING')",
                                (evidence_id, json.dumps(payload)))
                return True
            except sqlite3.IntegrityError:
                return False

    def pending_evidence(self, limit: int = 50) -> list[tuple[str, dict]]:
        rows = self.db.execute("SELECT evidence_id,payload FROM evidence WHERE state='PENDING' ORDER BY rowid LIMIT ?",
                               (limit,)).fetchall()
        return [(r[0], json.loads(r[1])) for r in rows]

    def mark_evidence(self, evidence_id: str, state: str, receipt: dict | None) -> None:
        with self._lock:
            self.db.execute("UPDATE evidence SET state=?, receipt=?, attempts=attempts+1 WHERE evidence_id=?",
                            (state, json.dumps(receipt) if receipt else None, evidence_id))

"""Student-created mock of the instructor market API (contract v1/v2). DEV/TEST ONLY.

Replays the dev CSV: the first WARMUP rows are history, then each OPEN event releases one more bar.
Scenario knobs (env or POST /mock/config): malformed rows, repairs, return/volatility/volume shifts, transient
errors. Auto-advance: OPEN for `window` seconds -> CLOSED briefly -> next OPEN ... -> FINISHED.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

CSV = os.getenv("MOCK_CSV", "/data/nvda.csv")
TOKEN = os.getenv("MOCK_TOKEN", "dev-token")
SESSION = os.getenv("MOCK_SESSION", "mock-01")

CFG = {
    "warmup": int(os.getenv("MOCK_WARMUP", "1000")),   # bars visible before first event
    "events": int(os.getenv("MOCK_EVENTS", "40")),
    "window": float(os.getenv("MOCK_WINDOW", "20")),   # seconds an event stays OPEN
    "gap": float(os.getenv("MOCK_GAP", "3")),          # seconds CLOSED between events
    "wait": float(os.getenv("MOCK_WAIT", "8")),        # seconds in WAITING at start
    "poll": int(os.getenv("MOCK_POLL", "2")),
    "malformed_events": [3, 11],                       # event numbers whose newest bar is malformed (repaired next event)
    "shift_from": int(os.getenv("MOCK_SHIFT_FROM", "15")),  # from this event: volatility x3, volume x4 (drift)
    "fail_503_every": 7,                               # every Nth prediction POST first answers 503 once
    "auto": os.getenv("MOCK_AUTO", "1") == "1",
}

app = FastAPI(title="mock-market")
lock = threading.Lock()
ST: dict = {}


def _load() -> list[dict]:
    df = pd.read_csv(CSV, dtype={"date": str})
    return df[["date", "open", "high", "low", "close", "volume"]].to_dict("records")


def _shift(bars: list[dict], start: int) -> list[dict]:
    """Synthetic regime change from index `start`: amplify daily moves x3 and volume x4 (valid OHLC kept)."""
    out = copy.deepcopy(bars)
    rng = np.random.default_rng(1)
    for i in range(max(start, 1), len(out)):
        prev = out[i - 1]["close"]
        r = np.log(bars[i]["close"] / bars[i - 1]["close"]) * 3 + rng.normal(0, 0.01)
        c = prev * float(np.exp(r))
        o = prev * float(np.exp(rng.normal(0, 0.01)))
        out[i].update(open=round(o, 4), close=round(c, 4), high=round(max(o, c) * 1.01, 4),
                      low=round(min(o, c) * 0.99, 4), volume=int(bars[i]["volume"] * 4))
    return out


def reset() -> None:
    with lock:
        base = _load()
        bars = _shift(base, CFG["warmup"] + CFG["shift_from"]) if CFG["shift_from"] >= 0 else base
        ST.clear()
        ST.update(bars=bars, phase="WAITING", event=0, t_phase=time.time(), predictions={}, evidence={},
                  post_count=0, failed_once=set())


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(t: datetime) -> str:
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _advance() -> None:
    if not CFG["auto"]:
        return
    el = time.time() - ST["t_phase"]
    ph = ST["phase"]
    if ph == "WAITING" and el > CFG["wait"]:
        _open_next()
    elif ph == "OPEN" and el > CFG["window"]:
        ST.update(phase="CLOSED", t_phase=time.time())
    elif ph == "CLOSED" and el > CFG["gap"]:
        _open_next()


def _open_next() -> None:
    n = ST["event"] + 1
    last_idx = CFG["warmup"] + n - 1
    if n > CFG["events"] or last_idx + 1 >= len(ST["bars"]):
        ST.update(phase="FINISHED", t_phase=time.time(), event=n - 1)
        return
    ST.update(phase="OPEN", event=n, t_phase=time.time())


def _visible() -> tuple[list[dict], str | None]:
    n = ST["event"]
    if ST["phase"] == "WAITING":
        return copy.deepcopy(ST["bars"][: CFG["warmup"]]), None
    upto = CFG["warmup"] + n  # bars [0, upto) visible; FINISHED also shows the final target-day bar
    if ST["phase"] == "FINISHED":
        upto += 1
    vis = copy.deepcopy(ST["bars"][:upto])
    if n in CFG["malformed_events"] and ST["phase"] != "FINISHED":
        vis[-1]["close"] = None            # malformed newest bar
        vis.append(dict(vis[-2]))          # plus a duplicate date
    return vis, vis[-1]["date"] if vis else None


def _session_body() -> dict:
    ph = ST["phase"]
    vis, as_of = _visible()
    ev = f"evt-{ST['event']:04d}" if ph in ("OPEN", "CLOSED") else None
    nxt = ST["bars"][CFG["warmup"] + ST["event"]]["date"] if ph in ("OPEN", "CLOSED") else None
    dl = _iso(datetime.fromtimestamp(ST["t_phase"] + CFG["window"], timezone.utc)) if ph == "OPEN" else None
    if ph in ("OPEN", "CLOSED"):
        as_of = ST["bars"][CFG["warmup"] + ST["event"] - 1]["date"]
    return {"session_id": SESSION, "symbol": "NVDA", "mode": "REPLAY", "phase": ph,
            "as_of": None if ph == "WAITING" else as_of, "next_session": nxt, "event_id": ev, "deadline_utc": dl,
            "poll_seconds": CFG["poll"],
            "evidence_deadline_utc": _iso(_now() + timedelta(minutes=10)) if ph == "FINISHED" else None}


def _auth(authorization: str | None):
    if authorization != f"Bearer {TOKEN}":
        return JSONResponse({"error_code": "UNAUTHORIZED", "message": "bad token"}, status_code=401)
    return None


@app.on_event("startup")
def _startup():
    reset()


@app.get("/v1/session")
def session(authorization: str | None = Header(None)):
    if (e := _auth(authorization)):
        return e
    with lock:
        _advance()
        return _session_body()


@app.get("/v1/bars")
def bars(limit: int = 750, authorization: str | None = Header(None)):
    if (e := _auth(authorization)):
        return e
    with lock:
        _advance()
        s = _session_body()
        vis, _ = _visible()
        return {"session_id": SESSION, "event_id": s["event_id"], "as_of": s["as_of"], "bars": vis[-limit:]}


REQUIRED = ["schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
            "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
            "drift_detected", "reason_code"]


@app.post("/v1/predictions")
async def predictions(req: Request, authorization: str | None = Header(None)):
    if (e := _auth(authorization)):
        return e
    p = await req.json()
    with lock:
        _advance()
        if sorted(p) != sorted(REQUIRED) or p["schema_version"] != "1.0" or p["session_id"] != SESSION:
            return JSONResponse({"error_code": "INVALID", "message": "schema/session"}, status_code=422)
        key = p["event_id"]
        canon = json.dumps(p, sort_keys=True)
        if key in ST["predictions"]:
            prev, rec = ST["predictions"][key]
            if prev == canon:
                return JSONResponse(rec, status_code=200)
            return JSONResponse({"error_code": "CONFLICT", "message": "conflicting duplicate"}, status_code=409)
        s = _session_body()
        if s["phase"] != "OPEN" or s["event_id"] != key:
            return JSONResponse({"error_code": "STALE", "message": "event not open"}, status_code=409)
        ST["post_count"] += 1
        if CFG["fail_503_every"] and ST["post_count"] % CFG["fail_503_every"] == 0 and key not in ST["failed_once"]:
            ST["failed_once"].add(key)
            ST["post_count"] -= 1
            return JSONResponse({"error_code": "UNAVAILABLE", "message": "try again"}, status_code=503,
                                headers={"Retry-After": "1"})
        rec = {"receipt_id": hashlib.md5(canon.encode()).hexdigest(), "accepted_at": _iso(_now()), "status": "ACCEPTED"}
        ST["predictions"][key] = (canon, rec)
        return JSONResponse(rec, status_code=201)


@app.post("/v1/agent-events")
async def agent_events(req: Request, authorization: str | None = Header(None)):
    if (e := _auth(authorization)):
        return e
    raw = await req.body()
    if len(raw) > 64 * 1024:
        return JSONResponse({"error_code": "TOO_LARGE", "message": "64KiB"}, status_code=413)
    p = json.loads(raw)
    keys = ["schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action", "outcome",
            "model_version", "details"]
    if sorted(p) != sorted(keys) or not isinstance(p["details"], dict) or not p["evidence_id"]:
        return JSONResponse({"error_code": "INVALID", "message": "schema"}, status_code=422)
    with lock:
        canon = json.dumps(p, sort_keys=True)
        if p["evidence_id"] in ST["evidence"]:
            prev, rec = ST["evidence"][p["evidence_id"]]
            return JSONResponse(rec, status_code=200) if prev == canon else JSONResponse(
                {"error_code": "CONFLICT", "message": "evidence_id reuse"}, status_code=409)
        rec = {"receipt_id": hashlib.md5(canon.encode()).hexdigest(), "accepted_at": _iso(_now()), "status": "ACCEPTED"}
        ST["evidence"][p["evidence_id"]] = (canon, rec)
        return JSONResponse(rec, status_code=201)


# ---- dev controls ----
@app.post("/mock/advance")
def mock_advance():
    with lock:
        if ST["phase"] == "OPEN":
            ST.update(phase="CLOSED", t_phase=time.time())
        else:
            _open_next()
        return _session_body()


@app.post("/mock/config")
async def mock_config(req: Request):
    CFG.update(await req.json())
    reset()
    return CFG


@app.get("/mock/state")
def mock_state():
    return {"phase": ST["phase"], "event": ST["event"], "n_predictions": len(ST["predictions"]),
            "n_evidence": len(ST["evidence"]),
            "predictions": {k: json.loads(v[0]) for k, v in ST["predictions"].items()}}

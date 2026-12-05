"""Student-hosted REST API (port 8000). Starts the agent automatically on startup (no manual commands).

D26: runtime connection setup. Opening the service URL in a browser shows a status page; while the replay
connection is not configured, a popup asks for the instructor's server URL + token (session ID is discovered
from GET /v1/session). Applying it switches the running agent into replay mode without a restart or redeploy.
This is connection configuration only (allowed after freeze); policy/thresholds stay frozen in policy.py.
Safety: an explicit DATA_MODE=offline refuses runtime config; once connected, changing it requires the current
token; the token is never returned, logged or written to evidence (only to the private /state volume).
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from nvda.agent import Agent
from nvda.config import Settings, get_settings, is_placeholder
from nvda.market_client import MarketClient
from nvda.ui import INDEX_HTML

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("nvda.api")
_agent: Agent | None = None
_thread: threading.Thread | None = None
_swap = threading.Lock()


def _keepalive(url: str, every: float, stop: threading.Event) -> None:
    """D21: free hosts (Render) sleep after 15 min without inbound traffic. Ping our own public URL
    through the host's proxy so the agent loop keeps polling. External cron (GitHub Actions) is the backup."""
    import httpx

    while not stop.wait(every):
        try:
            httpx.get(url.rstrip("/") + "/health", timeout=10)
        except Exception as e:  # noqa: BLE001 - best effort, never affects the agent
            logging.getLogger("keepalive").warning("self-ping failed: %r", e)


# ---------------------------------------------------------------- connection config (D26)
def _conn_file(s: Settings) -> Path:
    return Path(s.state_path) / "connection.json"


def _configured(s: Settings) -> bool:
    return s.data_mode == "replay" and not any(is_placeholder(v) for v in (s.market_api_url, s.market_api_token, s.session_id))


def _normalize_url(u: str) -> str:
    u = (u or "").strip().split("?")[0].split("#")[0].rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u.rstrip("/")


def _start_agent(s: Settings) -> None:
    global _agent, _thread
    _agent = Agent(s)
    _thread = None
    if s.agent_enabled:
        _thread = threading.Thread(target=_agent.run, daemon=True, name="agent")
        _thread.start()


def _swap_agent(s: Settings) -> None:
    """Stop the current agent loop (it finishes its current step) and start a new one with the new settings.
    The SQLite store, evidence and models are on the same volumes, so idempotency/receipts carry over."""
    old, t = _agent, _thread
    if old:
        old.stop()
    if t:
        t.join(timeout=30)
    _start_agent(s)


def _effective_settings() -> Settings:
    """Env settings, plus a previously applied runtime connection (persisted in /state) if env has none."""
    s = get_settings()
    f = _conn_file(s)
    if not s.offline_locked and not _configured(s) and f.exists():
        try:
            c = json.loads(f.read_text())
            s = s.model_copy(update={"data_mode": "replay", "market_api_url": c["market_api_url"],
                                     "market_api_token": c["market_api_token"], "session_id": c["session_id"]})
        except Exception as e:  # noqa: BLE001
            log.error("ignoring unreadable connection.json: %r", e)
    return s


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = _effective_settings()
    _start_agent(s)
    stop = threading.Event()
    url = os.environ.get("KEEPALIVE_URL") or os.environ.get("RENDER_EXTERNAL_URL")  # Render sets the latter itself
    if url:
        threading.Thread(target=_keepalive, args=(url, float(os.environ.get("KEEPALIVE_SECONDS", "600")), stop),
                         daemon=True, name="keepalive").start()
    yield
    stop.set()
    if _agent:
        _agent.stop()


app = FastAPI(title="NVDA Market Intelligence", version="1.0", lifespan=lifespan)


class ConnTest(BaseModel):
    market_api_url: str
    market_api_token: str


class ConnApply(ConnTest):
    session_id: str | None = None
    current_token: str | None = None


def _probe(url: str, token: str) -> dict:
    """One authenticated GET /v1/session against the given server; returns session info (never the token)."""
    r = MarketClient(url, token, 10.0).session()
    body = r.body if isinstance(r.body, dict) else {}
    keep = ("session_id", "symbol", "mode", "phase", "as_of", "next_session", "event_id", "deadline_utc", "poll_seconds")
    return {"ok": r.status == 200 and bool(body.get("session_id")), "http_status": r.status,
            "error": None if r.status == 200 else (body.get("error_code") or r.error or "unreachable"),
            "session": {k: body.get(k) for k in keep} if body else None}


def _conn_view() -> dict:
    a = _agent
    s = a.s if a else get_settings()
    return {"configurable": not s.offline_locked, "configured": _configured(s), "mode": s.data_mode,
            "state": a.state if a else "STARTING", "roll_no": s.roll_no,
            "market_api_url": None if is_placeholder(s.market_api_url) else s.market_api_url,
            "session_id": None if is_placeholder(s.session_id) else s.session_id,
            "token_set": not is_placeholder(s.market_api_token)}


@app.get("/config")
def config_get():
    return _conn_view()


@app.post("/config/test")
def config_test(body: ConnTest):
    url = _normalize_url(body.market_api_url)
    if not url.startswith(("http://", "https://")) or is_placeholder(body.market_api_token):
        return JSONResponse({"ok": False, "error": "URL must start with http(s):// and a token is required"}, status_code=422)
    return _probe(url, body.market_api_token.strip())


@app.post("/config")
def config_apply(body: ConnApply):
    with _swap:
        cur = _agent.s if _agent else get_settings()
        if cur.offline_locked:
            return JSONResponse({"ok": False, "error": "DATA_MODE=offline is set explicitly; runtime replay config is disabled"},
                                status_code=409)
        if _configured(cur) and not hmac.compare_digest((body.current_token or "").strip(), cur.market_api_token):
            return JSONResponse({"ok": False, "error": "already connected; provide current_token to change the connection"},
                                status_code=403)
        url, token = _normalize_url(body.market_api_url), body.market_api_token.strip()
        if not url.startswith(("http://", "https://")) or is_placeholder(token):
            return JSONResponse({"ok": False, "error": "URL must start with http(s):// and a token is required"}, status_code=422)
        session_id = (body.session_id or "").strip()
        probe = _probe(url, token)
        if is_placeholder(session_id):
            if not probe["ok"]:
                return JSONResponse({"ok": False, "error": f"could not read session from server: {probe['error']}",
                                     "http_status": probe["http_status"]}, status_code=422)
            session_id = probe["session"]["session_id"]
        new = cur.model_copy(update={"data_mode": "replay", "market_api_url": url, "market_api_token": token,
                                     "session_id": session_id})
        f = _conn_file(new)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"market_api_url": url, "market_api_token": token, "session_id": session_id}))
        os.replace(tmp, f)
        log.info("replay connection applied: url=%s session=%s (token not logged)", url, session_id)
        _swap_agent(new)
        return {"ok": True, **_conn_view(), "probe": {k: v for k, v in probe.items() if k != "error"}}


# ---------------------------------------------------------------- required endpoints
@app.get("/")
def index(request: Request):
    if "text/html" in request.headers.get("accept", ""):
        return HTMLResponse(INDEX_HTML)
    a = _agent
    return {"service": "NVDA Market Intelligence", "roll_no": get_settings().roll_no, "symbol": "NVDA",
            "state": a.state if a else "STARTING",
            "endpoints": ["/health", "/ready", "/prediction/latest", "/metrics", "/agent/status", "/config"],
            "repo": "https://github.com/Myt1x54/nvda-23i-0624", "source_commit": source_commit()}


def source_commit() -> str:
    """Commit the running build came from: Render sets RENDER_GIT_COMMIT, CI/Compose builds pass GIT_COMMIT."""
    return os.environ.get("RENDER_GIT_COMMIT") or os.environ.get("GIT_COMMIT") or "unknown"


@app.get("/health")
def health():
    return {"status": "ok", "roll_no": get_settings().roll_no}


@app.get("/ready")
def ready():
    a = _agent
    ok = bool(a and a.model is not None and a.state not in ("CONFIG_ERROR", "ERROR"))
    body = {"ready": ok, "model_version": (a.manifest or {}).get("model_version") if a else None,
            "state": a.state if a else None}
    return JSONResponse(body, status_code=200 if ok else 503)


@app.get("/prediction/latest")
def prediction_latest():
    if not _agent or not _agent.latest_prediction:
        return JSONResponse({"error_code": "NOT_FOUND", "message": "no prediction attempted yet"}, status_code=404)
    return _agent.latest_prediction


@app.get("/agent/status")
def agent_status():
    if not _agent:
        return {"roll_no": get_settings().roll_no, "last_event_id": None, "state": "STARTING", "last_action": None,
                "model_version": None, "drift_detected": False, "last_receipt_id": None}
    return _agent.status()


@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

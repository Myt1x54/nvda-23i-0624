"""Student-hosted REST API (port 8000). Starts the agent automatically on startup (no manual commands)."""
from __future__ import annotations

import logging
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from nvda.agent import Agent
from nvda.config import get_settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
_agent: Agent | None = None


def _keepalive(url: str, every: float, stop: threading.Event) -> None:
    """D21: free hosts (Render) sleep after 15 min without inbound traffic. Ping our own public URL
    through the host's proxy so the agent loop keeps polling. External cron (GitHub Actions) is the backup."""
    import httpx

    while not stop.wait(every):
        try:
            httpx.get(url.rstrip("/") + "/health", timeout=10)
        except Exception as e:  # noqa: BLE001 - best effort, never affects the agent
            logging.getLogger("keepalive").warning("self-ping failed: %r", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _agent
    s = get_settings()
    _agent = Agent(s)
    stop = threading.Event()
    if s.agent_enabled:
        threading.Thread(target=_agent.run, daemon=True, name="agent").start()
    url = os.environ.get("KEEPALIVE_URL") or os.environ.get("RENDER_EXTERNAL_URL")  # Render sets the latter itself
    if url:
        threading.Thread(target=_keepalive, args=(url, float(os.environ.get("KEEPALIVE_SECONDS", "600")), stop),
                         daemon=True, name="keepalive").start()
    yield
    stop.set()
    _agent.stop()


app = FastAPI(title="NVDA Market Intelligence", version="1.0", lifespan=lifespan)


@app.get("/")
def index():
    a = _agent
    return {"service": "NVDA Market Intelligence", "roll_no": get_settings().roll_no, "symbol": "NVDA",
            "state": a.state if a else "STARTING",
            "endpoints": ["/health", "/ready", "/prediction/latest", "/metrics", "/agent/status"],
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

"""D26: runtime replay connection via the browser popup (in-process mock market, no network, never the real API)."""
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

CSV = Path(__file__).resolve().parents[1] / "data" / "nvda.csv"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="dev CSV not present")
PH = "REPLACE_WITH_INSTRUCTOR_VALUE"


@pytest.fixture
def market(monkeypatch):
    import mock_market.server as srv

    monkeypatch.setattr(srv, "CSV", str(CSV))
    srv.CFG.update(auto=False, warmup=600, events=6, malformed_events=[], shift_from=-1, fail_503_every=0)
    srv.reset()
    return srv, TestClient(srv.app)


def _app(monkeypatch, tmp_path, market_client, mode="replay"):
    import nvda.agent as agent_mod
    import nvda.api as api
    from nvda.config import get_settings
    from nvda.market_client import MarketClient

    real = MarketClient

    def fake(url, token, timeout=10.0, http=None):  # route the configured URL to the in-process mock
        return real(url, token, timeout, http=market_client)

    monkeypatch.setattr(api, "MarketClient", fake)
    monkeypatch.setattr(agent_mod, "MarketClient", fake)
    for k, v in {"DATA_MODE": mode, "MARKET_API_URL": PH, "MARKET_API_TOKEN": PH, "SESSION_ID": PH,
                 "ROLL_NO": "23I-0624", "POLL_SECONDS": "0.05", "DATASET_PATH": str(CSV),
                 "EVIDENCE_PATH": str(tmp_path / "ev"), "STATE_PATH": str(tmp_path / "st"),
                 "MODELS_PATH": str(tmp_path / "models"), "MLFLOW_TRACKING_URI": ""}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("RENDER_EXTERNAL_URL", raising=False)
    monkeypatch.delenv("KEEPALIVE_URL", raising=False)
    get_settings.cache_clear()
    return api


def test_popup_connects_and_agent_starts_polling(monkeypatch, tmp_path, market):
    srv, mc = market
    api = _app(monkeypatch, tmp_path, mc)
    with TestClient(api.app) as c:
        page = c.get("/", headers={"accept": "text/html"})
        assert page.status_code == 200 and "Connect to the market replay server" in page.text
        assert c.get("/").json()["roll_no"] == "23I-0624"  # JSON for non-browser clients
        cfg = c.get("/config").json()
        assert cfg["configurable"] and not cfg["configured"] and c.get("/agent/status").json()["state"] == "CONFIG_ERROR"

        t = c.post("/config/test", json={"market_api_url": "http://mock.example/v1/", "market_api_token": "dev-token"}).json()
        assert t["ok"] and t["session"]["session_id"] == "mock-01"
        bad = c.post("/config/test", json={"market_api_url": "http://mock.example", "market_api_token": "WRONG"}).json()
        assert not bad["ok"] and bad["http_status"] == 401

        r = c.post("/config", json={"market_api_url": "http://mock.example/v1", "market_api_token": "dev-token"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["configured"] and body["session_id"] == "mock-01" and body["market_api_url"] == "http://mock.example"
        assert "dev-token" not in r.text and "dev-token" not in c.get("/config").text

        deadline = time.time() + 20  # agent now polls: WAITING warm-up trains a model, then predicts OPEN events
        while time.time() < deadline and c.get("/agent/status").json()["state"] in ("CONFIG_ERROR", "STARTING"):
            time.sleep(0.1)
        assert c.get("/agent/status").json()["state"] not in ("CONFIG_ERROR", "STARTING")
        while time.time() < deadline and api._agent.model is None:
            time.sleep(0.1)
        mc.post("/mock/advance")
        while time.time() < deadline and not mc.get("/mock/state").json()["n_predictions"]:
            time.sleep(0.1)
        assert mc.get("/mock/state").json()["n_predictions"] >= 1  # automatic submission after connecting

        # connected -> changing requires the current token
        assert c.post("/config", json={"market_api_url": "http://evil.example", "market_api_token": "x"}).status_code == 403
        assert c.post("/config", json={"market_api_url": "http://evil.example", "market_api_token": "x",
                                       "current_token": "nope"}).status_code == 403
        assert (tmp_path / "st" / "connection.json").exists()
        assert "dev-token" not in (tmp_path / "ev" / "agent_events.jsonl").read_text()


def test_explicit_offline_refuses_runtime_config(monkeypatch, tmp_path, market):
    srv, mc = market
    api = _app(monkeypatch, tmp_path, mc, mode="offline")
    with TestClient(api.app) as c:
        assert c.get("/config").json()["configurable"] is False
        r = c.post("/config", json={"market_api_url": "http://mock.example", "market_api_token": "dev-token"})
        assert r.status_code == 409
        assert mc.get("/mock/state").json()["n_predictions"] == 0


def test_bad_input_rejected(monkeypatch, tmp_path, market):
    srv, mc = market
    api = _app(monkeypatch, tmp_path, mc)
    with TestClient(api.app) as c:
        assert c.post("/config", json={"market_api_url": "ftp://x", "market_api_token": "t"}).status_code == 422
        assert c.post("/config", json={"market_api_url": "http://mock.example", "market_api_token": PH}).status_code == 422
        r = c.post("/config", json={"market_api_url": "http://mock.example", "market_api_token": "WRONG"})
        assert r.status_code == 422 and not c.get("/config").json()["configured"]

"""Agent integration tests against the in-process mock market (no network, never the real API)."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nvda import policy
from nvda.agent import Agent
from nvda.config import Settings
from nvda.market_client import MarketClient

CSV = Path(__file__).resolve().parents[1] / "data" / "nvda.csv"
pytestmark = pytest.mark.skipif(not CSV.exists(), reason="dev CSV not present")


@pytest.fixture
def mock(monkeypatch):
    import mock_market.server as srv

    monkeypatch.setattr(srv, "CSV", str(CSV))
    srv.CFG.update(auto=False, warmup=600, events=8, malformed_events=[3], shift_from=-1, fail_503_every=0)
    srv.reset()
    client = TestClient(srv.app)
    yield srv, client


def make_agent(tmp_path, client, **kw):
    s = Settings(roll_no="23I-0624", data_mode="replay", market_api_url="http://testserver", market_api_token="dev-token",
                 session_id="mock-01", evidence_path=str(tmp_path / "ev"), state_path=str(tmp_path / "st"),
                 models_path=str(tmp_path / "models"), dataset_path=str(CSV), mlflow_tracking_uri="", **kw)
    return Agent(s, client=MarketClient("http://testserver", "dev-token", http=client))


def step(srv, client, agent):
    """Advance mock to next OPEN event and let the agent handle it."""
    sess = client.post("/mock/advance").json()
    if sess["phase"] == "CLOSED":
        agent.on_closed(sess)
        sess = client.post("/mock/advance").json()
    if sess["phase"] == "OPEN":
        agent.on_open(sess)
    return sess


def jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines()] if Path(p).exists() else []


def test_full_replay_flow(tmp_path, mock):
    srv, client = mock
    a = make_agent(tmp_path, client)
    a.on_waiting()
    assert a.model is not None, "model trained during warm-up"
    for _ in range(5):
        step(srv, client, a)
    st = client.get("/mock/state").json()
    assert st["n_predictions"] == 5
    preds = st["predictions"]
    assert preds["evt-0003"]["status"] == "ABSTAINED" and preds["evt-0003"]["reason_code"] == "INVALID_DATA"
    ok = preds["evt-0001"]
    assert ok["status"] == "PREDICTED" and 0 <= ok["probability_up"] <= 1
    assert ok["direction"] == ("UP" if ok["probability_up"] > 0.5 else "DOWN")
    assert ok["trained_through"] <= ok["as_of"]
    assert len(ok["data_sha256"]) == 64 and len(ok["model_sha256"]) == 64
    # evidence files
    lines = jsonl(tmp_path / "ev" / "predictions.jsonl")
    assert {l["event_id"] for l in lines} == set(preds)
    assert all("Bearer" not in json.dumps(l) and "dev-token" not in json.dumps(l) for l in lines)
    actions = [e["action"] for e in jsonl(tmp_path / "ev" / "agent_events.jsonl")]
    assert actions.count("DRIFT_CHECK") >= 5 and "ABSTAIN" in actions and "VALIDATE" in actions
    # central evidence queued: a DRIFT_CHECK per processed event
    queued = [p for _, p in a.store.pending_evidence(1000)]
    assert sum(p["action"] == "DRIFT_CHECK" for p in queued) >= 5
    assert len({p["evidence_id"] for p in queued}) == len(queued)
    # snapshots archived raw (malformed one preserved as received)
    raw3 = json.loads((tmp_path / "ev" / "snapshots" / "evt-0003.json").read_text())
    assert raw3["bars"][-2]["close"] is None or any(b["close"] is None for b in raw3["bars"])
    # labels mature for earlier events
    assert len(a.store.matured(100)) >= 3


def test_repeated_poll_and_restart_do_not_resubmit(tmp_path, mock):
    srv, client = mock
    a = make_agent(tmp_path, client)
    a.on_waiting()
    sess = step(srv, client, a)
    first = client.get("/mock/state").json()["predictions"][sess["event_id"]]
    a.on_open(sess)  # repeated poll of the same OPEN event
    b = make_agent(tmp_path, client)  # simulated restart with same volumes
    b.load_model()
    b.on_open(sess)
    st = client.get("/mock/state").json()
    assert st["n_predictions"] == 1
    assert st["predictions"][sess["event_id"]] == first
    assert len(jsonl(tmp_path / "ev" / "predictions.jsonl")) == 1
    assert b.store.get_event("mock-01", sess["event_id"])["state"] == "ACCEPTED"


def test_restart_mid_session_on_empty_disk_still_predicts(tmp_path, mock):
    """B11: an ephemeral host (Render free) can restart during OPEN with no model and no warm-up."""
    srv, client = mock
    sess = client.post("/mock/advance").json()
    while sess["phase"] != "OPEN":
        sess = client.post("/mock/advance").json()
    a = make_agent(tmp_path, client)  # brand-new empty volumes, warm-up never ran
    assert not a.load_model()
    a.on_open(sess)
    pred = client.get("/mock/state").json()["predictions"][sess["event_id"]]
    assert pred["status"] == "PREDICTED" and pred["reason_code"] == "OK"
    assert a.model is not None


def test_diagnose_verifies_evidence_and_detects_tampering(tmp_path, mock, capsys):
    from nvda import diagnose
    srv, client = mock
    a = make_agent(tmp_path, client)
    a.on_waiting()
    for _ in range(4):
        step(srv, client, a)
    ev, models = str(tmp_path / "ev"), str(tmp_path / "models")
    assert diagnose.main(["--evidence", ev, "--models", models]) == 0
    assert diagnose.main(["evt-0003", "--evidence", ev, "--models", models]) == 0
    assert "INVALID_DATA" in capsys.readouterr().out
    snap = tmp_path / "ev" / "snapshots" / "evt-0002.json"
    body = json.loads(snap.read_text())
    body["bars"][-1]["close"] = body["bars"][-1]["close"] + 1.0  # tamper with archived input
    snap.write_text(json.dumps(body))
    assert diagnose.main(["--evidence", ev, "--models", models]) == 1


def test_wrong_token_is_config_error_and_never_submits(tmp_path, mock):
    srv, client = mock
    s = Settings(roll_no="23I-0624", data_mode="replay", market_api_url="http://testserver", market_api_token="WRONG",
                 session_id="mock-01", evidence_path=str(tmp_path / "ev"), state_path=str(tmp_path / "st"),
                 models_path=str(tmp_path / "models"), dataset_path=str(CSV), mlflow_tracking_uri="", poll_seconds=0.01)
    a = Agent(s, client=MarketClient("http://testserver", "WRONG", http=client))
    import threading
    threading.Timer(0.5, a.stop).start()
    a.run_replay()  # must return cleanly when stopped, not crash
    assert a.state == "CONFIG_ERROR"
    assert client.get("/mock/state").json()["n_predictions"] == 0
    assert "WRONG" not in (tmp_path / "ev" / "agent_events.jsonl").read_text()


def test_bars_outage_and_mismatched_snapshot_never_submit(tmp_path, mock, monkeypatch):
    srv, client = mock
    a = make_agent(tmp_path, client)
    a.on_waiting()
    sess = client.post("/mock/advance").json()
    while sess["phase"] != "OPEN":
        sess = client.post("/mock/advance").json()
    from nvda.market_client import Response as Resp
    monkeypatch.setattr(a.client, "bars", lambda limit: Resp(500, None, "boom"))
    a.on_open(sess)
    assert client.get("/mock/state").json()["n_predictions"] == 0  # no fabricated prediction on outage
    stale = {"session_id": sess["session_id"], "event_id": "evt-9999", "as_of": "1999-01-01", "bars": []}
    monkeypatch.setattr(a.client, "bars", lambda limit: Resp(200, stale, None))
    a.on_open(sess)
    assert client.get("/mock/state").json()["n_predictions"] == 0  # snapshot for another event is discarded
    monkeypatch.undo()
    a.on_open(sess)  # recovers on the next poll
    assert client.get("/mock/state").json()["predictions"][sess["event_id"]]["status"] == "PREDICTED"


def test_transient_503_is_retried_with_identical_payload(tmp_path, mock):
    srv, client = mock
    srv.CFG["fail_503_every"] = 1
    a = make_agent(tmp_path, client)
    a.on_waiting()
    sess = step(srv, client, a)
    lines = jsonl(tmp_path / "ev" / "predictions.jsonl")
    assert [l["http_status"] for l in lines] == [503, 201]
    assert lines[0]["payload"] == lines[1]["payload"]
    assert lines[1]["receipt"]["status"] == "ACCEPTED"
    assert a.last_receipt_id == lines[1]["receipt"]["receipt_id"]


def test_stale_event_409_not_blindly_retried(tmp_path, mock):
    srv, client = mock
    a = make_agent(tmp_path, client)
    a.on_waiting()
    sess = client.post("/mock/advance").json()
    client.post("/mock/advance")  # event closes before we submit
    a.on_open(sess)
    lines = jsonl(tmp_path / "ev" / "predictions.jsonl")
    assert [l["http_status"] for l in lines] == [409]
    assert a.store.get_event("mock-01", sess["event_id"])["state"] == "FAILED"


def test_drift_triggers_retrain_and_gate(tmp_path, mock, monkeypatch):
    srv, client = mock
    monkeypatch.setattr(policy, "PSI_THRESHOLD", -1.0)  # force actionable drift
    a = make_agent(tmp_path, client)
    a.on_waiting()
    step(srv, client, a)
    for t in __import__("threading").enumerate():
        if t.name == "retrain":
            t.join(60)
    actions = [(e["action"], e["outcome"]) for e in jsonl(tmp_path / "ev" / "agent_events.jsonl")]
    names = [x[0] for x in actions]
    assert "RETRAIN_REQUESTED" in names and "QUALITY_CHECK" in names
    assert ("PROMOTE" in names) or ("REJECT" in names)
    assert a.drift_detected is True


def test_replay_without_credentials_refuses(tmp_path):
    s = Settings(data_mode="replay", market_api_url="", market_api_token="", session_id="",
                 evidence_path=str(tmp_path / "ev"), state_path=str(tmp_path / "st"), models_path=str(tmp_path / "m"))
    a = Agent(s)
    a.run()
    assert a.state == "CONFIG_ERROR" and a.client is None


def test_replay_with_placeholders_refuses(tmp_path):
    """Instructor asked for placeholders until keys are issued: placeholders must count as missing (no API calls)."""
    ph = "REPLACE_WITH_INSTRUCTOR_VALUE"
    s = Settings(roll_no="23I-0624", data_mode="replay", market_api_url=ph, market_api_token=ph, session_id="<session>",
                 evidence_path=str(tmp_path / "ev"), state_path=str(tmp_path / "st"), models_path=str(tmp_path / "m"))
    assert s.replay_config_errors() == ["missing MARKET_API_URL", "missing MARKET_API_TOKEN", "missing SESSION_ID"]
    a = Agent(s)
    a.run()
    assert a.state == "CONFIG_ERROR" and a.client is None


@pytest.mark.parametrize("mode,url,token,session,expected", [
    ("auto", "https://central.example", "tok", "s-01", "replay"),   # instructor .env without DATA_MODE
    ("auto", "REPLACE_WITH_INSTRUCTOR_VALUE", "tok", "s-01", "offline"),
    ("auto", "", "", "", "offline"),
    ("offline", "https://central.example", "tok", "s-01", "offline"),  # explicit offline always wins
    ("replay", "", "", "", "replay"),  # explicit replay -> refuses later with CONFIG_ERROR
])
def test_data_mode_auto_resolution(mode, url, token, session, expected, tmp_path):
    s = Settings(data_mode=mode, market_api_url=url, market_api_token=token, session_id=session,
                 evidence_path=str(tmp_path / "ev"), state_path=str(tmp_path / "st"), models_path=str(tmp_path / "m"))
    assert s.data_mode == expected


def test_offline_mode_never_builds_a_market_client(tmp_path):
    s = Settings(data_mode="offline", market_api_url="http://should-not-be-used", market_api_token="x",
                 evidence_path=str(tmp_path / "ev"), state_path=str(tmp_path / "st"), models_path=str(tmp_path / "m"),
                 dataset_path=str(CSV))
    a = Agent(s)
    assert a.client is None


def test_make_train_uses_visible_replay_bars_and_agent_reloads(tmp_path, mock, monkeypatch):
    """Spec: `make train` uses currently visible data during replay; a model promoted outside the loop serves next."""
    from nvda import train_cli

    srv, client = mock
    a = make_agent(tmp_path, client)
    a.on_waiting()
    for _ in range(3):
        step(srv, client, a)
    visible_through = a.store.all_bars()[-1]["date"]
    monkeypatch.setattr(policy, "GATE_BASELINE_TOLERANCE", 1.0)
    monkeypatch.setattr(policy, "GATE_INCUMBENT_TOLERANCE", 1.0)
    for k, v in {"DATA_MODE": "replay", "MARKET_API_URL": "http://testserver", "MARKET_API_TOKEN": "dev-token",
                 "SESSION_ID": "mock-01"}.items():
        monkeypatch.setenv(k, v)
    out = train_cli.main(["--state", str(tmp_path / "st"), "--models", str(tmp_path / "models"),
                          "--evidence", str(tmp_path / "ev"), "--csv", str(CSV)])
    assert out["data_source"] == "state_store_visible_bars"
    assert out["outcome"] == "promoted"
    man = out["manifest"]
    assert man["trained_through"] <= visible_through and man["data_version"].startswith("replay-visible-")
    new_v = man["model_version"]
    assert a.manifest["model_version"] != new_v
    sess = step(srv, client, a)
    assert client.get("/mock/state").json()["predictions"][sess["event_id"]]["model_version"] == new_v

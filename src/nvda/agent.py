"""Operational agent: polls the market API, decides among tools (fetch / validate / drift / predict / submit /
retrain / abstain), executes them and persists traces. Rule-based policy, no LLM.

States (GET /agent/status .state):
  STARTING, CONFIG_ERROR, IDLE_OFFLINE, WAITING, PROCESSING, SUBMITTED, CLOSED, FINISHED, STOPPED, ERROR
Actions (.last_action): FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT,
  PREDICT, SUBMIT, ABSTAIN, ERROR
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import pandas as pd

from nvda import metrics as M
from nvda import policy
from nvda.config import Settings
from nvda.contract import build_envelope
from nvda.data import canonical_sha256, load_csv_bars, validate_bars
from nvda.drift import data_drift, performance_drift, unsafe_input
from nvda.evidence import Evidence, utcnow
from nvda.features import latest_feature_row, build_dataset
from nvda.market_client import MarketClient, parse_deadline
from nvda.model import baseline_prob
from nvda.registry import Registry, training_cycle
from nvda.store import Store

log = logging.getLogger("nvda.agent")


class Agent:
    def __init__(self, s: Settings, client: MarketClient | None = None):
        self.s = s
        self.store = Store(f"{s.state_path}/agent.db")
        self.ev = Evidence(s.evidence_path)
        self.reg = Registry(s.models_path)
        self.client = client
        if s.data_mode == "replay" and client is None and not s.replay_config_errors():
            self.client = MarketClient(s.market_api_url, s.market_api_token, s.http_timeout)
        self.model = None
        self.manifest: dict | None = None
        self.state = "STARTING"
        self.last_action: str | None = None
        self.last_event_id: str | None = self.store.get("last_event_id")
        self.drift_detected = bool(self.store.get("drift_detected", False))
        self.last_receipt_id: str | None = self.store.get("last_receipt_id")
        self.latest_prediction: dict | None = self.store.get("latest_prediction")
        self.session_id = s.session_id or ("offline" if s.data_mode == "offline" else "")
        self._stop = threading.Event()
        self._retrain_lock = threading.Lock()
        self._retraining = False
        self.evidence_deadline: float | None = None
        self.finished = False

    # ------------------------------------------------------------------ helpers
    def status(self) -> dict[str, Any]:
        return {"roll_no": self.s.roll_no, "last_event_id": self.last_event_id, "state": self.state,
                "last_action": self.last_action, "model_version": (self.manifest or {}).get("model_version"),
                "drift_detected": self.drift_detected, "last_receipt_id": self.last_receipt_id,
                "mode": self.s.data_mode, "retraining": self._retraining}

    def trace(self, action: str, outcome: str, details: dict, event_id: str | None = None, central: bool = True) -> dict:
        """Local agent_events.jsonl + (replay only) queue for central POST /v1/agent-events."""
        self.last_action = action
        mv = (self.manifest or {}).get("model_version")
        self.ev.agent_event(roll_no=self.s.roll_no, session_id=self.session_id, event_id=event_id, action=action,
                            outcome=outcome, model_version=mv, details=details)
        log.info("%s %s %s", action, outcome, event_id)
        evidence_id = None
        if central and self.s.data_mode == "replay":
            seq = int(self.store.get("evidence_seq", 0)) + 1
            self.store.put("evidence_seq", seq)
            evidence_id = f"{seq:05d}-{action.lower()}-{event_id or 'session'}"[:128]
            payload = {"schema_version": "1.0", "roll_no": self.s.roll_no, "session_id": self.session_id,
                       "event_id": event_id, "evidence_id": evidence_id, "timestamp_utc": utcnow(), "action": action,
                       "outcome": outcome, "model_version": mv, "details": details}
            self.store.add_evidence(evidence_id, payload)
        return {"evidence_id": evidence_id}

    def load_model(self) -> bool:
        got = self.reg.load_current()
        if got:
            self.model, self.manifest = got
        else:
            self.model, self.manifest = None, None
        M.set_model(self.manifest)
        return self.model is not None

    def history_df(self, as_of: str | None = None) -> pd.DataFrame:
        df = pd.DataFrame(self.store.all_bars(), columns=["date", "open", "high", "low", "close", "volume"])
        if as_of is not None:
            df = df[df["date"] <= as_of]
        return df.reset_index(drop=True)

    def ensure_model(self, df: pd.DataFrame, data_sha: str | None, data_version: str) -> None:
        if self.load_model():
            return
        self.trace("TRAIN", "STARTED", {"reason": "no serving model at startup", "n_rows": len(df), "data_version": data_version})
        res = training_cycle(self.reg, df, data_sha, data_version, self.s.evidence_path)
        self._record_training(res, trigger={"reason": "bootstrap"}, event_id=None)
        self.load_model()

    # ------------------------------------------------------------------ main loop
    def run(self) -> None:
        """Supervisor: an unexpected crash is logged as evidence and the loop restarts (B12), never stays dead."""
        if self.s.data_mode != "offline":
            errs = self.s.replay_config_errors()
            if errs:
                self.state = "CONFIG_ERROR"
                self.trace("ERROR", "CONFIG_ERROR", {"errors": errs}, central=False)
                log.error("replay mode refused to start: %s", errs)
                return
            threading.Thread(target=self.evidence_loop, daemon=True, name="evidence").start()
        backoff = 5.0
        while not self._stop.is_set():
            M.AGENT_UP.set(1)
            try:
                if self.s.data_mode == "offline":
                    self.run_offline()
                else:
                    self.run_replay()
                return  # FINISHED or stopped
            except Exception as e:  # noqa: BLE001
                log.exception("agent crashed; restarting in %.0fs", backoff)
                self.state = "ERROR"
                self.trace("ERROR", "CRASH_RESTART", {"error": repr(e), "restart_in_s": backoff}, central=False)
            finally:
                M.AGENT_UP.set(0)
            self._stop.wait(backoff)
            backoff = min(backoff * 2, 60.0)

    def stop(self) -> None:
        self._stop.set()

    # ------------------------------------------------------------------ offline mode (never contacts central API)
    def run_offline(self) -> None:
        bars = load_csv_bars(self.s.dataset_path)
        rep = validate_bars(bars)
        if rep.n_invalid:
            M.VALIDATION_FAILURES.inc(rep.n_invalid)
        self.store.merge_bars(rep.valid.to_dict("records"), set(rep.valid["date"]), "offline")
        self.ensure_model(rep.valid, canonical_sha256(bars), "v2-offline")
        df = rep.valid
        as_of = str(df["date"].iloc[-1])
        dd = data_drift(df, (self.manifest or {}).get("trained_through"))
        self.drift_detected = dd["detected"]
        M.DRIFT.set(int(dd["detected"]))
        self.trace("DRIFT_CHECK", dd["status"], dd)
        payload, _ = self.decide(df, as_of, None, event_id=None, data_sha=canonical_sha256(bars), drift=dd["detected"])
        self.latest_prediction = payload
        self.store.put("latest_prediction", payload)
        self.state = "IDLE_OFFLINE"
        while not self._stop.wait(5):
            pass

    # ------------------------------------------------------------------ replay mode
    def run_replay(self) -> None:
        self.state = "WAITING"
        self.load_model()
        sleep = self.s.poll_seconds
        while not self._stop.is_set():
            r = self.client.session()
            if r.status != 200 or not isinstance(r.body, dict):
                self.last_action = "FETCH"
                if r.status in (401, 403):
                    self.state = "CONFIG_ERROR"
                    self.trace("ERROR", f"HTTP_{r.status}", {"endpoint": "/v1/session", "error": r.error}, central=False)
                self._stop.wait(r.retry_after or sleep)
                continue
            sess = r.body
            sleep = float(sess.get("poll_seconds") or self.s.poll_seconds)
            phase = sess.get("phase")
            M.POLLS.labels(phase=str(phase)).inc()
            if sess.get("session_id") and self.s.session_id and sess["session_id"] != self.s.session_id:
                self.state = "CONFIG_ERROR"
                self.trace("ERROR", "SESSION_MISMATCH", {"expected": self.s.session_id, "got": sess.get("session_id")}, central=False)
                self._stop.wait(sleep)
                continue
            self.evidence_deadline = parse_deadline(sess.get("evidence_deadline_utc")) or self.evidence_deadline
            try:
                if phase == "WAITING":
                    self.on_waiting()
                elif phase == "OPEN":
                    self.on_open(sess)
                elif phase == "CLOSED":
                    self.on_closed(sess)
                elif phase == "FINISHED":
                    self.on_finished(sess)
                    break
            except Exception as e:  # noqa: BLE001 - never let one event kill the listener
                log.exception("event handling failed")
                self.trace("ERROR", "EXCEPTION", {"error": repr(e), "phase": phase}, event_id=sess.get("event_id"))
            self._stop.wait(sleep)

    def on_waiting(self) -> None:
        self.state = "WAITING"
        if self.store.get("warmup_done") and self.model is not None:
            return
        r = self.client.bars(self.s.bars_limit)
        if r.status == 200 and isinstance(r.body, dict):
            bars = r.body.get("bars") or []
            self.ev.save_snapshot("warmup", r.body)
            rep = validate_bars(bars)
            if rep.n_invalid:
                M.VALIDATION_FAILURES.inc(rep.n_invalid)
            self.store.merge_bars(rep.valid.to_dict("records"), set(rep.valid["date"]), "warmup")
            self.trace("FETCH", "WARMUP", {"n_bars": len(bars), "n_valid": len(rep.valid), "n_invalid": rep.n_invalid})
        if self.model is None:
            df = self.history_df()
            if len(df) == 0:  # fall back to the mounted development CSV
                bars = load_csv_bars(self.s.dataset_path)
                rep = validate_bars(bars)
                self.store.merge_bars(rep.valid.to_dict("records"), set(rep.valid["date"]), "dev-csv")
                df = rep.valid
            self.ensure_model(df, canonical_sha256(df.to_dict("records")), "warmup")
        self.store.put("warmup_done", True)

    def on_open(self, sess: dict) -> None:
        eid = sess.get("event_id")
        existing = self.store.get_event(self.session_id, eid)
        if existing:
            if existing["state"] == "PENDING":  # transient failure earlier -> identical retry, never a new decision
                self.submit(existing["payload"], sess)
            return
        self.process_event(sess)

    def on_closed(self, sess: dict) -> None:
        self.state = "CLOSED"
        for e in self.store.pending_events(self.session_id):  # identical retry may recover a receipt
            self.submit(e["payload"], sess, max_attempts=1)

    def on_finished(self, sess: dict) -> None:
        self.state = "FINISHED"
        r = self.client.bars(self.s.bars_limit)
        if r.status == 200 and isinstance(r.body, dict):
            self.ev.save_snapshot("finished", r.body)
            rep = validate_bars(r.body.get("bars") or [])
            self.store.merge_bars(rep.valid.to_dict("records"), set(rep.valid["date"]), "finished")
            self.settle_labels(sess.get("as_of"))
        self.trace("FETCH", "FINISHED", {"as_of": sess.get("as_of"), "matured": len(self.store.matured(10000))}, central=True)
        self.finished = True
        # evidence_loop keeps delivering until the evidence deadline; wait for retraining to finish
        while self._retraining and not self._stop.wait(2):
            pass

    # ------------------------------------------------------------------ one OPEN event
    def process_event(self, sess: dict) -> None:
        t0 = time.time()
        self.state = "PROCESSING"
        eid, as_of, target = sess["event_id"], sess["as_of"], sess.get("next_session")
        cur_v = self.reg.current_version()
        if cur_v and cur_v != (self.manifest or {}).get("model_version") and not self._retraining:
            self.load_model()  # B13: pick up a model promoted outside this loop (e.g. `make train`) before deciding
        r = self.client.bars(self.s.bars_limit)
        self.last_action = "FETCH"
        if r.status != 200 or not isinstance(r.body, dict):
            self.trace("FETCH", f"HTTP_{r.status}", {"error": r.error}, event_id=eid)
            return  # re-poll; deadline handling via next loop
        body = r.body
        if (body.get("session_id"), body.get("event_id"), body.get("as_of")) != (sess.get("session_id"), eid, as_of):
            self.trace("FETCH", "EVENT_MISMATCH_DISCARDED", {"session": [sess.get("session_id"), eid, as_of],
                       "bars": [body.get("session_id"), body.get("event_id"), body.get("as_of")]}, event_id=eid)
            return
        self.last_event_id = eid
        self.store.put("last_event_id", eid)
        bars = body.get("bars") or []
        snap = self.ev.save_snapshot(f"{eid}", body)
        data_sha = canonical_sha256(bars)

        rep = validate_bars(bars)
        as_of_valid = as_of in set(rep.valid["date"]) if len(rep.valid) else False
        if rep.n_invalid:
            M.VALIDATION_FAILURES.inc(rep.n_invalid)
        self.trace("VALIDATE", "FAILED" if rep.n_invalid else "OK",
                   {**rep.summary(), "snapshot": snap, "data_sha256": data_sha, "as_of_valid": as_of_valid}, event_id=eid,
                   central=bool(rep.n_invalid))
        self.store.merge_bars(rep.valid.to_dict("records"), set(rep.valid["date"]), eid)
        df = self.history_df(as_of)
        self.settle_labels(as_of)
        if self.model is None and len(df) and not self.load_model():
            # B11: restarted mid-session on an empty disk (e.g. ephemeral host) -> train from this event's bars
            self.ensure_model(df, data_sha, f"recovery-{eid}")

        dd = data_drift(df, (self.manifest or {}).get("trained_through"))
        pdft = performance_drift(self.store.matured(policy.PERF_WINDOW))
        drift = dd["detected"] or pdft["detected"]
        self.drift_detected = drift
        self.store.put("drift_detected", drift)
        M.DRIFT.set(int(drift))
        for k, v in (dd.get("psi") or {}).items():
            M.DRIFT_PSI.labels(feature=k).set(v)
        if pdft.get("model_brier") is not None:
            M.ROLLING_BRIER.labels(who="model").set(pdft["model_brier"])
            M.ROLLING_BRIER.labels(who="baseline").set(pdft["baseline_brier"])
        de = self.trace("DRIFT_CHECK", "DETECTED" if drift else "OK",
                        {"data": dd, "performance": pdft, "statistic": dd.get("statistic"), "threshold": policy.PSI_THRESHOLD,
                         "window": policy.PSI_RECENT_WINDOW, "detected": drift}, event_id=eid)

        payload, _ = self.decide(df if as_of_valid else df.iloc[0:0], as_of, target, eid, data_sha, drift,
                                 invalid=not as_of_valid, sess=sess)
        M.LATENCY.observe(time.time() - t0)
        self.maybe_retrain(drift, de["evidence_id"], dd, pdft, df, data_sha, eid)

    def decide(self, df: pd.DataFrame, as_of: str, target: str | None, event_id: str | None, data_sha: str | None,
               drift: bool, invalid: bool = False, sess: dict | None = None) -> tuple[dict, bool]:
        reason, p, details = "OK", None, {}
        if invalid:
            reason = "INVALID_DATA"
        elif self.model is None:
            reason = "MODEL_UNAVAILABLE"
        else:
            row = latest_feature_row(df)
            if row is None:
                reason = "INSUFFICIENT_DATA"
            else:
                u = unsafe_input(df)
                details["unsafe_check"] = u
                if u["unsafe"]:
                    reason = "DRIFT_UNSAFE"
                else:
                    p = float(self.model.predict_proba_up(row)[0])
        if reason == "OK" and data_sha is None:
            reason = "INVALID_DATA"
        man = self.manifest if reason != "MODEL_UNAVAILABLE" else None
        payload = build_envelope(roll_no=self.s.roll_no, session_id=self.session_id, event_id=event_id, as_of=as_of,
                                 target_date=target, probability_up=p, manifest=man, data_sha256=data_sha,
                                 drift_detected=drift, reason_code=reason)
        ds = build_dataset(df) if len(df) else None
        base_p = baseline_prob(ds["label"].dropna().values) if ds is not None and len(ds) else None
        action = "PREDICT" if reason == "OK" else "ABSTAIN"
        self.trace(action, reason, {"probability_up": p, "direction": payload["direction"], "as_of": as_of,
                                    "target_date": target, "baseline_p": base_p, **details},
                   event_id=event_id, central=reason != "OK")
        self.latest_prediction = payload
        self.store.put("latest_prediction", payload)
        if p is not None:
            M.LAST_PROB.set(p)
        if event_id is None:  # offline: local only, no central submission
            return payload, False
        if not self.store.save_decision(payload, base_p, utcnow()):  # already decided -> never a second decision
            return self.store.get_event(self.session_id, event_id)["payload"], False
        return payload, self.submit(payload, sess or {})

    def submit(self, payload: dict, sess: dict, max_attempts: int = 8) -> bool:
        eid = payload["event_id"]
        deadline = parse_deadline(sess.get("deadline_utc"))

        def on_attempt(n, resp):
            self.ev.prediction_attempt(roll_no=self.s.roll_no, session_id=self.session_id, event_id=eid, attempt_no=n,
                                       payload=payload, http_status=resp.status,
                                       receipt=resp.body if resp.status in (200, 201) else None, error=resp.error)
            if resp.status not in (200, 201):
                M.SUBMISSION_FAILURES.inc()

        resp = self.client.post_with_retry("/v1/predictions", payload, deadline, on_attempt, max_attempts=max_attempts)
        self.last_action = "SUBMIT"
        if resp.status in (200, 201):
            self.store.mark(self.session_id, eid, "ACCEPTED", resp.body, utcnow())
            self.last_receipt_id = resp.body.get("receipt_id")
            self.store.put("last_receipt_id", self.last_receipt_id)
            if resp.status == 201:
                M.PREDICTIONS.labels(status=payload["status"]).inc()
            M.EVENTS.labels(outcome="accepted").inc()
            self.state = "SUBMITTED"
            self.trace("SUBMIT", "ACCEPTED", {"http_status": resp.status, "receipt_id": self.last_receipt_id}, event_id=eid, central=False)
            return True
        if resp.status in (401, 403, 409, 413, 422):  # fatal: log, no blind retry
            self.store.mark(self.session_id, eid, "FAILED", None, utcnow())
            M.EVENTS.labels(outcome=f"rejected_{resp.status}").inc()
        self.trace("SUBMIT", f"FAILED_{resp.status}", {"error": resp.error}, event_id=eid)
        return False

    # ------------------------------------------------------------------ labels, drift response, retraining
    def settle_labels(self, as_of: str | None) -> None:
        df = self.history_df(as_of)
        if df.empty:
            return
        closes = dict(zip(df["date"], df["close"]))
        dates = list(df["date"])
        idx = {d: i for i, d in enumerate(dates)}
        for sid, eid, d, p, b in self.store.unsettled():
            i = idx.get(d)
            if i is None or i + 1 >= len(dates):
                continue
            self.store.settle(sid, eid, float(closes[dates[i + 1]] > closes[d]))
        M.MATURED.set(len(self.store.matured(100000)))

    def maybe_retrain(self, drift: bool, trigger_eid: str | None, dd: dict, pdft: dict, df: pd.DataFrame,
                      data_sha: str | None, event_id: str) -> None:
        n_events = self.store.count_events(self.session_id)
        last = self.store.get("last_retrain_event_n", -10**9)
        pending = self.store.get("retrain_pending")  # blocked earlier -> resume automatically
        actionable = drift and (n_events - last >= policy.RETRAIN_COOLDOWN_EVENTS)
        if not (actionable or pending) or self._retraining:
            return
        trigger = pending or {"trigger_evidence_id": trigger_eid, "event_id": event_id,
                              "data_drift": dd.get("statistic"), "performance_drift": pdft.get("statistic"),
                              "data_detected": dd["detected"], "performance_detected": pdft["detected"]}
        self.store.put("last_retrain_event_n", n_events)
        self.trace("RETRAIN_REQUESTED", "RESUMED" if pending else "REQUESTED",
                   {**trigger, "label_cutoff": str(df["date"].iloc[-2]) if len(df) > 1 else None,
                    "data_sha256": data_sha, "n_rows": len(df)}, event_id=event_id)
        self._retraining = True
        threading.Thread(target=self._retrain, args=(df.copy(), data_sha, event_id, trigger), daemon=True, name="retrain").start()

    def _retrain(self, df: pd.DataFrame, data_sha: str | None, event_id: str, trigger: dict) -> None:
        with self._retrain_lock:
            try:
                res = training_cycle(self.reg, df, data_sha, f"replay-{event_id}", self.s.evidence_path)
                self._record_training(res, trigger, event_id)
            except Exception as e:  # noqa: BLE001
                M.RETRAINS.labels(outcome="failed").inc()
                self.trace("TRAIN", "FAILED", {"error": repr(e), **trigger}, event_id=event_id)
            finally:
                self._retraining = False

    def _record_training(self, res: dict, trigger: dict, event_id: str | None) -> None:
        old = dict(self.manifest or {})
        if res["outcome"] == "blocked":
            M.RETRAIN_BLOCKED.inc()
            self.store.put("retrain_pending", trigger)
            self.trace("TRAIN", "BLOCKED", {k: v for k, v in res.items() if k != "outcome"} | {"trigger": trigger}, event_id=event_id)
            return
        self.store.put("retrain_pending", None)
        cand = res["candidate"]
        self.trace("TRAIN", "COMPLETED", {"trigger": trigger, "data_version": cand["data_version"], "data_sha256": cand["data_sha256"],
                   "label_cutoff": cand["label_cutoff"], "trained_through": cand["trained_through"], "n_train": cand["n_train"],
                   "kind": cand["kind"], "candidate_sha256": cand["model_sha256"], "mlflow_run_id": res.get("mlflow_run_id")},
                   event_id=event_id)
        self.trace("QUALITY_CHECK", "PASS" if res["gate"]["passed"] else "FAIL", res["gate"], event_id=event_id)
        if res["outcome"] == "promoted":
            self.load_model()
            serving = self.manifest or {}
            ok = serving.get("model_sha256") == cand["model_sha256"]
            if not ok:  # promotion did not take effect -> roll back to keep a known-good model serving
                self.reg.rollback()
                self.load_model()
            M.RETRAINS.labels(outcome="promoted" if ok else "failed").inc()
            self.trace("PROMOTE", "SERVING" if ok else "ROLLED_BACK",
                       {"old_version": old.get("model_version"), "old_sha256": old.get("model_sha256"),
                        "new_version": serving.get("model_version"), "new_sha256": serving.get("model_sha256"),
                        "serving_verified": ok, "mlflow_run_id": res.get("mlflow_run_id")}, event_id=event_id)
        else:
            M.RETRAINS.labels(outcome="rejected").inc()
            self.trace("REJECT", "INCUMBENT_KEPT", {"serving_version": old.get("model_version"),
                       "candidate_sha256": cand["model_sha256"], "checks": res["gate"]["checks"]}, event_id=event_id)

    # ------------------------------------------------------------------ central evidence outbox (never blocks predictions)
    def evidence_loop(self) -> None:
        while True:
            if self.finished and self.evidence_deadline and time.time() > self.evidence_deadline:
                return
            for evid, payload in self.store.pending_evidence():
                r = self.client._req("POST", "/v1/agent-events", json=payload)
                self.ev.agent_receipt(payload=payload, http_status=r.status,
                                      receipt=r.body if r.status in (200, 201) else None, error=r.error)
                if r.status in (200, 201):
                    self.store.mark_evidence(evid, "ACCEPTED", r.body)
                elif r.status in (401, 403, 409, 413, 422):
                    M.EVIDENCE_FAILURES.inc()
                    self.store.mark_evidence(evid, f"REJECTED_{r.status}", r.body if isinstance(r.body, dict) else None)
                else:
                    M.EVIDENCE_FAILURES.inc()
                    time.sleep(r.retry_after or 2)
                    break
            if self._stop.wait(2):
                return

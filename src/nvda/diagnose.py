"""Offline audit of the agent's own evidence: `python -m nvda.diagnose [EVENT_ID] [--evidence DIR] [--models DIR]`.

Answers "why did event X do Y, and can we prove it?" from files only (never calls any API):
  * every prediction payload is re-verified: data_sha256 recomputed from the archived raw snapshot,
    trained_through <= as_of (no leakage), direction == (p > 0.5), model_sha256 matches a stored manifest,
    receipt present and accepted;
  * the event's trace (VALIDATE / DRIFT_CHECK / PREDICT|ABSTAIN / RETRAIN ...) is printed in order;
  * summary mode lists status/reason counts, missing events, conflicting duplicate payloads,
    drift alerts and retrain outcomes.
Exit code 1 if any verification fails, so it can be used in CI or during the challenge.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from nvda.data import canonical_sha256


def _jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                out.append({"_corrupt_line": line[:120]})
    return out


def _model_shas(models: Path | None) -> dict[str, str]:
    shas = {}
    if models and models.exists():
        for m in models.glob("*/manifest.json"):
            try:
                d = json.loads(m.read_text())
                shas[d["model_sha256"]] = d.get("model_version", m.parent.name)
            except Exception:  # noqa: BLE001
                pass
    return shas


def verify_payload(p: dict, ev: Path, shas: dict[str, str]) -> list[str]:
    """Return a list of failed checks for one submitted payload (empty list = all good)."""
    bad = []
    eid = p.get("event_id")
    snap = ev / "snapshots" / f"{eid}.json"
    if snap.exists():
        body = json.loads(snap.read_text())
        got = canonical_sha256(body.get("bars") or [])
        if p.get("data_sha256") is not None and got != p.get("data_sha256"):
            bad.append(f"data_sha256 mismatch: payload {str(p.get('data_sha256'))[:12]} vs snapshot {str(got)[:12]}")
        if body.get("as_of") and body.get("as_of") != p.get("as_of"):
            bad.append(f"as_of mismatch: payload {p.get('as_of')} vs snapshot {body.get('as_of')}")
    else:
        bad.append(f"raw snapshot missing: {snap.name}")
    if p.get("status") == "PREDICTED":
        prob = p.get("probability_up")
        if not (isinstance(prob, (int, float)) and 0 <= prob <= 1):
            bad.append(f"probability_up invalid: {prob}")
        elif p.get("direction") != ("UP" if prob > 0.5 else "DOWN"):
            bad.append(f"direction {p.get('direction')} inconsistent with p={prob}")
        if p.get("trained_through") and p.get("as_of") and p["trained_through"] > p["as_of"]:
            bad.append(f"LEAKAGE trained_through {p['trained_through']} > as_of {p['as_of']}")
        if shas and p.get("model_sha256") not in shas:
            bad.append("model_sha256 not found in any stored manifest")
    elif p.get("status") == "ABSTAINED":
        if p.get("probability_up") is not None or p.get("direction") is not None:
            bad.append("abstention carries a probability/direction")
    return bad


def scorecard(final: dict[str, dict], ev: Path) -> dict | None:
    """Replay scorecard as the spec asks to report it: coverage, accuracy, balanced accuracy, Brier vs the
    instructor's causal baseline (UP fraction over <=60 visible labels, clipped [0.05, 0.95]) and the
    2 x clamp(1 - model/baseline) skill score. Truth comes from the LATEST archived snapshot (authoritative,
    includes repairs); events whose as_of/target bars are not valid there, or INVALID_DATA abstentions, are
    excluded like the instructor excludes invalid events. Missing/abstained forecasts on clean events score 1."""
    import numpy as np
    from sklearn.metrics import balanced_accuracy_score

    from nvda.data import validate_bars
    from nvda.model import baseline_prob

    snaps = []
    for f in (ev / "snapshots").glob("*.json"):
        try:
            b = json.loads(f.read_text())
            if b.get("bars"):
                snaps.append((max(str(x.get("date")) for x in b["bars"]), b["bars"]))
        except Exception:  # noqa: BLE001
            pass
    if not snaps:
        return None
    rep = validate_bars(max(snaps, key=lambda s: s[0])[1])
    df = rep.valid.sort_values("date").reset_index(drop=True)
    close = dict(zip(df["date"].astype(str), df["close"].astype(float)))
    dates = list(df["date"].astype(str))
    ys, ps, bs, n_pred = [], [], [], 0
    for p in final.values():
        a, t = p.get("as_of"), p.get("target_date")
        if p.get("reason_code") == "INVALID_DATA" or a not in close or t not in close:
            continue
        y = int(close[t] > close[a])
        hist = [c for d, c in close.items() if d <= a]
        labels = np.array([int(hist[i + 1] > hist[i]) for i in range(len(hist) - 1)])
        bs.append(baseline_prob(labels))
        if p.get("status") == "PREDICTED" and p.get("probability_up") is not None:
            ps.append(float(p["probability_up"]))
            n_pred += 1
        else:
            ps.append(None)  # missing/abstained on a clean event -> Brier loss 1
        ys.append(y)
    if not ys:
        return {"scored_events": 0, "note": "no matured clean events yet"}
    loss = [1.0 if p is None else (p - y) ** 2 for p, y in zip(ps, ys)]
    bloss = [(b - y) ** 2 for b, y in zip(bs, ys)]
    mb, bb = float(np.mean(loss)), float(np.mean(bloss))
    pred_y = [int(p is not None and p > 0.5) for p in ps]
    out = {"scored_events": len(ys), "coverage": round(n_pred / len(ys), 4),
           "accuracy": round(float(np.mean([py == y for py, y in zip(pred_y, ys)])), 4),
           "model_brier": round(mb, 4), "baseline_brier": round(bb, 4),
           "skill_score_0_2": round(2 * min(max(1 - mb / bb, 0), 1), 4) if bb > 0 else (2.0 if mb == 0 else 0.0),
           "up_rate": round(float(np.mean(ys)), 4), "truth_snapshot_last_date": dates[-1] if dates else None}
    if len(set(ys)) == 2:
        out["balanced_accuracy"] = round(float(balanced_accuracy_score(ys, pred_y)), 4)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("event_id", nargs="?")
    ap.add_argument("--evidence", default=os.environ.get("EVIDENCE_PATH", "/evidence"))
    ap.add_argument("--models", default=os.environ.get("MODELS_PATH", "/models"))
    a = ap.parse_args(argv)
    ev, models = Path(a.evidence), Path(a.models)
    preds = _jsonl(ev / "predictions.jsonl")
    events = _jsonl(ev / "agent_events.jsonl")
    shas = _model_shas(models)

    by_event: dict[str, list[dict]] = defaultdict(list)
    for r in preds:
        if r.get("payload"):
            by_event[r["payload"].get("event_id")].append(r)
    failures = 0

    if a.event_id:
        rows = by_event.get(a.event_id, [])
        print(f"== {a.event_id}: {len(rows)} submission attempt(s)")
        for r in rows:
            p = r["payload"]
            print(json.dumps({k: p.get(k) for k in ("status", "reason_code", "direction", "probability_up", "as_of",
                                                     "target_date", "model_version", "trained_through", "drift_detected")}))
            print(f"   http={r.get('http_status')} receipt={(r.get('receipt') or {}).get('receipt_id')} error={r.get('error')}")
            bad = verify_payload(p, ev, shas)
            failures += bool(bad)
            print("   VERIFY:", "OK" if not bad else "FAIL -> " + "; ".join(bad))
        print("== trace")
        for e in events:
            if e.get("event_id") == a.event_id:
                d = json.dumps(e.get("details"), default=str)
                print(f"  {e.get('timestamp_utc')} {e.get('action'):12} {e.get('outcome'):24} {d[:220]}")
        return 1 if failures else 0

    # ---- summary
    final = {eid: rows[-1]["payload"] for eid, rows in by_event.items()}
    print(f"evidence: {ev}  models: {models} ({len(shas)} manifests)")
    print(f"events with a submission: {len(final)}")
    print("status/reason:", dict(Counter((p.get("status"), p.get("reason_code")) for p in final.values())))
    nums = sorted(int(e.split("-")[-1]) for e in final if e and e.split("-")[-1].isdigit())
    if nums:
        missing = sorted(set(range(nums[0], nums[-1] + 1)) - set(nums))
        print("gaps in event sequence:", [f"evt-{n:04d}" for n in missing] or "none")
    conflicts = [eid for eid, rows in by_event.items()
                 if len({json.dumps(r["payload"], sort_keys=True) for r in rows}) > 1]
    print("events with differing payloads across attempts (must be none):", conflicts or "none")
    not_acc = [eid for eid, rows in by_event.items() if not any((r.get("http_status") or 0) in (200, 201) for r in rows)]
    print("events without an accepted receipt:", not_acc or "none")
    acts = Counter((e.get("action"), e.get("outcome")) for e in events)
    print("drift checks:", {k[1]: v for k, v in acts.items() if k[0] == "DRIFT_CHECK"})
    print("training/retrain:", {f"{k[0]}:{k[1]}": v for k, v in acts.items() if k[0] in ("TRAIN", "RETRAIN", "PROMOTE", "REJECT", "ROLLBACK")})
    print("errors:", {f"{k[0]}:{k[1]}": v for k, v in acts.items() if k[0] == "ERROR"} or "none")
    try:
        print("replay scorecard:", json.dumps(scorecard(final, ev)))
    except Exception as e:  # noqa: BLE001 - reporting must never mask verification results
        print("replay scorecard: unavailable", repr(e))
    for eid, p in sorted(final.items(), key=lambda x: str(x[0])):
        bad = verify_payload(p, ev, shas)
        if bad:
            failures += 1
            print(f"VERIFY FAIL {eid}: " + "; ".join(bad))
    print("VERIFY:", "all payloads OK" if not failures else f"{failures} event(s) failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

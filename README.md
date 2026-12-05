# NVDA Market Intelligence — self-operating MLOps service (roll 23I-0624)

Predicts **P(NVDA next-session close > today's close)** once per completed session, runs unattended,
polls the instructor market API in replay mode, submits predictions and lifecycle evidence, detects drift,
retrains, gates and promotes models. Research simulation only — **not investment advice, no trading.**

## Quick start
```bash
cp .env.example .env            # instructor supplies MARKET_API_URL / MARKET_API_TOKEN / SESSION_ID for replay
dvc pull                        # restores data/nvda.csv (+ v1 snapshot) from the in-repo DVC remote
docker compose up --build -d    # app :8000, mlflow :5000, prometheus :9090, alertmanager :9093, grafana :3000
docker compose exec app make test
docker compose exec app make train
```
Mode switch is configuration only: `DATA_MODE=offline` (CSV only, never contacts the central API) or
`DATA_MODE=replay` (listener starts automatically; refuses to start without URL/token/session).

Local mock replay (dev): `docker compose --profile dev up -d` with
`DATA_MODE=replay MARKET_API_URL=http://mock-market:9000 MARKET_API_TOKEN=dev-token SESSION_ID=mock-01`.

## Endpoints (host port 8000)
| Endpoint | Purpose |
|---|---|
| `GET /health` | process alive `{status, roll_no}` |
| `GET /ready` | 200 when a verified model is loaded, else 503 `{ready, model_version}` |
| `GET /prediction/latest` | last attempted envelope (404 before first) |
| `GET /metrics` | Prometheus exposition (`nvda_*`) |
| `GET /agent/status` | `{roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id}` |

Agent `state`: STARTING, CONFIG_ERROR, IDLE_OFFLINE, WAITING, PROCESSING, SUBMITTED, CLOSED, FINISHED, ERROR.
`last_action`: FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT, PREDICT, SUBMIT, ABSTAIN, ERROR.

## Architecture
```
            instructor API (HTTPS, bearer)                      Prometheus ──► Alertmanager ──► Slack
                 ▲   │ GET session / bars                            │ scrape /metrics
   POST predictions  │                                              ▼
   POST agent-events │          ┌──────────────── app container ────────────────┐   Grafana
                     └──────────│ agent thread: poll → verify event → validate   │
                                │   → settle labels → drift → predict/abstain    │
                                │   → persist payload → submit (retry) → receipt │
                                │ retrain thread: train → gate → promote/reject  │──► MLflow (runs, artifacts)
                                │ evidence thread: outbox → /v1/agent-events     │
                                │ FastAPI :8000                                  │
                                └── volumes: /state (SQLite) /models /evidence ──┘
```
* `src/nvda/data.py` validation (never imputes), canonical `data_sha256`.
* `features.py` causal features; `model.py` shrunk logistic regression; `registry.py` versions, gate, promotion, rollback, MLflow.
* `drift.py` PSI data drift + rolling-Brier performance drift; `agent.py` decision policy; `store.py` durable state.
* Frozen policy thresholds: `src/nvda/policy.py` (rationale in `DECISIONS.md`).

## Evidence (volume `evidence`, exported copies in `evidence/`)
`predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, `snapshots/<event>.json` (raw received),
`model_manifest.json`, `data_versions.json`, `model_selection.json`.

## Limitations (commercial)
* Daily direction is close to random: out-of-sample skill vs the 60-label baseline is ~+1% Brier; AUC ≈ 0.48.
  Probabilities stay near the base rate by design. **No guarantee of returns.**
* Depends on timely, correct bars from the market API; invalid as-of bars produce explicit abstentions.
* Drift thresholds are fixed heuristics (PSI 0.25, Brier margin 0.03) and need ≥20 bars / ≥15 matured labels.
* Single-instance agent (SQLite); not horizontally scalable for submissions by design (exactly-once per event).

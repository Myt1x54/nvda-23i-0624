# NVDA Market Intelligence — self-operating MLOps service (roll 23I-0624)

Predicts **P(NVDA next-session close > today's close)** once per completed session, runs unattended,
polls the instructor market API in replay mode, submits predictions and lifecycle evidence, detects drift,
retrains, gates and promotes models. Research simulation only — **not investment advice, no trading.**

## Live service (submission)
| | |
|---|---|
| **Prediction API / app (Render)** | https://nvda-23i-0624.onrender.com |
| **Repository** | https://github.com/Myt1x54/nvda-23i-0624 |
| **Final code commit** | see "Final commit" at the end of this README |

**Connecting the replay (instructor):** open the app link in a browser. While no replay server is configured a
**Connect to the market replay server** popup appears: paste the server link (base URL, without `/v1`) and the
token, press **Test** (the session ID is read from `GET /v1/session` and filled automatically), then
**Connect & start**. The agent switches to replay mode immediately (no restart), polls, predicts and submits; the
page shows agent state, the latest exact submitted envelope, receipts, model version, drift and counters, refreshed
every 5 s. The link may also carry the values: `https://nvda-23i-0624.onrender.com/?market_api_url=<url>&token=<token>`.
Once connected, changing the connection requires the current token; the token is never displayed, logged or
written to evidence. Alternatively set `MARKET_API_URL`/`MARKET_API_TOKEN`/`SESSION_ID` as Render env vars or in
`.env` for Compose (`DATA_MODE=auto` starts replay when all three are real values). Screenshots: `evidence/ui/`.

**One limitation:** Render's free disk is wiped whenever the service restarts. If Render restarts the app during
the replay week, the connection would need to be entered again in the popup. Setting the three values
(`MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`) as Render environment variables avoids that. The keep-alive
pings (in-app self-ping, GitHub Actions cron, cron-job.org every 10 min) make restarts unlikely.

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
| `GET /` | browser: status page + replay connection popup; JSON clients: service info incl. `source_commit` |
| `GET/POST /config`, `POST /config/test` | runtime replay connection (D26); token never returned |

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

## Diagnosis runbook (challenge prep: "diagnose and verify against your own work")
All commands run inside the deployment and never call the central API.

| Question | Command |
|---|---|
| Replay scorecard (coverage, accuracy, balanced accuracy, Brier vs instructor baseline, skill 0-2) | printed by `make diagnose` |
| Is everything consistent? (hash re-computed from raw snapshots, no leakage, direction rule, model hash, receipts, gaps, conflicting duplicates) | `docker compose exec app make diagnose` (exit 1 on any failure) |
| Why did event X predict/abstain? Full ordered trace + verification | `docker compose exec app python -m nvda.diagnose evt-0011` |
| What is serving and where did it come from? | `curl localhost:8000/agent/status` · `docker compose exec app cat /models/current.json /evidence/model_manifest.json` (data_sha256, dvc_md5, mlflow_run_id, gate) |
| Did drift fire and what did it trigger? | Grafana `NVDA Market Intelligence - Operations` (PSI per feature, retrains by outcome) · `grep DRIFT_CHECK /evidence/agent_events.jsonl` |
| Were alerts delivered? | `curl -s localhost:9093/api/v2/alerts` · Slack `#all-nvda-23i-0624` · `evidence/slack/` |
| Reproduce/verify the model | `make train` (MLflow `nvda-direction`, lineage in `evidence/mlflow_runs.json`) · `dvc status` / `dvc pull` |
| Failure behaviour is tested | `make test`, which covers: malformed bars, wrong token, 503 retry with identical payload, stale 409, outage, mismatched snapshot, restart without resubmission, restart on empty disk (B11), corrupt model store (B12), drift→retrain→gate |

## Limitations (commercial)
* Daily direction is close to random: out-of-sample skill vs the 60-label baseline is ~+1% Brier; AUC ≈ 0.48.
  Probabilities stay near the base rate by design. **No guarantee of returns.**
* Depends on timely, correct bars from the market API; invalid as-of bars produce explicit abstentions.
* Drift thresholds are fixed heuristics (per-feature PSI p99: ret_1 0.85, abs_ret 0.80, vol_rel 1.70; Brier margin 0.03)
  and need ≥20 bars / ≥15 matured labels.
* Live (Render free, D21): https://nvda-23i-0624.onrender.com/health
* Render free disk is ephemeral: after a Render restart the popup connection must be re-entered unless the three
  connection values are set as Render environment variables (see "Live service").
* Render free hosting (D21): ephemeral disk and sleep-on-idle; mitigated by self-ping + cron and by re-training from
  event bars after a restart (B11). Local evidence on Render is lost on restart; central receipts are the record.
* Single-instance agent (SQLite); not horizontally scalable for submissions by design (exactly-once per event).

## Final commit
| | |
|---|---|
| **Final code commit (SHA)** | `752783882fef894852993d3fe4eb7589e039498b` |
| CI on that commit | GitHub Actions `ci` run #16: tests, then image build and push to `ghcr.io/myt1x54/nvda-23i-0624:7527838…` succeeded |
| Deployed on Render | https://nvda-23i-0624.onrender.com (`GET /` with `Accept: application/json` reports `source_commit`) |

A commit cannot contain its own SHA, so this README section is added in a documentation-only commit directly
after the final code commit. No source, threshold or policy file changes after `7527838`.

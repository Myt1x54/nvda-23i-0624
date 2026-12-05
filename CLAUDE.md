# NVDA Market Intelligence — project guide for Claude

Self-operating MLOps service: predicts P(NVDA next close > today's close), runs unattended,
polls the instructor market API in replay mode, submits predictions + agent evidence,
detects drift, retrains, gates and promotes models. Spec: instructor README
(https://github.com/hammadmajeed/mlops_fall_26_open_lab). Repo name: `nvda-<ROLL_NO>`.

**Working rules**
- Read `PLAN.md` and `DECISIONS.md` first; continue from the first ⏳ step. One stage at a time, then stop for user OK.
- Main code (data, ML, agent, API, debugging) = main model. Small config/YAML/Dockerfile/boilerplate = `quick-coder` sub-agent with an exact brief.
- On errors read only the relevant lines. Never commit `.env`, tokens or webhook URLs.
- Never call the instructor API during development. Use `mock_market` only.
- Append each substantive AI turn to `prompts.jsonl` (spec format) at the end of each stage.

## Tech stack
Python 3.12 (Docker `python:3.12-slim`; local Python is 3.14, so run tests in Docker or a 3.12 venv) ·
pandas · scikit-learn · FastAPI + uvicorn · httpx · prometheus_client · MLflow 2.x ·
DVC (local remote in repo) · SQLite (state) · pytest · Docker Compose · Prometheus · Grafana ·
Alertmanager → Slack · GitHub Actions → GHCR · (bonus) Minikube.

## Folder structure
```
src/nvda/
  config.py        # env settings (pydantic-settings); frozen policy constants live in policy.py
  policy.py        # FROZEN drift + quality-gate thresholds (not env-overridable)
  data.py          # load CSV / bars JSON, normalize, validate, canonical sha256
  features.py      # causal features + labels
  model.py         # train, evaluate (walk-forward), save/load artifact, baseline
  registry.py      # local model store, manifest, promote/reject/rollback, MLflow logging
  drift.py         # PSI data drift + matured-label performance drift
  market_client.py # instructor API client (session, bars, predictions, agent-events), retries
  store.py         # SQLite: events, payloads, receipts, snapshots, outcomes
  evidence.py      # jsonl writers: predictions, agent_events, agent_receipts
  agent.py         # listener loop + decision policy (tool calls)
  metrics.py       # Prometheus metrics
  api.py           # FastAPI app (starts agent thread on startup)
  train_cli.py     # `make train`
mock_market/server.py  # mock of the instructor API (dev/tests only)
tests/  monitoring/  k8s/  evidence/  data/  .github/workflows/
```

## CONTRACT (do not change without a D-entry)
| Item | Value |
|---|---|
| Student API | container `app`, port 8000 (host 8000) |
| Endpoints | `/health` `/ready` `/prediction/latest` `/metrics` `/agent/status` |
| Mock market | service `mock-market`, port 9000, compose profile `dev`; URL `http://mock-market:9000` |
| MLflow | service `mlflow`, port 5000, `MLFLOW_TRACKING_URI=http://mlflow:5000`, experiment `nvda-direction`, registered model `nvda-direction` |
| Prometheus / Grafana / Alertmanager | 9090 / 3000 / 9093 |
| Env vars | ROLL_NO, DATA_MODE (offline\|replay), DATASET_PATH=/data/nvda.csv, MARKET_API_URL, MARKET_API_TOKEN, SESSION_ID, POLL_SECONDS=5, BARS_LIMIT=750, EVIDENCE_PATH=/evidence, STATE_PATH=/state, MODELS_PATH=/models, MLFLOW_TRACKING_URI, SLACK_WEBHOOK_URL |
| Volumes | `evidence`→/evidence, `state`→/state, `models`→/models, `mlflow-data`, `prometheus-data`, `grafana-data`; dataset bind `./data`→/data:ro |
| Model files | `/models/<version>/model.joblib` + `manifest.json`; `/models/current.json` points at serving version |
| Model version | `nvda-v<N>` (N increments on each promotion) |
| Evidence files | `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, `snapshots/<event_id>.json`, `model_manifest.json` |
| Image | `ghcr.io/<github-user>/nvda-<roll_no>:<sha>` and `:latest` |
| Metrics | `nvda_predictions_total{status}`, `nvda_data_validation_failures_total`, `nvda_drift_detected`, `nvda_model_retrains_total{outcome}`, `nvda_prediction_latency_seconds`, `nvda_submission_failures_total` (+ extras) |
| Commands | `make test`, `make train`, `docker compose up --build -d` |
| K8s (bonus) | namespace `nvda`, deployment `nvda-app`, service `nvda-app` |

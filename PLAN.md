# PLAN — NVDA Market Intelligence

Status: ⏳ pending · ✅ done. Who: **Main** = main model (Opus/Sonnet) · **QC** = quick-coder (Haiku).
Rule: finish a stage → update this file + DECISIONS.md → commit → user verifies → next stage.
Time budget: 240 min. Kubernetes is bonus and goes last.

## Stage 0 — Repo and plan (~10 min)
| # | Step | Who | Verify | Status |
|---|---|---|---|---|
| S0 | `git init`, `.gitignore` (.env, data cache, mlruns, __pycache__), `.env.example`, `requirements.txt`, `Makefile` stubs, folder skeleton | QC | `git status` shows no `.env` | ✅ |
| S1 | Commit CLAUDE.md, PLAN.md, DECISIONS.md as **initial plan** (graded). Create GitHub repo `nvda-<ROLL_NO>`, push | Main | `git log --oneline` shows plan commit on remote | ✅ |
| S2 | Put dev CSV at `data/nvda.csv`; `dvc init` | Main | `python -c "import pandas as p;print(p.read_csv('data/nvda.csv').tail())"` | ✅ |

## Stage 1 — Data pipeline + versioning (~25 min)
| # | Step | Who | Verify | Status |
|---|---|---|---|---|
| S3 | `data.py`: load CSV / bars JSON, normalize types, validate (OHLC rules, finite, positive, int volume ≥0, unique sorted dates), split valid/invalid rows with reasons, canonical `data_sha256` | Main | `pytest tests/test_data.py` | ✅ |
| S4 | Tests: data quality (null close, dup date, negative volume, bad OHLC, fractional volume), canonical hash matches spec reference | Main | `pytest tests/test_data.py -q` | ✅ |
| S5 | DVC: snapshot v1 = CSV minus last 120 rows, v2 = full CSV; local remote `dvc-storage/` committed; hashes in `evidence/data_versions.json` | Main | `dvc status && dvc pull` from clean clone | ✅ |

## Stage 2 — Model + MLflow (~35 min)
| # | Step | Who | Verify | Status |
|---|---|---|---|---|
| S6 | `features.py`: causal features (lagged returns, rolling vol, range, volume z-score, MA ratios); label = next close > close; last row unlabeled | Main | `pytest tests/test_leakage.py` | ✅ |
| S7 | `model.py`: walk-forward (expanding window) eval of baseline (60-label UP rate), logistic regression, HistGradientBoosting; metrics Brier, log-loss, accuracy, balanced acc, AUC; pick by Brier | Main | `python -m nvda.model --eval` prints table | ✅ |
| S8 | `registry.py` + `train_cli.py`: train → save `model.joblib` + manifest (version, sha256, trained_through, data_sha256, DVC rev, MLflow run id, metrics) → log run to MLflow; two runs (v1, v2 snapshots) | Main | `make train` then MLflow UI shows 2 runs | ✅ |
| S9 | Tests: leakage (no feature uses t+1; trained_through ≤ as_of), model save/load/hash stable | Main | `pytest -q` | ✅ |

## Stage 3 — REST API + metrics (~20 min)
| # | Step | Who | Verify | Status |
|---|---|---|---|---|
| S10 | `metrics.py` (all required metrics) + `api.py` with 5 endpoints; offline mode predicts on CSV tail at startup | Main | `curl localhost:8000/ready` → 200 | ✅ |
| S11 | Prediction envelope builder + contract tests (direction rule, probability range, abstention shape, reason codes) | Main | `pytest tests/test_contract.py` | ✅ |

## Stage 4 — Docker + Compose + CI (~25 min)
| # | Step | Who | Verify | Status |
|---|---|---|---|---|
| S12 | `Dockerfile` (python:3.12-slim, non-root, healthcheck) | QC | `docker build -t nvda .` | ✅ |
| S13 | `compose.yaml`: app, mlflow, named volumes, env_file; `make test`/`make train` run inside container | QC | `docker compose up --build -d && curl localhost:8000/health` | ✅ |
| S14 | `.github/workflows/ci.yml`: pytest → docker build → push GHCR (`GITHUB_TOKEN`) on main | QC | Actions tab green; package visible on GHCR | ✅ |

## Stage 5 — Autonomous agent (core of grade, ~50 min)
| # | Step | Who | Verify | Status |
|---|---|---|---|---|
| S15 | `mock_market/server.py`: session phases, bars, predictions (201/200/409/422), agent-events, scenario switches (malformed row, repaired bar, volatility/return shift, 503/429) | Main | `pytest tests/test_mock.py` | ✅ |
| S16 | `store.py` (SQLite) + `evidence.py` (jsonl): persist payload *before* POST, receipts, raw snapshots, one decision per event | Main | restart test passes | ✅ |
| S17 | `market_client.py`: bearer auth, retries for 429/503/timeouts within deadline, no retry on 401/403/409/422 | Main | `pytest tests/test_client.py` | ✅ |
| S18 | `agent.py` loop: WAITING/OPEN/CLOSED/FINISHED, event identity check, validate → drift → predict/abstain → submit → evidence; matured-label settlement; model hot-reload | Main | compose `--profile dev` run completes full mock replay | ✅ |
| S19 | `drift.py`: PSI data drift + rolling Brier performance drift with min samples | Main | `pytest tests/test_drift.py` | ✅ |
| S20 | Retrain in background thread → quality gate → promote or reject; blocked-if-insufficient-data with auto-resume; rollback to previous version | Main | `pytest tests/test_promotion.py` (promote + reject + fallback cases) | ✅ |
| S21 | Duplicate/idempotence tests: repeated poll ≠ new event, identical retry, 409 handling, restart keeps accepted decision | Main | `pytest -q` all green | ✅ |

## Stage 6 — Monitoring + Slack (~25 min)
| # | Step | Who | Verify | Status |
|---|---|---|---|---|
| S22 | `monitoring/prometheus.yml` + `alerts.yml` (drift, validation failures, submission failures, app down) | QC | Prometheus targets page: app UP | ✅ |
| S23 | Alertmanager → Slack (webhook injected from env at container start, never in Git) | QC | Real Slack message; redacted screenshot in `evidence/slack/` | ✅ |
| S24 | Grafana provisioned datasource + dashboard (data quality, drift, submissions, latency, model lifecycle) | QC | Dashboard loads with live panels | ✅ |

## Stage 7 — Docs, evidence, submission (~20 min)
| # | Step | Who | Verify | Status |
|---|---|---|---|---|
| S25 | Full end-to-end mock replay with drift scenario → evidence exported (promotion + rejection traces, receipts, manifest) | Main | `evidence/` contains all jsonl + manifest | ✅ |
| S26 | README.md, DECISIONS.md final, `challenge.md`, `prompts.jsonl` + reflection, `submission.json` | Main | `python -m json.tool submission.json` | ⏳ |
| S27 | Fresh clone → `docker compose up --build -d` → `make test`; final push, record SHA | Main | all green from clean clone | ✅ fresh clone 47a63bd: build 3m05s, 56 passed, endpoints OK |

## Stage 7b — Replay hosting (discuss when we get here)
| # | Step | Who | Verify | Status |
|---|---|---|---|---|
| S27b | Choose a host that runs the Compose stack unattended for ≥1 week with persistent volumes. The user suggested Render free tier; compare it against alternatives at this stage | Main | `/health` reachable for 24h; agent polling logs | ✅ decided: Render free + self-ping + cron (D21); deploy when replay date is announced |

## Stage 8 — Kubernetes bonus (optional, if time)
| # | Step | Who | Verify | Status |
|---|---|---|---|---|
| S28 | `k8s/` deployment with liveness/readiness probes, service, PVC | QC | `kubectl -n nvda get pods` Ready | ✅ kind: pod Ready, probes, 3 PVCs bound (evidence/k8s) |
| S29 | HPA or manual scale demo (`kubectl scale --replicas=3`), evidence saved | QC | 3 pods Ready | ✅ replaced by persistence + self-heal demo: single replica by design (exactly-once submissions, SQLite RWO), scale 0→1 reloads nvda-v1 with no retrain, deleted pod recreated |

## Evolution log
- 2026-12-05: initial plan created.
- 2026-12-05 ~11:40: slow network → pip/Docker downloads are the bottleneck. Wrote Stage 3-6 code ahead while installs ran;
  base image `nvda-deps:local` snapshotted from the test container (Dockerfile `ARG BASE`) to avoid re-downloading wheels.
  Monitoring image pulls paused to give tests bandwidth. S7 result: shrunk logreg Brier 0.2484 vs baseline 0.2509 (+1.0% skill).

# DECISIONS — NVDA Market Intelligence

Each entry: decision, then the reason. Thresholds marked *(initial)* are fixed before freeze and validated in Stage 2/5.

## Architecture
- **D0** One `app` container runs both the FastAPI server and the agent loop (background thread). Reason: fewer moving parts for a 4-hour build. `/agent/status` reads the agent's state directly.
- **D1** No Airflow. The orchestration is the agent's own polling loop plus a background retrain thread. Reason: the spec doesn't require Airflow, and polling has to keep running while training happens.
- **D2** SQLite in the `/state` volume is the durable store for events, payloads and receipts. JSONL files in `/evidence` are the audit logs. Reason: atomic writes plus restart safety without running a separate database.
- **D3** A mock market server lives in the repo under the compose profile `dev`. Reason: the spec forbids calling the instructor API during development, and the agent has to be tested end to end.
- **D4** Python 3.12 inside Docker. Reason: Python 3.14 on the local machine may be missing wheels for sklearn/mlflow.

## Data
- **D5** Rows that fail validation are excluded and logged with a reason. They are never imputed. If the latest bar (the as_of row) is invalid, the agent abstains with `INVALID_DATA`. Reason: the spec says reject unsafe data and don't fabricate it.
- **D6** The current snapshot is authoritative for the dates it covers. Earlier valid history is kept in SQLite. Every raw snapshot is archived unchanged. Reason: this handles repaired bars, and the original stays preserved.
- **D6b** The source file is `all_stocks_5yr.csv`, a multi-ticker file with a `Name` column. NVDA rows were extracted to `data/nvda.csv` (1259 rows, 2013-02-08 → 2018-02-07). Exact columns are date,open,high,low,close,volume. Prices are used as supplied, with no re-adjustment. Reason: the spec says NVDA only, and the column set must match exactly.
- **D7** DVC uses a local remote committed in the repo (`dvc-storage/`). v1 = the CSV minus its last 120 rows, v2 = the full CSV. Reason: the CSV is small, a local remote needs no credentials, and it gives us a genuine "changed snapshot".

## ML
- **D8** Model candidates are logistic regression (scaled), HistGradientBoosting, and the baseline (UP rate over the last 60 labels). We pick by walk-forward mean Brier score. Reason: grading uses Brier relative to that same baseline, and logistic regression is usually well-calibrated on noisy daily returns.
- **D9** Features come only from data at or before t: returns over 1/2/5/10 days, rolling volatility over 5/20 days, the high-low range, volume z-score over 20 days, and close/MA(10, 50) ratios. Reason: these are cheap, causal and robust. The leakage test enforces it.
- **D10** Evaluation is an expanding-window walk-forward with no shuffling. The final unlabeled row is dropped. Reason: it's past-only evaluation, as the spec requires.

- **D8 result (S7):** walk-forward over 709 out-of-sample days (expanding window, refit every 60 days):
  | model | Brier | baseline Brier | skill | accuracy | AUC |
  |---|---|---|---|---|---|
  | baseline (60-label UP rate) | 0.2516 | 0.2509 | -0.27% | 0.536 | 0.478 |
  | logreg C=0.05 (first try) | 0.2522 | 0.2509 | -0.49% | 0.506 | 0.49 |
  | **logreg C=0.005, shrink 0.5 toward baseline (chosen)** | **0.2484** | 0.2509 | **+1.00%** | 0.542 | 0.484 |
  | HistGradientBoosting | 0.2667 | 0.2509 | -6.3% | 0.481 | 0.455 |
  Alternatives tried: grid C ∈ {0.001, 0.005, 0.05} × shrink ∈ {0.3, 0.5, 1.0}. 8 of 9 settings were positive (+0.9% to +1.5%). We picked a middle setting rather than the best one to avoid overfitting. The honest reading: the gain mostly comes from a steadier long-run UP rate, not from directional signal (AUC ≈ 0.48). The quality gate makes sure we never serve something worse than the baseline. Full numbers are in `evidence/model_selection.json`.

## Debugging log
- **B1** `test_direction_rule[0.5000001]` failed. The envelope rounds probability_up to 6 decimals, so 0.5000001 is sent as 0.5. Direction is derived from the *rounded* value (DOWN), which keeps the payload internally consistent. Fix: the test input was changed to 0.500001; the code is correct.
- **B2** `.env` was created as `.env.txt` (Windows hides extensions) and briefly committed, with no secrets in it. It was removed before any push, and `.gitignore` now blocks `.env.*`.
- **B3** Slow network: the full `mlflow` package was too heavy. We switched to `mlflow-skinny==3.18.0` (client only), reused the cached `ghcr.io/mlflow/mlflow:v3.18.0` server image, and added a pip cache mount plus `ARG BASE` in the Dockerfile.

- **B4** In offline mode the first container run reported `drift_detected: true` on clean dev data, a false alarm. Diagnosis, measured on rolling historical windows:
  1. PSI with 10 bins and n=20 had a no-change median of 2.1, because empty bins clipped to 1e-4 add about 1.5 each.
  2. Raw log-volume trends over 5 years.
  3. `vol_20` is autocorrelated.
  Fixes: Laplace smoothing, 5 bins, stationary features, per-feature p99 thresholds, and a reference window that doesn't overlap the recent one. After the fix, the dev data gives statistic 0.41, so no drift. `tests/test_drift.py` covers a no-overlap check, a synthetic shift being detected, and the minimum-sample rule.

- **B5** The first end-to-end mock replay stalled in WAITING. The mock project's MLflow had failed to bind port 5000, and the MLflow client then retried DNS resolution with exponential backoff, which blocked bootstrap training and so the polling loop. Fix: a 2-second `/health` probe before any tracking call (skip tracking if MLflow is down), plus `MLFLOW_HTTP_REQUEST_MAX_RETRIES=1` and a 10-second timeout. Tracking is best-effort and must never block predictions.

- **B6** CI runs #1 and #2 failed. The test job passed, but the image job failed with `invalid tag "ghcr.io/Myt1x54/...": repository name must be lowercase`, because the tag came from `github.repository_owner`. Fix: the image name is now the literal lowercase `ghcr.io/myt1x54/nvda-23i-0624`.

- **B7** In the mock replay, event 18 abstained with DRIFT_UNSAFE after a synthetic move beyond 8σ. That move was valid data, and an abstention scores Brier 1. The threshold was raised to 15σ, so it only catches implausible prices that passed validation.
- **B8** `make train` in the deployment *rejected* a candidate trained on identical data. Cause: the gate scored the incumbent on holdout rows it had been trained on, which flatters the incumbent. Under real drift no retrained model could ever win, so the system could not adapt. Fix: the candidate-vs-incumbent comparison now uses only holdout rows dated ≥ the incumbent's trained_through (never seen by it), and requires at least 20 such rows (`GATE_MIN_OOS_ROWS`). With fewer rows, the comparison is skipped and recorded as `incumbent_comparison: skipped_insufficient_oos_rows`; the baseline check, finite-probability check and hash check still apply. Covered by `test_incumbent_compared_only_on_rows_it_never_saw`. MLflow keeps both runs: the rejected one before the fix and the promoted `nvda-v3` after it.

- **B9** `make test` inside the app container logged test-fixture runs (t1/t2/warmup) into the real MLflow experiment, because the container sets `MLFLOW_TRACKING_URI`. Fix: an autouse fixture in `tests/conftest.py` unsets it. Those earlier fixture runs are still in `evidence/mlflow_runs.json`. The real lineage runs are `v1-promoted` (b11e0c29), `v2-promoted` (cdb603a9), `v2-rejected` (a88cc03f, before the B8 fix) and `v2-promoted` (b6a1ea3a, nvda-v3, currently serving).

## Drift and adaptation *(initial thresholds)*
- **D11 (revised after calibration, see B4)** Data drift uses PSI with 5 reference-quantile bins and Laplace smoothing on three *stationary* features: 1-day log return, absolute return, and log volume relative to its own trailing 60-day mean. The recent window is the last 20 valid bars. The reference is up to 250 bars ending at trained_through and never overlaps the recent window. Per-feature thresholds are the 99th percentile of the no-change PSI distribution measured on the dev history: ret_1 0.85, abs_ret 0.80, vol_rel 1.70. Drift fires when max(PSI_k / threshold_k) > 1. Reason: this gives roughly a 2–3% false-alarm rate on clean history, while a synthetic ×3 volatility / ×4 volume shift scores 0.88 / 1.10 / 2.64, all above threshold. The textbook value of 0.25 is meaningless with n=20: under no change the expected PSI is already about 0.4.
- **D12** Performance drift fires when the rolling Brier over at least 15 matured labels is more than 0.03 above the baseline Brier on the same events. Reason: this catches systematic prediction error. Below 15 labels the noise is too high.
- **D13** Malformed data counts as a data-quality failure (a metric plus an alert), not as drift. Reason: the spec says so explicitly.
- **D14** Every new actionable drift alert triggers a retrain, with a cooldown of one retrain per 5 events. If there are fewer than 300 valid labeled rows, the attempt is recorded as `BLOCKED` and retried automatically on later events. Reason: this meets the mandatory-retrain rule without thrashing.
- **D15** Quality gate: the candidate's Brier on the last 60 labeled rows (holdout) must be ≤ the baseline Brier + 0.005, and ≤ the incumbent's Brier on the holdout rows the incumbent never saw (if there are at least 20; see B8). All probabilities must be finite and in [0,1], and the artifact must reload with the same hash. Otherwise the candidate is rejected and the incumbent keeps serving. Reason: the gate is measurable, causal and fixed in code.
- **D16** If no model is loadable, the agent abstains with `MODEL_UNAVAILABLE`. On a promotion failure it rolls back to the previous `current.json` target. Reason: there's always a fallback path.
- **D17** We don't abstain for drift alone. The previous model keeps predicting while the retrain runs. `DRIFT_UNSAFE` is used only for extreme input (for example, a 1-day return beyond 8 sigma on the as_of bar). Reason: an abstention scores Brier 1, so it's very costly.

## Ops
- **D18** The Slack webhook is written to a file inside the Alertmanager container at startup (`slack_api_url_file`), taken from the env. Reason: Alertmanager doesn't expand env variables, and this keeps the secret out of Git.
- **D19** CI publishes to GHCR using the built-in `GITHUB_TOKEN`. Reason: no registry secrets are needed in source.

## Risks
- **R1** Daily direction is close to random, so the skill over baseline may be small. Mitigation: select by Brier, and the gate never deploys a model worse than the baseline.
- **R2** The 4-hour time limit. Mitigation: core features first, Kubernetes last, and quick-coder for boilerplate.
- **R3** The deadline gets missed during a retrain. Mitigation: retraining runs in a separate thread, and prediction uses the in-memory incumbent.

- **B10** In the second mock replay, evt-0001 was never predicted. The mock was reset and the app restarted at the same moment, so the event opened and closed (7 s window) before the agent finished its bootstrap. This is a test-harness artifact, not an agent bug: in the real replay the app is up before the session starts. Mitigation kept: the agent polls every 5 s and bootstraps from the stored model, so it is ready within one poll.
- **D20** Slack: workspace `nvda-23i-0624`, channel `#all-nvda-23i-0624`, app `nvda-alertmanager` (incoming webhook). The instructors were invited to the workspace by email. Evidence: `evidence/slack/` (webhook URL never shown).
- **B11** Found while planning Render hosting: if the app restarts *during* a session on an empty disk, warm-up (which only runs in WAITING) never happens, so every remaining event would abstain with `MODEL_UNAVAILABLE` (Brier 1 each). Fix: in `process_event`, if no model is loaded, train one from the event's own validated bars before deciding. Covered by `test_restart_mid_session_on_empty_disk_still_predicts`.
- **D21** Hosting for the week-long replay: Render free web service (`render.yaml`, Docker runtime) as the user chose. Its two limits are handled: (1) sleeping after 15 min idle: the app pings its own public URL (`RENDER_EXTERNAL_URL`) every 10 min, plus a backup GitHub Actions cron (`keepalive.yml`, every 10 min, `vars.KEEPALIVE_URL`); (2) ephemeral disk: a resubmission after a restart is either identical (accepted idempotently) or gets `409 CONFLICT`, and the first accepted prediction stands, so nothing is double-counted; the model is rebuilt from bars (B11). Only the `app` service runs there; the monitoring stack is demonstrated locally with Compose. Secrets are set in the Render dashboard, never in Git.
- **B12** Failure-injection review (preparing for the challenge): a deleted model file, corrupt `manifest.json` or corrupt `current.json` raised inside `load_current()`. That killed the agent thread before its first poll, while `/health` still said ok. Fixes: (1) the registry never raises on a broken artifact; it falls back to the `previous` promoted version, else returns None (agent abstains or retrains, B11); (2) `Agent.run` is now a supervisor that logs `CRASH_RESTART` and restarts the loop with backoff (5 s → 60 s) instead of staying dead. New tests: `test_broken_serving_artifact_falls_back_to_previous`, `test_wrong_token_is_config_error_and_never_submits`, `test_bars_outage_and_mismatched_snapshot_never_submit`.
- **Chaos replay (verification, `evidence/chaos/`)**: live Compose stack against the mock, 24 events, with four injected failures mid-session: graceful app restart (evt 4), 30 s market-API outage (evt 8), corrupted `current.json` + restart (evt 12), SIGKILL + start (evt 16). Result: 24/24 events submitted, 0 missing, 22 PREDICTED + 2 INVALID_DATA (the injected malformed events), no conflicting payloads, every event has an accepted receipt, `make diagnose` all OK. After the corrupt pointer the agent retrained and promoted `nvda-v2` by itself (B11/B12 paths exercised).
- **Render deployment (D21)**: live at https://nvda-23i-0624.onrender.com from commit c115272 (Blueprint from the public repo URL, so no auto-deploy, which respects the freeze). Without credentials `/health` is ok and `/ready` is 503 with state `CONFIG_ERROR`, the intended refusal. The instructor's `MARKET_API_URL`/`MARKET_API_TOKEN`/`SESSION_ID` are entered in the Render dashboard when issued (connection configuration is allowed after freeze). Keep-alive: in-app self-ping + GitHub Actions cron (`vars.KEEPALIVE_URL`) + external cron-job.org ping.
- **D22** Following the instructor's instruction, the credentials are explicit placeholders (`REPLACE_WITH_INSTRUCTOR_VALUE`) in `.env.example` and in the Render environment until the keys are issued. `is_placeholder()` treats empty, `REPLACE*`, `<...>`, `CHANGEME`/`TODO`/`TBD` values as missing, so replay mode refuses to start (`CONFIG_ERROR`) and never builds a market client. Covered by `test_replay_with_placeholders_refuses`. A `/` index route lists the endpoints for evaluators opening the base URL.

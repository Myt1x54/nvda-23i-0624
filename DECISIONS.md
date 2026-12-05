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

## Drift and adaptation *(initial thresholds)*
- **D11** Data drift uses PSI on 1-day returns, 20-day volatility and log volume. It compares the last 20 valid bars against a reference of the 250 bars ending at the trained_through date. Drift fires when PSI > 0.25 on any feature. Reason: 0.25 is the standard "major shift" level for PSI, and 20 bars is roughly one trading month.
- **D12** Performance drift fires when the rolling Brier over at least 15 matured labels is more than 0.03 above the baseline Brier on the same events. Reason: this catches systematic prediction error. Below 15 labels the noise is too high.
- **D13** Malformed data counts as a data-quality failure (a metric plus an alert), not as drift. Reason: the spec says so explicitly.
- **D14** Every new actionable drift alert triggers a retrain, with a cooldown of one retrain per 5 events. If there are fewer than 300 valid labeled rows, the attempt is recorded as `BLOCKED` and retried automatically on later events. Reason: this meets the mandatory-retrain rule without thrashing.
- **D15** Quality gate: the candidate's Brier on the last 60 labeled rows (holdout) must be ≤ the incumbent's Brier and ≤ the baseline Brier + 0.005. All probabilities must be finite and in [0,1], and the artifact must reload with the same hash. Otherwise the candidate is rejected and the incumbent keeps serving. Reason: the gate is measurable, causal and fixed in code.
- **D16** If no model is loadable, the agent abstains with `MODEL_UNAVAILABLE`. On a promotion failure it rolls back to the previous `current.json` target. Reason: there's always a fallback path.
- **D17** We don't abstain for drift alone. The previous model keeps predicting while the retrain runs. `DRIFT_UNSAFE` is used only for extreme input (for example, a 1-day return beyond 8 sigma on the as_of bar). Reason: an abstention scores Brier 1, so it's very costly.

## Ops
- **D18** The Slack webhook is written to a file inside the Alertmanager container at startup (`slack_api_url_file`), taken from the env. Reason: Alertmanager doesn't expand env variables, and this keeps the secret out of Git.
- **D19** CI publishes to GHCR using the built-in `GITHUB_TOKEN`. Reason: no registry secrets are needed in source.

## Risks
- **R1** Daily direction is close to random, so the skill over baseline may be small. Mitigation: select by Brier, and the gate never deploys a model worse than the baseline.
- **R2** The 4-hour time limit. Mitigation: core features first, Kubernetes last, and quick-coder for boilerplate.
- **R3** The deadline gets missed during a retrain. Mitigation: retraining runs in a separate thread, and prediction uses the in-memory incumbent.

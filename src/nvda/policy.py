"""FROZEN decision policy (DECISIONS.md D11-D17). Deliberately NOT read from environment variables,
so runtime configuration cannot change drift or promotion criteria during replay."""

MODEL_KIND = "logreg"            # D8: chosen by walk-forward Brier (see evidence/model_selection.json)

# --- data drift (D11) ---
# Per-feature thresholds = 99th percentile of the no-change PSI distribution on the dev history
# (rolling 250-bar reference vs next 20 bars, 5 bins, Laplace smoothing); see DECISIONS.md D11 / B4.
PSI_THRESHOLDS = {"ret_1": 0.85, "abs_ret": 0.80, "vol_rel": 1.70}
PSI_FEATURES = list(PSI_THRESHOLDS)
PSI_REFERENCE_WINDOW = 250       # bars ending at trained_through, never overlapping the recent window
PSI_RECENT_WINDOW = 20           # most recent valid bars
PSI_BINS = 5
PSI_THRESHOLD = 1.0              # on the normalized statistic max_k(PSI_k / threshold_k)

# --- performance drift (D12) ---
PERF_MIN_MATURED = 15
PERF_WINDOW = 30
PERF_BRIER_MARGIN = 0.03         # rolling model Brier - baseline Brier

# --- retraining (D14) ---
RETRAIN_MIN_LABELED_ROWS = 300
RETRAIN_COOLDOWN_EVENTS = 5

# --- quality gate (D15) ---
GATE_HOLDOUT = 60
GATE_BASELINE_TOLERANCE = 0.005  # candidate Brier <= baseline Brier + tol
GATE_INCUMBENT_TOLERANCE = 0.0   # candidate Brier <= incumbent Brier + tol (on rows unseen by the incumbent)
GATE_MIN_OOS_ROWS = 20           # fewer unseen rows -> incumbent comparison skipped, baseline check still applies

# --- unsafe input (D17) ---
UNSAFE_RETURN_SIGMA = 15.0       # B7: 8 sigma abstained on a plausible move in the mock; abstention costs Brier 1

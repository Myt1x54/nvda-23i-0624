"""FROZEN decision policy (DECISIONS.md D11-D17). Deliberately NOT read from environment variables,
so runtime configuration cannot change drift or promotion criteria during replay."""

MODEL_KIND = "logreg"            # D8: chosen by walk-forward Brier (see evidence/model_selection.json)

# --- data drift (D11) ---
PSI_FEATURES = ["ret_1", "vol_20", "log_volume"]
PSI_REFERENCE_WINDOW = 250       # bars ending at trained_through
PSI_RECENT_WINDOW = 20           # most recent valid bars
PSI_BINS = 10
PSI_THRESHOLD = 0.25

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
GATE_INCUMBENT_TOLERANCE = 0.0   # candidate Brier <= incumbent Brier + tol

# --- unsafe input (D17) ---
UNSAFE_RETURN_SIGMA = 8.0

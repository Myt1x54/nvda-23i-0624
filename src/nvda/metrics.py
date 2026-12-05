"""Prometheus metrics (required names + extras)."""
from prometheus_client import Counter, Gauge, Histogram, Info

PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Invalid bars or snapshots detected")
DRIFT = Gauge("nvda_drift_detected", "1 if the last drift check detected actionable drift")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining outcomes", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing duration (excl. polling)",
                    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 45, 90))
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Failed prediction submission attempts")

# extras
DRIFT_PSI = Gauge("nvda_drift_psi", "Latest PSI per feature", ["feature"])
ROLLING_BRIER = Gauge("nvda_rolling_brier", "Rolling Brier on matured labels", ["who"])
MATURED = Gauge("nvda_matured_labels", "Number of matured (settled) predictions")
MODEL_INFO = Info("nvda_model", "Currently serving model")
MODEL_VERSION_NUM = Gauge("nvda_model_version_number", "Numeric part of serving model version")
LAST_PROB = Gauge("nvda_last_probability_up", "Last submitted probability_up")
EVENTS = Counter("nvda_events_processed_total", "OPEN events processed", ["outcome"])
EVIDENCE_FAILURES = Counter("nvda_evidence_failures_total", "Failed agent-event deliveries")
POLLS = Counter("nvda_polls_total", "Session polls", ["phase"])
AGENT_UP = Gauge("nvda_agent_running", "1 while the agent loop is alive")
RETRAIN_BLOCKED = Counter("nvda_retrain_blocked_total", "Retrain attempts blocked by insufficient data")


def set_model(manifest: dict | None) -> None:
    if not manifest:
        MODEL_INFO.info({"version": "none"})
        MODEL_VERSION_NUM.set(0)
        return
    v = manifest["model_version"]
    MODEL_INFO.info({"version": v, "kind": str(manifest.get("kind")), "sha256": manifest["model_sha256"][:12],
                     "trained_through": str(manifest.get("trained_through"))})
    try:
        MODEL_VERSION_NUM.set(int(v.split("-v")[1]))
    except (IndexError, ValueError):
        pass

import pytest

from nvda.contract import KEYS, build_envelope

MAN = {"model_version": "nvda-v1", "model_sha256": "a" * 64, "trained_through": "2025-03-05"}
BASE = dict(roll_no="23I-0624", session_id="s", event_id="e1", as_of="2025-03-06", target_date="2025-03-07",
            manifest=MAN, data_sha256="b" * 64, drift_detected=False)


@pytest.mark.parametrize("p,d", [(0.63, "UP"), (0.5, "DOWN"), (0.30, "DOWN"), (0.5000001, "UP"), (0.0, "DOWN"), (1.0, "UP")])
def test_direction_rule(p, d):
    env = build_envelope(probability_up=p, **BASE)
    assert env["direction"] == d and env["status"] == "PREDICTED" and env["reason_code"] == "OK"
    assert list(env) == KEYS


@pytest.mark.parametrize("p", [1.2, -0.1, float("nan"), float("inf"), None])
def test_invalid_probability_rejected(p):
    with pytest.raises(ValueError):
        build_envelope(probability_up=p, **BASE)


@pytest.mark.parametrize("code", ["INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"])
def test_abstention_shape(code):
    env = build_envelope(probability_up=0.7, reason_code=code, **{**BASE, "manifest": None, "data_sha256": None})
    assert env["status"] == "ABSTAINED"
    assert env["direction"] is None and env["probability_up"] is None
    assert isinstance(env["drift_detected"], bool)
    assert env["model_version"] is None


def test_unknown_reason_code_rejected():
    with pytest.raises(ValueError):
        build_envelope(probability_up=0.6, reason_code="MAYBE", **BASE)


def test_roll_no_preserves_leading_zeros():
    env = build_envelope(probability_up=0.6, **{**BASE, "roll_no": "0023"})
    assert env["roll_no"] == "0023"

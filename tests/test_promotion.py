import json

import pytest

from nvda import policy
from nvda.registry import Registry, training_cycle
from tests.test_leakage import frame


@pytest.fixture
def df():
    return frame(500, seed=7)


def test_passing_candidate_is_promoted_and_serving(tmp_path, df, monkeypatch):
    monkeypatch.setattr(policy, "GATE_BASELINE_TOLERANCE", 1.0)
    reg = Registry(tmp_path / "m")
    res = training_cycle(reg, df, "a" * 64, "t1", tmp_path / "ev")
    assert res["outcome"] == "promoted"
    assert reg.current_version() == "nvda-v1"
    model, man = reg.load_current()
    assert man["model_sha256"] == res["manifest"]["model_sha256"]
    assert json.loads((tmp_path / "ev" / "model_manifest.json").read_text())["model_version"] == "nvda-v1"


def test_failing_candidate_is_rejected_and_incumbent_keeps_serving(tmp_path, df, monkeypatch):
    monkeypatch.setattr(policy, "GATE_BASELINE_TOLERANCE", 1.0)
    reg = Registry(tmp_path / "m")
    training_cycle(reg, df, "a" * 64, "t1")
    sha_before = reg.manifest()["model_sha256"]
    monkeypatch.setattr(policy, "GATE_BASELINE_TOLERANCE", -1.0)  # impossible gate
    res = training_cycle(reg, frame(520, seed=8), "b" * 64, "t2")
    assert res["outcome"] == "rejected"
    assert res["gate"]["checks"]["beats_baseline"] is False
    assert reg.current_version() == "nvda-v1"
    assert reg.manifest()["model_sha256"] == sha_before


def test_insufficient_data_is_blocked(tmp_path):
    res = training_cycle(Registry(tmp_path), frame(200), None, "t")
    assert res["outcome"] == "blocked" and res["reason"] == "insufficient_labeled_rows"


def test_bootstrap_falls_back_to_baseline_family(tmp_path, df, monkeypatch):
    calls = []
    orig = Registry.quality_gate

    def gate(self, cand):
        g = orig(self, cand)
        calls.append(cand["kind"])
        if cand["kind"] != "baseline":
            g["passed"] = False
        return g

    monkeypatch.setattr(Registry, "quality_gate", gate)
    monkeypatch.setattr(policy, "GATE_BASELINE_TOLERANCE", 1.0)
    reg = Registry(tmp_path)
    res = training_cycle(reg, df, None, "t")
    assert calls == ["logreg", "baseline"]
    assert res["outcome"] == "promoted" and reg.manifest()["kind"] == "baseline"


def test_rollback_and_tampered_artifact(tmp_path, df, monkeypatch):
    monkeypatch.setattr(policy, "GATE_BASELINE_TOLERANCE", 1.0)
    monkeypatch.setattr(policy, "GATE_INCUMBENT_TOLERANCE", 1.0)
    reg = Registry(tmp_path)
    training_cycle(reg, df, None, "t1")
    training_cycle(reg, frame(520, seed=9), None, "t2")
    assert reg.current_version() == "nvda-v2"
    assert reg.rollback() == "nvda-v1"
    assert reg.current_version() == "nvda-v1"
    (tmp_path / "nvda-v1" / "model.joblib").write_bytes(b"tampered")
    assert reg.load_current() is None  # hash check refuses to serve -> agent abstains MODEL_UNAVAILABLE


def test_broken_serving_artifact_falls_back_to_previous(tmp_path, df, monkeypatch):
    """B12: deleted/corrupt current model -> previous promoted version serves; corrupt pointer -> None, no crash."""
    monkeypatch.setattr(policy, "GATE_BASELINE_TOLERANCE", 1.0)
    monkeypatch.setattr(policy, "GATE_INCUMBENT_TOLERANCE", 1.0)
    reg = Registry(tmp_path)
    training_cycle(reg, df, None, "t1")
    training_cycle(reg, frame(520, seed=9), None, "t2")
    (tmp_path / "nvda-v2" / "model.joblib").unlink()
    _, man = reg.load_current()
    assert man["model_version"] == "nvda-v1"
    (tmp_path / "nvda-v2" / "manifest.json").write_text("{not json")
    assert reg.load_current()[1]["model_version"] == "nvda-v1"
    (tmp_path / "current.json").write_text("garbage")
    assert reg.load_current() is None and reg.current_version() is None


def test_incumbent_compared_only_on_rows_it_never_saw(tmp_path, monkeypatch):
    monkeypatch.setattr(policy, "GATE_BASELINE_TOLERANCE", 1.0)
    big = frame(560, seed=21)
    reg = Registry(tmp_path)
    training_cycle(reg, big.iloc[:520].reset_index(drop=True), None, "t1")
    inc_cut = reg.manifest()["trained_through"]
    res = training_cycle(reg, big, None, "t2")
    g = res["gate"]
    assert g["incumbent_comparison"] == "compared"
    assert g["incumbent_oos_rows"] >= policy.GATE_MIN_OOS_ROWS
    hold_dates = big["date"].iloc[-61:-1]
    assert g["incumbent_oos_rows"] == int((hold_dates >= inc_cut).sum())
    # same data again -> no unseen rows -> comparison skipped, baseline check still decides
    res2 = training_cycle(reg, big, None, "t3")
    assert res2["gate"]["incumbent_comparison"] == "skipped_insufficient_oos_rows"

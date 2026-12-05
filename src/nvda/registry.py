"""Local model store + MLflow lineage + quality gate + promotion/rollback (D15, D16).

Layout under MODELS_PATH:
  nvda-v<N>/model.joblib, nvda-v<N>/manifest.json   immutable versions
  candidates/<ts>/...                                 rejected or pending candidates
  current.json                                        {"version": ..., "previous": ...}
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nvda import policy
from nvda.features import build_dataset, training_rows
from nvda.model import DirectionModel, baseline_prob, load, metrics, save, sha256_file

log = logging.getLogger(__name__)


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Registry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- pointers ----
    def _pointer(self) -> dict:
        p = self.root / "current.json"
        try:
            return json.loads(p.read_text()) if p.exists() else {}
        except (OSError, ValueError) as e:  # B12: corrupt pointer -> behave as "no serving model", never crash
            log.error("corrupt current.json: %r", e)
            return {}

    def current_version(self) -> str | None:
        return self._pointer().get("version")

    def manifest(self, version: str | None = None) -> dict | None:
        version = version or self.current_version()
        if not version:
            return None
        p = self.root / version / "manifest.json"
        return json.loads(p.read_text()) if p.exists() else None

    def _load_version(self, version: str) -> tuple[DirectionModel, dict] | None:
        try:
            man = self.manifest(version)
            if not man:
                return None
            path = self.root / man["model_version"] / "model.joblib"
            if sha256_file(path) != man["model_sha256"]:
                log.error("hash mismatch for %s", path)
                return None
            return load(path), man
        except Exception as e:  # noqa: BLE001 - B12: missing/corrupt artifact must never kill the agent
            log.error("cannot load model %s: %r", version, e)
            return None

    def load_current(self) -> tuple[DirectionModel, dict] | None:
        """Serving model; if it is missing/corrupt/tampered, fall back to the previous promoted version (D16).
        None -> caller abstains MODEL_UNAVAILABLE or retrains from available bars."""
        ptr = self._pointer()
        if ptr.get("version") and (got := self._load_version(ptr["version"])):
            return got
        if ptr.get("previous") and (got := self._load_version(ptr["previous"])):
            log.warning("serving model %s unusable, falling back to previous %s", ptr.get("version"), ptr["previous"])
            return got
        return None

    def next_version(self) -> str:
        nums = [int(p.name.split("-v")[1]) for p in self.root.glob("nvda-v*") if p.name.split("-v")[1].isdigit()]
        return f"nvda-v{max(nums, default=0) + 1}"

    # ---- train ----
    def train_candidate(self, df_valid: pd.DataFrame, data_sha256: str | None, data_version: str,
                        kind: str = policy.MODEL_KIND, holdout: int = policy.GATE_HOLDOUT) -> dict[str, Any]:
        """Fit candidate on all matured rows except the holdout, evaluate on holdout, then refit on all rows.
        Returns a dict with the candidate's artifact path and holdout metrics (no promotion here)."""
        ds = build_dataset(df_valid)
        train = training_rows(ds)
        if len(train) < policy.RETRAIN_MIN_LABELED_ROWS:
            return {"status": "BLOCKED", "reason": "insufficient_labeled_rows", "n_labeled": len(train),
                    "required": policy.RETRAIN_MIN_LABELED_ROWS}
        fit_df, hold = train.iloc[:-holdout], train.iloc[-holdout:]
        cand_eval = DirectionModel(kind).fit(fit_df)
        p_hold = cand_eval.predict_proba_up(hold)
        y_hold = hold["label"].astype(int).values
        all_y = train["label"].values
        base = np.array([baseline_prob(all_y[: len(fit_df) + j]) for j in range(len(hold))])
        hold_metrics = metrics(y_hold, p_hold)
        hold_metrics["baseline_brier"] = float(np.mean((base - y_hold) ** 2))

        final = DirectionModel(kind).fit(train)
        # trained_through = latest date whose information (incl. its label = next close) was used in fitting
        last_lab_idx = ds.index[ds["label"].notna()][-1]
        trained_through = str(ds.loc[last_lab_idx + 1, "date"]) if last_lab_idx + 1 in ds.index else str(ds.loc[last_lab_idx, "date"])
        cdir = self.root / "candidates" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        sha = save(final, cdir / "model.joblib")
        info = {
            "status": "TRAINED", "kind": kind, "candidate_dir": str(cdir), "model_sha256": sha,
            "trained_through": trained_through, "label_cutoff": str(ds.loc[last_lab_idx, "date"]),
            "n_train": int(len(train)), "data_sha256": data_sha256, "data_version": data_version,
            "holdout_metrics": hold_metrics, "holdout_start": str(hold["date"].iloc[0]),
            "holdout_end": str(hold["date"].iloc[-1]), "created_utc": utcnow(),
            "_eval_hold": hold, "_p_hold": p_hold,  # in-memory only
        }
        (cdir / "candidate.json").write_text(json.dumps({k: v for k, v in info.items() if not k.startswith("_")}, indent=1))
        return info

    # ---- gate ----
    def quality_gate(self, cand: dict[str, Any]) -> dict[str, Any]:
        hold = cand["_eval_hold"]
        cm = cand["holdout_metrics"]
        checks: dict[str, Any] = {}
        y = hold["label"].astype(int).values
        # B8: compare with the incumbent ONLY on holdout rows the incumbent never saw (date >= its trained_through:
        # the label of such a row uses a later close). In-sample rows would bias the gate against every candidate.
        inc = self.load_current()
        inc_brier = cand_oos_brier = None
        n_oos = 0
        if inc:
            oos = (hold["date"] >= inc[1]["trained_through"]).values
            n_oos = int(oos.sum())
            if n_oos >= policy.GATE_MIN_OOS_ROWS:
                inc_brier = float(np.mean((inc[0].predict_proba_up(hold[oos]) - y[oos]) ** 2))
                cand_oos_brier = float(np.mean((cand["_p_hold"][oos] - y[oos]) ** 2))
        reloaded = load(Path(cand["candidate_dir"]) / "model.joblib")
        p_re = reloaded.predict_proba_up(hold)
        checks["probabilities_finite_in_range"] = bool(np.all(np.isfinite(p_re)) and p_re.min() >= 0 and p_re.max() <= 1)
        checks["artifact_hash_stable"] = sha256_file(Path(cand["candidate_dir"]) / "model.joblib") == cand["model_sha256"]
        checks["beats_baseline"] = cm["brier"] <= cm["baseline_brier"] + policy.GATE_BASELINE_TOLERANCE
        checks["not_worse_than_incumbent"] = (True if inc_brier is None
                                              else cand_oos_brier <= inc_brier + policy.GATE_INCUMBENT_TOLERANCE)
        passed = all(checks.values())
        return {"passed": passed, "checks": checks, "candidate_brier": cm["brier"],
                "baseline_brier": cm["baseline_brier"], "incumbent_brier": inc_brier,
                "candidate_brier_on_incumbent_oos": cand_oos_brier, "incumbent_oos_rows": n_oos,
                "incumbent_comparison": ("skipped_insufficient_oos_rows" if inc and inc_brier is None
                                         else "compared" if inc else "no_incumbent"),
                "incumbent_version": self.current_version(),
                "criteria": {"baseline_tolerance": policy.GATE_BASELINE_TOLERANCE,
                             "incumbent_tolerance": policy.GATE_INCUMBENT_TOLERANCE, "holdout": policy.GATE_HOLDOUT,
                             "min_incumbent_oos_rows": policy.GATE_MIN_OOS_ROWS}}

    # ---- promote / rollback ----
    def promote(self, cand: dict[str, Any], gate: dict[str, Any], mlflow_run_id: str | None = None) -> dict:
        version = self.next_version()
        vdir = self.root / version
        shutil.copytree(cand["candidate_dir"], vdir)
        man = {k: v for k, v in cand.items() if not k.startswith("_") and k not in ("candidate_dir", "status")}
        man.update({"model_version": version, "model_path": str(vdir / "model.joblib"), "promoted_utc": utcnow(),
                    "mlflow_run_id": mlflow_run_id, "gate": gate})
        (vdir / "manifest.json").write_text(json.dumps(man, indent=1))
        prev = self.current_version()
        tmp = self.root / "current.json.tmp"
        tmp.write_text(json.dumps({"version": version, "previous": prev, "updated_utc": utcnow()}))
        os.replace(tmp, self.root / "current.json")
        return man

    def rollback(self) -> str | None:
        ptr = self._pointer()
        prev = ptr.get("previous")
        if prev and (self.root / prev / "model.joblib").exists():
            tmp = self.root / "current.json.tmp"
            tmp.write_text(json.dumps({"version": prev, "previous": None, "updated_utc": utcnow(), "rolled_back_from": ptr.get("version")}))
            os.replace(tmp, self.root / "current.json")
            return prev
        return None


def training_cycle(reg: Registry, df_valid: pd.DataFrame, data_sha256: str | None, data_version: str,
                   evidence_dir: str | Path | None = None, kind: str = policy.MODEL_KIND,
                   provenance: dict | None = None) -> dict[str, Any]:
    """train -> quality gate -> MLflow -> promote or reject. Used by `make train` and by the agent.

    Bootstrap: with no incumbent, if the chosen family fails the baseline check we fall back to the
    'baseline' family (equal to the scoring baseline by construction) so a serving model always exists (D16)."""
    cand = reg.train_candidate(df_valid, data_sha256, data_version, kind=kind)
    if cand["status"] == "BLOCKED":
        return {"outcome": "blocked", **cand}
    gate = reg.quality_gate(cand)
    if not gate["passed"] and reg.current_version() is None and kind != "baseline":
        log.warning("bootstrap: %s failed gate %s, falling back to baseline family", kind, gate["checks"])
        return training_cycle(reg, df_valid, data_sha256, data_version, evidence_dir, kind="baseline", provenance=provenance)
    cand.update(provenance or {})
    decision = "promoted" if gate["passed"] else "rejected"
    run_id = log_mlflow(cand, gate, {"holdout": policy.GATE_HOLDOUT}, decision,
                        reg.next_version() if gate["passed"] else None)
    result = {"outcome": decision, "gate": gate, "mlflow_run_id": run_id,
              "candidate": {k: v for k, v in cand.items() if not k.startswith("_")}}
    if gate["passed"]:
        man = reg.promote(cand, gate, run_id)
        result["manifest"] = man
        if evidence_dir:
            Path(evidence_dir).mkdir(parents=True, exist_ok=True)
            (Path(evidence_dir) / "model_manifest.json").write_text(json.dumps(man, indent=1))
    return result


# ---------- MLflow (best effort: training never fails because tracking is down) ----------
def log_mlflow(cand: dict, gate: dict, params: dict, decision: str, model_version: str | None) -> str | None:
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        return None
    # B5: never let tracking block training/polling. Fast health probe + capped client retries.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    if uri.startswith("http"):
        try:
            import httpx

            if httpx.get(uri.rstrip("/") + "/health", timeout=2.0).status_code != 200:
                raise RuntimeError("unhealthy")
        except Exception as e:  # noqa: BLE001
            log.warning("MLflow unreachable (%s); skipping tracking for this run", e)
            return None
    try:
        import mlflow

        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("nvda-direction")
        with mlflow.start_run(run_name=f"{cand.get('data_version')}-{decision}") as run:
            mlflow.log_params({**params, "kind": cand["kind"], "data_version": cand["data_version"],
                               "data_sha256": cand["data_sha256"], "trained_through": cand["trained_through"],
                               "n_train": cand["n_train"]})
            mlflow.log_metrics({f"holdout_{k}": v for k, v in cand["holdout_metrics"].items() if isinstance(v, (int, float))})
            if gate.get("incumbent_brier") is not None:
                mlflow.log_metric("incumbent_brier", gate["incumbent_brier"])
            mlflow.set_tags({"decision": decision, "model_version": model_version or "", "model_sha256": cand["model_sha256"],
                             "gate_passed": str(gate["passed"])})
            mlflow.log_artifact(str(Path(cand["candidate_dir"]) / "model.joblib"))
            mlflow.log_dict(gate, "gate.json")
            return run.info.run_id
    except Exception as e:  # noqa: BLE001
        log.warning("MLflow logging failed: %s", e)
        return None

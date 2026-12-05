"""`make train`: train -> gate -> promote/reject.

Data source (spec: "local development CSV in development and currently visible data during replay"):
  --source auto (default): if a replay connection is active (DATA_MODE resolves to replay, or a popup
  connection exists in STATE_PATH) and the agent's state store holds visible bars, train on those validated
  visible bars (never future data: the store only contains bars the market API has released); else the CSV.
  --source csv | state forces one.
Usage: python -m nvda.train_cli [--source auto|csv|state] [--csv PATH] [--data-version v2]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path


from nvda.data import canonical_sha256, file_sha256, load_csv_bars, validate_bars
from nvda.registry import Registry, training_cycle


def _replay_active(state_path: str) -> bool:
    from nvda.config import Settings

    try:
        mode = Settings().data_mode
    except Exception:  # noqa: BLE001
        mode = "offline"
    return mode == "replay" or (Path(state_path) / "connection.json").exists()


def main(argv: list[str] | None = None) -> dict:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["auto", "csv", "state"], default="auto")
    ap.add_argument("--csv", default=os.getenv("DATASET_PATH", "data/nvda.csv"))
    ap.add_argument("--data-version", default=os.getenv("DATA_VERSION"))
    ap.add_argument("--models", default=os.getenv("MODELS_PATH", "models"))
    ap.add_argument("--evidence", default=os.getenv("EVIDENCE_PATH", "evidence"))
    ap.add_argument("--state", default=os.getenv("STATE_PATH", "state"))
    a = ap.parse_args(argv)

    bars, prov, version = None, {}, a.data_version
    db = Path(a.state) / "agent.db"
    use_state = a.source == "state" or (a.source == "auto" and db.exists() and _replay_active(a.state))
    if use_state:
        from nvda.store import Store

        bars = Store(str(db)).all_bars()
        if not bars and a.source == "state":
            raise SystemExit("no visible bars in the state store")
        if bars:
            prov = {"source": "state_store_visible_bars", "state_db": str(db), "visible_through": bars[-1]["date"],
                    "n_visible": len(bars)}
            version = version or f"replay-visible-{bars[-1]['date']}"
    if not bars:
        bars = load_csv_bars(a.csv)
        prov = {"source": "csv", "dataset_path": a.csv, "dataset_file_sha256": file_sha256(a.csv)}
        dvc_file = Path(a.csv + ".dvc")
        if dvc_file.exists():  # DVC pointer committed in Git -> reproducible `dvc pull`
            md5 = next((ln.split(":", 1)[1].strip() for ln in dvc_file.read_text().splitlines() if "md5:" in ln), None)
            prov.update({"dvc_file": str(dvc_file), "dvc_md5": md5})
        version = version or "v2"
    rep = validate_bars(bars)
    res = training_cycle(Registry(a.models), rep.valid, canonical_sha256(bars), version, a.evidence, provenance=prov)
    res.get("candidate", {}).pop("candidate_dir", None)
    out = {"invalid_rows": rep.n_invalid, "data_source": prov.get("source"), **res}
    print(json.dumps(out, indent=1, default=str))
    return out


if __name__ == "__main__":
    main()

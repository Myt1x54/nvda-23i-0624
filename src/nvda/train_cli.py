"""`make train`: train -> gate -> promote/reject on the local CSV (offline) or a given CSV.

Usage: python -m nvda.train_cli [--csv PATH] [--data-version v2]
"""
from __future__ import annotations

import argparse
import json
import logging
import os

from pathlib import Path

from nvda.data import canonical_sha256, file_sha256, load_csv_bars, validate_bars
from nvda.registry import Registry, training_cycle


def main() -> None:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.getenv("DATASET_PATH", "data/nvda.csv"))
    ap.add_argument("--data-version", default=os.getenv("DATA_VERSION", "v2"))
    ap.add_argument("--models", default=os.getenv("MODELS_PATH", "models"))
    ap.add_argument("--evidence", default=os.getenv("EVIDENCE_PATH", "evidence"))
    a = ap.parse_args()

    bars = load_csv_bars(a.csv)
    rep = validate_bars(bars)
    prov = {"dataset_path": a.csv, "dataset_file_sha256": file_sha256(a.csv)}
    dvc_file = Path(a.csv + ".dvc")
    if dvc_file.exists():  # DVC pointer committed in Git -> reproducible `dvc pull`
        md5 = next((ln.split(":", 1)[1].strip() for ln in dvc_file.read_text().splitlines() if "md5:" in ln), None)
        prov.update({"dvc_file": str(dvc_file), "dvc_md5": md5})
    res = training_cycle(Registry(a.models), rep.valid, canonical_sha256(bars), a.data_version, a.evidence,
                         provenance=prov)
    res.get("candidate", {}).pop("candidate_dir", None)
    print(json.dumps({"invalid_rows": rep.n_invalid, **res}, indent=1, default=str))


if __name__ == "__main__":
    main()

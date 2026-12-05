"""Model families, walk-forward evaluation and artifact IO (D8, D10)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nvda.features import FEATURES, build_dataset, training_rows

BASELINE_WINDOW = 60
CLIP = (0.05, 0.95)
SHRINK = 0.5  # D8: final p = base + SHRINK * (p_logreg - base); chosen from a small walk-forward grid


def baseline_prob(labels: pd.Series | np.ndarray) -> float:
    """Instructor's causal baseline: UP fraction over up to the last 60 labels, clipped to [0.05, 0.95]."""
    y = np.asarray(labels, dtype=float)[-BASELINE_WINDOW:]
    p = 0.5 if len(y) == 0 else float(y.mean())
    return float(np.clip(p, *CLIP))


def make_model(kind: str):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.005, max_iter=1000))
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.03, max_iter=150, min_samples_leaf=40, l2_regularization=1.0, random_state=0
        )
    raise ValueError(kind)


class DirectionModel:
    """Serializable wrapper. Probabilities are clipped to [0.02, 0.98] to bound Brier/log-loss damage."""

    def __init__(self, kind: str):
        self.kind = kind
        self.est = None
        self.base_p = 0.5

    def fit(self, train: pd.DataFrame) -> "DirectionModel":
        y = train["label"].astype(int).values
        self.base_p = baseline_prob(y)
        if self.kind != "baseline":
            self.est = make_model(self.kind).fit(train[FEATURES].values, y)
        return self

    def predict_proba_up(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "baseline":
            return np.full(len(X), self.base_p)
        p = self.est.predict_proba(X[FEATURES].values)[:, 1]
        if self.kind == "logreg":
            p = self.base_p + SHRINK * (p - self.base_p)
        return np.clip(p, 0.02, 0.98)


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    out = {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "accuracy": float(accuracy_score(y, (p > 0.5).astype(int))),
        "n": int(len(y)),
        "up_rate": float(y.mean()) if len(y) else float("nan"),
    }
    if len(set(y)) == 2:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y, (p > 0.5).astype(int)))
        out["auc"] = float(roc_auc_score(y, p))
    return out


def walk_forward(train: pd.DataFrame, kind: str, start: int = 500, step: int = 60) -> dict[str, Any]:
    """Expanding window: fit on rows [0, i), predict rows [i, i+step). Baseline is recomputed causally per row."""
    ps, ys, bs = [], [], []
    for i in range(start, len(train), step):
        fit_df, test_df = train.iloc[:i], train.iloc[i : i + step]
        m = DirectionModel(kind).fit(fit_df)
        ps.append(m.predict_proba_up(test_df))
        ys.append(test_df["label"].values)
        # per-row causal baseline over labels strictly before each test row
        all_y = train["label"].values
        bs.append(np.array([baseline_prob(all_y[:j]) for j in range(i, i + len(test_df))]))
    p, y, b = np.concatenate(ps), np.concatenate(ys), np.concatenate(bs)
    res = metrics(y, p)
    res["baseline_brier"] = float(brier_score_loss(y.astype(int), b))
    res["skill_vs_baseline"] = float(1 - res["brier"] / res["baseline_brier"])
    return res


def compare(df_valid: pd.DataFrame, kinds=("baseline", "logreg", "hgb")) -> dict[str, dict]:
    train = training_rows(build_dataset(df_valid))
    return {k: walk_forward(train, k) for k in kinds}


# ---------- artifact IO ----------
def save(model: DirectionModel, path: str | Path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return sha256_file(path)


def load(path: str | Path) -> DirectionModel:
    return joblib.load(path)


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


if __name__ == "__main__":
    from nvda.data import load_valid_frame

    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--csv", default="data/nvda.csv")
    a = ap.parse_args()
    df, _ = load_valid_frame(a.csv)
    res = compare(df)
    print(pd.DataFrame(res).T[["n", "brier", "baseline_brier", "skill_vs_baseline", "log_loss", "accuracy",
                               "balanced_accuracy", "auc"]].round(4).to_string())
    print(json.dumps(res, indent=1))

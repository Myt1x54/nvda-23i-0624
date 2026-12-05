"""Runtime configuration from environment. Frozen decision policy lives in policy.py, not here."""
from __future__ import annotations

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    roll_no: str = "23I-0624"
    data_mode: str = "offline"
    dataset_path: str = "/data/nvda.csv"
    market_api_url: str = ""
    market_api_token: str = ""
    session_id: str = ""
    poll_seconds: float = 5.0
    bars_limit: int = 750
    evidence_path: str = "/evidence"
    state_path: str = "/state"
    models_path: str = "/models"
    mlflow_tracking_uri: str = ""
    agent_enabled: bool = True
    http_timeout: float = 10.0

    @field_validator("data_mode")
    @classmethod
    def _mode(cls, v: str) -> str:
        v = v.strip().lower()
        if v not in ("offline", "replay"):
            raise ValueError("DATA_MODE must be 'offline' or 'replay'")
        return v

    @field_validator("bars_limit")
    @classmethod
    def _limit(cls, v: int) -> int:
        if not 1 <= v <= 1500:
            raise ValueError("BARS_LIMIT must be 1..1500")
        return v

    @field_validator("poll_seconds")
    @classmethod
    def _poll(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("POLL_SECONDS must be positive")
        return v

    def replay_config_errors(self) -> list[str]:
        """Replay must refuse to start without credentials (spec). Offline never needs them."""
        if self.data_mode != "replay":
            return []
        missing = [k for k in ("market_api_url", "market_api_token", "session_id", "roll_no")
                   if is_placeholder(getattr(self, k))]
        return [f"missing {m.upper()}" for m in missing]


PLACEHOLDER = "REPLACE_WITH_INSTRUCTOR_VALUE"


def is_placeholder(v: str | None) -> bool:
    """Empty or a documented placeholder (e.g. REPLACE_WITH_INSTRUCTOR_VALUE, <token>) counts as not configured."""
    v = (v or "").strip()
    return not v or v.upper().startswith("REPLACE") or v.upper() in {"CHANGEME", "TODO", "TBD"} or (v.startswith("<") and v.endswith(">"))


@lru_cache
def get_settings() -> Settings:
    return Settings()

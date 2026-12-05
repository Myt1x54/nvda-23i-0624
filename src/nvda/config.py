"""Runtime configuration from environment. Frozen decision policy lives in policy.py, not here."""
from __future__ import annotations

from functools import lru_cache

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore")

    roll_no: str = "23I-0624"
    # D23: offline | replay | auto (default). auto = replay iff URL, token and session are all real (non-placeholder)
    # values, else offline. So an instructor .env with only ROLL_NO/MARKET_API_URL/MARKET_API_TOKEN/SESSION_ID
    # starts the replay listener, while an explicit DATA_MODE=offline can never contact the central API.
    data_mode: str = "auto"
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
    offline_locked: bool = False  # set by the validator, not from env
    http_timeout: float = 10.0

    @field_validator("data_mode")
    @classmethod
    def _mode(cls, v: str) -> str:
        v = (v or "auto").strip().lower() or "auto"
        if v not in ("offline", "replay", "auto"):
            raise ValueError("DATA_MODE must be 'offline', 'replay' or 'auto'")
        return v

    @model_validator(mode="after")
    def _resolve_auto(self) -> "Settings":
        if self.data_mode == "offline":
            self.offline_locked = True  # explicit offline: runtime connection config is refused (never contacts API)
        if self.data_mode == "auto":
            creds = (self.market_api_url, self.market_api_token, self.session_id)
            self.data_mode = "offline" if any(is_placeholder(c) for c in creds) else "replay"
        return self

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

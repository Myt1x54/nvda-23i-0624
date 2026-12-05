import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture(autouse=True)
def _no_real_tracking(monkeypatch):
    """B9: tests must never log fixture runs into the deployment's real MLflow server."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)

# syntax=docker/dockerfile:1
# BASE can point at a local image that already has the heavy wheels (slow-network builds); CI uses the default.
ARG BASE=python:3.12-slim
FROM ${BASE}

# GIT_COMMIT is stamped at build time (CI passes github.sha) so the running API reports the exact source commit.
ARG GIT_COMMIT=unknown
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src GIT_COMMIT=${GIT_COMMIT}
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends make curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt

COPY . .
RUN useradd -m app && mkdir -p /evidence /state /models && chown -R app /evidence /state /models /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --retries=5 CMD curl -fs http://localhost:8000/health || exit 1
CMD ["uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]

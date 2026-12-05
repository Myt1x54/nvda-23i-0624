"""Instructor market API client. Bearer token on every request; token is never logged."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

TRANSIENT = {429, 500, 502, 503, 504}
FATAL = {401, 403, 409, 413, 422}


@dataclass
class Response:
    status: int | None   # None = transport error
    body: Any
    error: str | None
    retry_after: float | None = None


def parse_deadline(s: str | None) -> float | None:
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


class MarketClient:
    def __init__(self, base_url: str, token: str, timeout: float = 10.0, transport: httpx.BaseTransport | None = None):
        self.base = base_url.rstrip("/")
        self.http = httpx.Client(base_url=self.base, timeout=timeout, transport=transport,
                                 headers={"Authorization": f"Bearer {token}"})

    def _req(self, method: str, path: str, **kw) -> Response:
        try:
            r = self.http.request(method, path, **kw)
        except httpx.HTTPError as e:
            return Response(None, None, f"{type(e).__name__}: {e}")
        try:
            body = r.json()
        except ValueError:
            body = {"raw": r.text[:500]}
        ra = r.headers.get("Retry-After")
        err = None if r.status_code < 400 else f"{body.get('error_code', '')}: {body.get('message', '')}" if isinstance(body, dict) else str(body)
        return Response(r.status_code, body, err, float(ra) if ra and ra.replace(".", "").isdigit() else None)

    def session(self) -> Response:
        return self._req("GET", "/v1/session")

    def bars(self, limit: int) -> Response:
        return self._req("GET", "/v1/bars", params={"limit": limit})

    def post_with_retry(self, path: str, payload: dict, deadline_ts: float | None, on_attempt=None,
                        max_attempts: int = 8, base_sleep: float = 1.0) -> Response:
        """POST the SAME payload until accepted, fatal error, attempts exhausted or deadline passes.
        on_attempt(attempt_no, Response) is called for every attempt (for jsonl logging)."""
        attempt = 0
        resp = Response(None, None, "not attempted")
        while attempt < max_attempts:
            attempt += 1
            resp = self._req("POST", path, json=payload)
            if on_attempt:
                on_attempt(attempt, resp)
            if resp.status in (200, 201) or resp.status in FATAL:
                return resp
            sleep = resp.retry_after if resp.retry_after is not None else min(base_sleep * 2 ** (attempt - 1), 8)
            if deadline_ts is not None and time.time() + sleep > deadline_ts - 1:
                return resp
            time.sleep(sleep)
        return resp

"""Requests-based client for the public LeanSearch endpoint.

This is intentionally separate from ``StandardClient``. The public endpoint is
used as a baseline retriever only; graph augmentation is never sent upstream.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests


PUBLIC_ENDPOINT = "https://leansearch.net/search"
PUBLIC_ENDPOINT_STATUS = "PUBLIC_ENDPOINT_AVAILABLE"
PUBLIC_HEADERS = {
    "Content-Type": "application/json",
    "Accept": "application/json",
    "User-Agent": "LeanGraphSearchEval/0.1 (+research eval; polite rate-limited)",
}
NON_RETRYABLE_STATUS = {401, 403, 404}
TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}


class PublicEndpointError(RuntimeError):
    """Endpoint error with status/header/body context for debugging."""


@dataclass
class PublicEndpointResult:
    name: str
    kind: str | None = None
    score: float | None = None
    distance: float | None = None
    statement: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class PublicEndpointClient:
    def __init__(
        self,
        *,
        cache_dir: str | Path,
        endpoint: str = PUBLIC_ENDPOINT,
        session: Any | None = None,
        timeout_s: float = 60.0,
        rate_limit_s: float = 1.0,
        max_retries: int = 2,
        backoff_s: float = 1.0,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.endpoint = endpoint
        self.session = session or requests.Session()
        self.timeout_s = timeout_s
        self.rate_limit_s = rate_limit_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self._last_uncached_request_at = 0.0
        self.manifest_entries: list[dict[str, Any]] = []

    def search(self, query: str, num_results: int) -> list[PublicEndpointResult]:
        body = {"query": [query], "num_results": int(num_results)}
        cache_path = self.cache_dir / f"{self._cache_key(body)}.json"
        if cache_path.exists():
            payload = json.loads(cache_path.read_text())
            self.manifest_entries.append(
                {
                    "query": query,
                    "num_results": int(num_results),
                    "cache_path": str(cache_path),
                    "cache_hit": True,
                }
            )
            return self._parse_results(payload)

        payload = self._post_json(body)
        cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        self.manifest_entries.append(
            {
                "query": query,
                "num_results": int(num_results),
                "cache_path": str(cache_path),
                "cache_hit": False,
            }
        )
        return self._parse_results(payload)

    def write_manifest(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "endpoint_status": PUBLIC_ENDPOINT_STATUS,
                    "endpoint": self.endpoint,
                    "cache_dir": str(self.cache_dir),
                    "entries": self.manifest_entries,
                },
                indent=2,
            )
        )

    def _cache_key(self, body: dict[str, Any]) -> str:
        raw = json.dumps({"endpoint": self.endpoint, "body": body}, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _post_json(self, body: dict[str, Any]) -> Any:
        attempt = 0
        while True:
            self._rate_limit()
            try:
                response = self.session.post(
                    self.endpoint,
                    headers=PUBLIC_HEADERS,
                    json=body,
                    timeout=self.timeout_s,
                )
            except requests.RequestException as e:
                if attempt >= self.max_retries:
                    raise PublicEndpointError(f"request failed after retries: {type(e).__name__}: {e}") from e
                time.sleep(self.backoff_s * (2**attempt))
                attempt += 1
                continue

            if 200 <= response.status_code < 300:
                return response.json()
            if response.status_code in NON_RETRYABLE_STATUS or response.status_code not in TRANSIENT_STATUS:
                raise self._http_error(response)
            if attempt >= self.max_retries:
                raise self._http_error(response)
            time.sleep(self.backoff_s * (2**attempt))
            attempt += 1

    def _rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_uncached_request_at
        if self._last_uncached_request_at and elapsed < self.rate_limit_s:
            time.sleep(self.rate_limit_s - elapsed)
        self._last_uncached_request_at = time.monotonic()

    def _http_error(self, response: Any) -> PublicEndpointError:
        headers = dict(getattr(response, "headers", {}) or {})
        text = getattr(response, "text", "") or ""
        return PublicEndpointError(
            f"public endpoint returned status={response.status_code}; "
            f"headers={headers}; body={text[:3000]}"
        )

    def _parse_results(self, payload: Any) -> list[PublicEndpointResult]:
        rows = self._extract_rows(payload)
        return [self._parse_one(row) for row in rows if isinstance(row, dict)]

    def _extract_rows(self, payload: Any) -> list[Any]:
        if isinstance(payload, dict):
            payload = payload.get("results") or payload.get("data") or payload.get("result") or []
        if not isinstance(payload, list):
            return []
        if payload and isinstance(payload[0], list):
            return payload[0]
        return payload

    def _parse_one(self, item: dict[str, Any]) -> PublicEndpointResult:
        result = item.get("result") if isinstance(item.get("result"), dict) else item
        name = result.get("name") or item.get("name") or result.get("full_name") or item.get("full_name") or ""
        if isinstance(name, list):
            parsed_name = ".".join(str(part) for part in name)
        else:
            parsed_name = str(name)
        score = _float_or_none(
            item.get("score")
            or item.get("rerank_score")
            or item.get("graph_score")
            or result.get("score")
        )
        distance = _float_or_none(item.get("distance") or result.get("distance"))
        statement = (
            result.get("statement")
            or item.get("statement")
            or result.get("signature")
            or result.get("type")
            or item.get("signature")
            or item.get("type")
        )
        known = {
            "result",
            "name",
            "full_name",
            "kind",
            "score",
            "rerank_score",
            "graph_score",
            "distance",
            "statement",
            "signature",
            "type",
        }
        metadata = {k: v for k, v in item.items() if k not in known}
        if result is not item:
            metadata.update({f"result_{k}": v for k, v in result.items() if k not in known})
        return PublicEndpointResult(
            name=parsed_name,
            kind=result.get("kind") or item.get("kind"),
            score=score,
            distance=distance,
            statement=statement,
            metadata=metadata,
        )


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

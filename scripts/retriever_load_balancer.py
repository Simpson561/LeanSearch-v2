#!/usr/bin/env python3
"""Least-active reverse proxy for identical local LeanSearch services.

This process changes only request routing.  It forwards request and response
bodies byte-for-byte and never retries a request after it has been admitted by
a backend, so a slow request cannot accidentally consume compute twice.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response


log = logging.getLogger("retriever_load_balancer")


class BackendPool:
    def __init__(self, backends: list[str]) -> None:
        if not backends:
            raise ValueError("at least one backend is required")
        self.backends = [backend.rstrip("/") for backend in backends]
        self.active = [0] * len(self.backends)
        self.next_tie = 0
        self.lock = asyncio.Lock()

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[tuple[int, str]]:
        async with self.lock:
            minimum = min(self.active)
            candidates = [
                index for index, count in enumerate(self.active) if count == minimum
            ]
            index = next(
                (
                    candidate
                    for offset in range(len(self.backends))
                    if (candidate := (self.next_tie + offset) % len(self.backends))
                    in candidates
                ),
                candidates[0],
            )
            self.next_tie = (index + 1) % len(self.backends)
            self.active[index] += 1
        try:
            yield index, self.backends[index]
        finally:
            async with self.lock:
                self.active[index] -= 1

    async def snapshot(self) -> list[dict[str, object]]:
        async with self.lock:
            return [
                {"url": backend, "active_requests": self.active[index]}
                for index, backend in enumerate(self.backends)
            ]


def create_app(backends: list[str], timeout_s: float) -> FastAPI:
    pool = BackendPool(backends)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        timeout = httpx.Timeout(timeout_s, connect=10.0)
        app.state.client = httpx.AsyncClient(
            timeout=timeout,
            limits=httpx.Limits(
                max_connections=max(16, 8 * len(backends)),
                max_keepalive_connections=max(8, 4 * len(backends)),
            ),
        )
        yield
        await app.state.client.aclose()

    app = FastAPI(lifespan=lifespan)

    async def forward(path: str, request: Request) -> Response:
        body = await request.body()
        async with pool.acquire() as (index, backend):
            started = asyncio.get_running_loop().time()
            try:
                upstream = await app.state.client.request(
                    request.method,
                    f"{backend}/{path}",
                    content=body,
                    headers={
                        "content-type": request.headers.get(
                            "content-type", "application/json"
                        )
                    },
                )
            except httpx.TimeoutException as exc:
                log.error("backend[%d] timeout path=/%s: %s", index, path, exc)
                return JSONResponse(
                    status_code=504,
                    content={"detail": f"backend timeout: {type(exc).__name__}"},
                )
            except httpx.TransportError as exc:
                log.error("backend[%d] transport error path=/%s: %s", index, path, exc)
                return JSONResponse(
                    status_code=502,
                    content={"detail": f"backend transport error: {type(exc).__name__}"},
                )
            elapsed = asyncio.get_running_loop().time() - started
            log.info(
                "backend[%d] %s /%s status=%d elapsed=%.2fs",
                index,
                request.method,
                path,
                upstream.status_code,
                elapsed,
            )
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                media_type=upstream.headers.get("content-type"),
            )

    @app.post("/search")
    async def search(request: Request) -> Response:
        return await forward("search", request)

    @app.post("/graph_expand")
    async def graph_expand(request: Request) -> Response:
        return await forward("graph_expand", request)

    @app.post("/search_with_profile")
    async def search_with_profile(request: Request) -> Response:
        return await forward("search_with_profile", request)

    @app.get("/health")
    async def health() -> JSONResponse:
        rows = []
        for backend in backends:
            try:
                response = await app.state.client.get(f"{backend.rstrip('/')}/health")
                response.raise_for_status()
                payload = response.json()
                rows.append(
                    {
                        "url": backend.rstrip("/"),
                        "status": payload.get("status"),
                        "source_fingerprint": payload.get(
                            "loaded_retrieval_source_fingerprint"
                        ),
                        "graph": payload.get("graph"),
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "url": backend.rstrip("/"),
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        fingerprints = [
            row.get("source_fingerprint")
            for row in rows
            if row.get("status") == "ok"
        ]
        healthy = all(row.get("status") == "ok" for row in rows)
        identical = healthy and bool(fingerprints) and all(
            fingerprint == fingerprints[0] for fingerprint in fingerprints[1:]
        )
        return JSONResponse(
            status_code=200 if identical else 503,
            content={
                "status": "ok" if identical else "error",
                "identical_backends": identical,
                "backends": rows,
                "load": await pool.snapshot(),
            },
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backend",
        action="append",
        required=True,
        help="Backend base URL; repeat once per replica.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18005)
    parser.add_argument("--timeout-s", type=float, default=650.0)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(message)s",
    )
    uvicorn.run(create_app(args.backend, args.timeout_s), host=args.host, port=args.port)


if __name__ == "__main__":
    main()

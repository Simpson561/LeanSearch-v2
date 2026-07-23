#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Smoke-test a deployed standard or graph LeanSearch container."""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request


def _json_request(url: str, *, body: dict | None = None, timeout: float = 120.0):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--mode", choices=("standard", "graph"), default="graph")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()
    root = args.url.rstrip("/")

    try:
        health = _json_request(f"{root}/health", timeout=args.timeout)
        if health.get("status") != "ok":
            raise RuntimeError(f"non-ok health response: {health}")
        # Deliberately omit graph_augment: the Docker deployment default must
        # select the requested mode rather than relying on a smoke-only flag.
        results = _json_request(
            f"{root}/search",
            body={
                "query": ["finite sum over a singleton"],
                "num_results": 10,
                "rerank": True,
                "retrieve_k": 50,
            },
            timeout=args.timeout,
        )
        rows = results[0] if isinstance(results, list) and results else []
        graph_evidence = any(
            isinstance(row, dict) and ("graph_score" in row or "seed_source" in row)
            for row in rows
        )
        if args.mode == "graph" and not graph_evidence:
            raise RuntimeError("graph smoke returned no graph metadata; graph default is not active")
        if args.mode == "standard" and graph_evidence:
            raise RuntimeError("standard smoke unexpectedly returned graph metadata")
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, RuntimeError) as exc:
        print(json.dumps({"status": "FAILED", "mode": args.mode, "error": str(exc)}, indent=2))
        return 1

    print(
        json.dumps(
            {
                "status": "PASSED",
                "mode": args.mode,
                "result_count": len(rows),
                "graph_evidence_present": graph_evidence,
                "health": health,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

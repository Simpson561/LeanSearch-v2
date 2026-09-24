#!/usr/bin/env python3
"""Bounded concurrency probe for the local Graph Search endpoint.

The probe compares two representative requests run sequentially and at the
requested concurrency, checks exact result-order equality and reranker profile
integrity, samples GPU memory, and writes a compact JSON audit artifact.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import httpx


QUERIES = [
    "Finsupp.sum_mapDomain_index lemma: the sum of a function over Finsupp.mapDomain equals a sum over the original support for reindexing pushforward weights.",
    "SimpleGraph.IsContained lemmas for a complete bipartite graph, graph copies, and composing a copy with a graph isomorphism.",
]


async def _gpu_memory_sampler(stop: asyncio.Event) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    while not stop.is_set():
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-gpu=index,memory.used",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        stdout, _ = await proc.communicate()
        if proc.returncode == 0:
            memory = {}
            for line in stdout.decode().splitlines():
                gpu, used = (part.strip() for part in line.split(",", 1))
                memory[gpu] = int(used)
            samples.append({"unix_s": time.time(), "memory_used_mib": memory})
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.2)
        except TimeoutError:
            pass
    return samples


async def _request(client: httpx.AsyncClient, base_url: str, query: str) -> dict[str, Any]:
    started = time.perf_counter()
    response = await client.post(
        f"{base_url.rstrip('/')}/search_with_profile",
        json={
            "query": [query],
            "num_results": 30,
            "rerank": True,
            "graph_augment": True,
            "graph_initial_top_n": 50,
            "graph_expand_m": 200,
            "graph_final_top_k": 100,
            "rank_fusion": "qwen_ppr_zscore",
            "return_metadata": True,
        },
    )
    elapsed = time.perf_counter() - started
    response.raise_for_status()
    payload = response.json()
    results = payload["results"][0]
    profile = payload["profiles"][0]
    return {
        "query": query,
        "elapsed_s": elapsed,
        "names": [".".join(row["result"]["name"]) for row in results],
        "result_count": len(results),
        "profile": profile,
    }


async def _main(args: argparse.Namespace) -> None:
    base_url = args.url.rstrip("/")
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    timeout = httpx.Timeout(args.timeout)
    async with httpx.AsyncClient(timeout=timeout) as client:
        health_response = await client.get(f"{base_url}/health")
        health_response.raise_for_status()
        health = health_response.json()

        # Load the graph artifact and warm CUDA/tokenizer caches before timing
        # either treatment; otherwise the sequential arm pays a one-time cost.
        warmup = await _request(client, base_url, QUERIES[0])

        sequential_started = time.perf_counter()
        sequential = [await _request(client, base_url, query) for query in QUERIES]
        sequential_wall = time.perf_counter() - sequential_started

        stop = asyncio.Event()
        sampler = asyncio.create_task(_gpu_memory_sampler(stop))
        concurrent_started = time.perf_counter()
        try:
            semaphore = asyncio.Semaphore(args.concurrency)

            async def bounded(query: str) -> dict[str, Any]:
                async with semaphore:
                    return await _request(client, base_url, query)

            concurrent = await asyncio.gather(*(bounded(query) for query in QUERIES))
        finally:
            concurrent_wall = time.perf_counter() - concurrent_started
            stop.set()
            memory_samples = await sampler

    exact_order_equal = [
        sequential[index]["names"] == concurrent[index]["names"]
        for index in range(len(QUERIES))
    ]
    profiles = [row["profile"] for row in sequential + concurrent]
    reranker_integrity = all(
        profile.get("rerank_attempted") is True
        and profile.get("rerank_succeeded") is True
        and profile.get("rerank_fallback_used") is False
        for profile in profiles
    )
    peak_memory: dict[str, int] = {}
    for sample in memory_samples:
        for gpu, used in sample["memory_used_mib"].items():
            peak_memory[gpu] = max(peak_memory.get(gpu, 0), int(used))

    speedup = sequential_wall / concurrent_wall
    safety_passed = (
        health.get("max_concurrent_requests") == args.concurrency
        and health.get("request_queue_enabled") is True
        and all(exact_order_equal)
        and reranker_integrity
        and all(row["result_count"] == 100 for row in sequential + concurrent)
    )
    performance_threshold_passed = speedup >= 1.05

    report = {
        "schema_version": 1,
        "url": base_url,
        "requested_concurrency": args.concurrency,
        "queries": QUERIES,
        "health": health,
        "warmup_elapsed_s": warmup["elapsed_s"],
        "sequential": {
            "wall_s": sequential_wall,
            "requests": sequential,
        },
        "concurrent": {
            "wall_s": concurrent_wall,
            "requests": concurrent,
        },
        "speedup": speedup,
        "exact_order_equal": exact_order_equal,
        "reranker_integrity": reranker_integrity,
        "gpu_peak_memory_used_mib": peak_memory,
        "memory_samples": memory_samples,
        "safety_passed": safety_passed,
        "performance_threshold": 1.05,
        "performance_threshold_passed": performance_threshold_passed,
        "recommendation": (
            "safe_and_faster"
            if safety_passed and performance_threshold_passed
            else "safe_but_marginal_throughput"
            if safety_passed
            else "do_not_use"
        ),
        "passed": safety_passed,
    }
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "requested_concurrency",
        "speedup",
        "exact_order_equal",
        "reranker_integrity",
        "gpu_peak_memory_used_mib",
        "safety_passed",
        "performance_threshold_passed",
        "recommendation",
        "passed",
    )}, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18003")
    parser.add_argument("--output", required=True)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()

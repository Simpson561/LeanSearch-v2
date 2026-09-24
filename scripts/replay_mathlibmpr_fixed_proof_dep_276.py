#!/usr/bin/env python3
"""Replay four frozen queries per MathlibMPR problem for proof-dep ablations."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from leansearchv2 import StandardClient  # noqa: E402
from replay_mathlibmpr_fixed_graph_ablation import (  # noqa: E402
    _append_record,
    _fetch_graph,
    _load_cache,
)
from replay_mathlibmpr_fixed_queries import (  # noqa: E402
    DEFAULT_BASELINE,
    DEFAULT_GRAPH,
    _catalog,
    _query_sha256,
    _read_jsonl,
    _sha256,
)


DEFAULT_OUTPUT = REPO_ROOT / "artifacts/mathlibmpr_fixed_query_proof_dep_276_20260805"
DEFAULT_PRIOR_CACHE = REPO_ROOT / (
    "artifacts/mathlibmpr_fixed_query_cutoff_replay_top100_20260803/"
    "query_results.jsonl"
)


def _selected_queries(per_problem: dict[str, dict[str, list[str]]]) -> list[str]:
    selected = [query for sets in per_problem.values() for query in sets["shared"][:4]]
    if len(selected) != 276 or len(set(selected)) != 276:
        raise ValueError("expected 276 unique queries: first four shared queries for each of 69 problems")
    return selected


async def main(args: argparse.Namespace) -> None:
    _queries, per_problem = _catalog(
        _read_jsonl(args.graph_records),
        _read_jsonl(args.baseline_records),
    )
    selected = _selected_queries(per_problem)
    args.output.mkdir(parents=True, exist_ok=True)
    cache_path = args.output / "query_results.jsonl"
    cache = _load_cache(cache_path)
    bootstrapped = 0
    if args.bootstrap_prior_system:
        prior = _load_cache(args.prior_cache)
        for query in selected:
            query_hash = _query_sha256(query)
            source_key = (args.bootstrap_prior_system, query_hash)
            target_key = (args.system, query_hash)
            if target_key in cache or source_key not in prior:
                continue
            record = dict(prior[source_key])
            record["system"] = args.system
            record["provenance"] = {
                "copied_from": str(args.prior_cache.resolve()),
                "original_system": args.bootstrap_prior_system,
            }
            _append_record(cache_path, record)
            cache[target_key] = record
            bootstrapped += 1
    pending = [
        query for query in selected
        if (args.system, _query_sha256(query)) not in cache
    ]
    if args.max_new_records:
        pending = pending[: args.max_new_records]

    client = StandardClient(args.url, timeout=args.timeout)
    health = await client.health()
    actual_profile = (health.get("graph") or {}).get("graph_edge_profile")
    if health.get("status") != "ok" or actual_profile != args.expected_profile:
        raise RuntimeError(
            f"retriever/profile mismatch: status={health.get('status')}, "
            f"expected={args.expected_profile}, actual={actual_profile}"
        )
    manifest = {
        "system": args.system,
        "selection": "first_four_shared_per_problem",
        "n_problems": 69,
        "queries_per_problem": 4,
        "selection_target": 276,
        "graph_records_sha256": _sha256(args.graph_records),
        "baseline_records_sha256": _sha256(args.baseline_records),
        "url": args.url,
        "health": health,
        "started_at_unix": time.time(),
        "cached_selected_before_run": sum(
            (args.system, _query_sha256(query)) in cache for query in selected
        ),
        "bootstrapped_from_prior_this_run": bootstrapped,
    }
    (args.output / f"run_manifest_{args.system}.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lock = asyncio.Lock()
    completed = 0

    async def worker(queue: asyncio.Queue[str]) -> None:
        nonlocal completed
        while True:
            try:
                query = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            record = await _fetch_graph(
                client,
                system=args.system,
                query=query,
                attempts=args.attempts,
            )
            async with lock:
                _append_record(cache_path, record)
                cache[(args.system, record["query_sha256"])] = record
                completed += 1
                selected_done = sum(
                    (args.system, _query_sha256(item)) in cache for item in selected
                )
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "system": args.system,
                            "completed_this_run": completed,
                            "selected_done": selected_done,
                            "selection_target": len(selected),
                            "elapsed_s": record["elapsed_s"],
                        }
                    ),
                    flush=True,
                )
            queue.task_done()

    queue: asyncio.Queue[str] = asyncio.Queue()
    for query in pending:
        queue.put_nowait(query)
    await asyncio.gather(*(worker(queue) for _ in range(args.concurrency)))
    selected_done = sum(
        (args.system, _query_sha256(query)) in cache for query in selected
    )
    progress = {
        "system": args.system,
        "selected_done": selected_done,
        "selection_target": len(selected),
        "complete": selected_done == len(selected),
    }
    (args.output / f"progress_{args.system}.json").write_text(
        json.dumps(progress, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"event": "run_complete", **progress}), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True)
    parser.add_argument("--expected-profile", required=True)
    parser.add_argument("--graph-records", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--baseline-records", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prior-cache", type=Path, default=DEFAULT_PRIOR_CACHE)
    parser.add_argument("--bootstrap-prior-system", default=None)
    parser.add_argument("--url", default="http://127.0.0.1:18003")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-new-records", type=int, default=0)
    args = parser.parse_args()
    if args.attempts < 1 or args.concurrency < 1 or args.max_new_records < 0:
        parser.error("attempts/concurrency must be positive and max-new-records nonnegative")
    return args


if __name__ == "__main__":
    asyncio.run(main(parse_args()))

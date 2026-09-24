#!/usr/bin/env python3
"""Fetch the preregistered 69-query co-premise pilot rankings."""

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
)


SYSTEM = "dep_rev03_loghub_theorem025_copremise005"
PROFILE = SYSTEM
DEFAULT_OUTPUT = REPO_ROOT / (
    "artifacts/mathlibmpr_fixed_query_reverse03_copremise005_20260805"
)


async def main(args: argparse.Namespace) -> None:
    system = args.system
    profile = args.expected_profile or system
    _queries, per_problem = _catalog(
        _read_jsonl(args.graph_records),
        _read_jsonl(args.baseline_records),
    )
    selected = [query_sets["shared"][0] for query_sets in per_problem.values()]
    if len(selected) != 69 or len(set(selected)) != 69:
        raise ValueError("expected 69 unique first-shared pilot queries")

    args.output.mkdir(parents=True, exist_ok=True)
    cache_path = args.output / "query_results.jsonl"
    cache = _load_cache(cache_path)
    pending = [q for q in selected if (system, _query_sha256(q)) not in cache]
    if args.max_new_records:
        pending = pending[: args.max_new_records]

    client = StandardClient(args.url, timeout=args.timeout)
    health = await client.health()
    actual = ((health.get("graph") or {}).get("graph_edge_profile"))
    if actual != profile:
        raise RuntimeError(f"server graph profile mismatch: expected {profile}, got {actual}")
    (args.output / "run_manifest.json").write_text(
        json.dumps(
            {
                "system": system,
                "selection": "first_shared_per_problem",
                "selection_target": len(selected),
                "url": args.url,
                "health": health,
                "started_at_unix": time.time(),
                "cached_selected_before_run": len(selected) - len(
                    [q for q in selected if (system, _query_sha256(q)) not in cache]
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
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
                system=system,
                query=query,
                attempts=args.attempts,
            )
            async with lock:
                _append_record(cache_path, record)
                cache[(system, record["query_sha256"])] = record
                completed += 1
                selected_done = sum(
                    (system, _query_sha256(q)) in cache for q in selected
                )
                print(
                    json.dumps(
                        {
                            "event": "progress",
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
    selected_done = sum((system, _query_sha256(q)) in cache for q in selected)
    progress = {
        "selected_done": selected_done,
        "selection_target": len(selected),
        "complete": selected_done == len(selected),
    }
    (args.output / "progress.json").write_text(
        json.dumps(progress, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"event": "run_complete", **progress}), flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-records", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--baseline-records", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--system", default=SYSTEM)
    parser.add_argument("--expected-profile", default=PROFILE)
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

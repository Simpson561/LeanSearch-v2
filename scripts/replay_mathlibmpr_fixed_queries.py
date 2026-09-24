#!/usr/bin/env python3
"""Replay frozen MathlibMPR reasoning queries as a crossed 2x2 experiment.

The source runs generated different final proof-plan queries.  This diagnostic
forms the per-problem union of those frozen queries and submits every exact
query to both standard and graph retrieval.  Scoring crosses query source
(baseline-run or graph-run) with retrieval system (baseline or graph), then
slices the same returned ranking at 30/50/100.  Consequently the comparison
separates query-generation trajectory from retriever ranking; it does not call
an LLM or regenerate a proof plan.

Every query/system result is fsync'ed as one JSONL record, so a long run is
safe to resume.  The compact cache stores declaration IDs and rank metadata,
not theorem text or signatures.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from leansearchv2 import StandardClient  # noqa: E402
from leansearchv2.eval.premise_metrics import aggregate, score_one  # noqa: E402


DEFAULT_GRAPH = REPO_ROOT / (
    "artifacts/mathlibmpr_sonnet5_reasoning_graph_rankfusion_budget2_"
    "thinking128k_full69_20260802/per_query.jsonl"
)
DEFAULT_BASELINE = REPO_ROOT / (
    "artifacts/mathlibmpr_sonnet5_reasoning_budget2_thinking128k_"
    "full69_20260801/per_query.jsonl"
)
DEFAULT_BENCHMARK = REPO_ROOT / "benchmark/MathlibMPR.json"
DEFAULT_OUTPUT = REPO_ROOT / (
    "artifacts/mathlibmpr_fixed_query_cutoff_replay_top100_20260803"
)
SYSTEMS = ("baseline", "graph")
CUTOFFS = (30, 50, 100)
SCORE_KS = (5, 10, 20, 30, 50, 100)
GRAPH_KWARGS: dict[str, Any] = {
    "retrieve_k": 200,
    "graph_augment": True,
    "graph_initial_top_n": 50,
    "graph_expand_m": 200,
    "graph_final_top_k": 100,
    "rank_fusion": "qwen_ppr_zscore",
    "return_metadata": True,
}
BASELINE_KWARGS: dict[str, Any] = {
    "retrieve_k": 200,
    "graph_augment": False,
    "return_metadata": False,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _query_sha256(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def _queries(record: dict[str, Any]) -> list[str]:
    values: list[str] = []
    values.extend(record.get("definition_queries", []))
    values.extend(record.get("highlevel_queries", []))
    for step in record.get("informal_steps", []):
        values.extend(step.get("queries", []))
    return list(dict.fromkeys(q.strip() for q in values if q and q.strip()))


def _catalog(
    graph_records: list[dict[str, Any]],
    baseline_records: list[dict[str, Any]],
) -> tuple[list[str], dict[str, dict[str, list[str]]]]:
    graph = {record["id"]: _queries(record) for record in graph_records}
    baseline = {record["id"]: _queries(record) for record in baseline_records}
    ids = [record["id"] for record in graph_records]
    if ids != [record["id"] for record in baseline_records]:
        raise ValueError("graph and baseline problem ID/order differ")
    per_problem: dict[str, dict[str, list[str]]] = {}
    all_queries: list[str] = []
    for problem_id in ids:
        shared = list(dict.fromkeys(graph[problem_id] + baseline[problem_id]))
        per_problem[problem_id] = {
            "shared": shared,
            "graph_own": graph[problem_id],
            "baseline_own": baseline[problem_id],
        }
        all_queries.extend(shared)
    unique = list(dict.fromkeys(all_queries))
    hashes = [_query_sha256(query) for query in unique]
    if len(hashes) != len(set(hashes)):
        raise ValueError("query SHA-256 collision")
    return unique, per_problem


def _doc_id(result: Any) -> str:
    return f"{'.'.join(result.result.module_name)}::{'.'.join(result.result.name)}"


def _metadata(result: Any) -> dict[str, Any]:
    extra = dict(result.model_extra or {})
    keep = {
        "combined_score",
        "fusion_score",
        "graph_rerank_score",
        "graph_score",
        "ppr_score_zscore_within_query",
        "rank_fusion",
        "seed_source",
    }
    return {key: extra[key] for key in sorted(keep & set(extra))}


def _load_cache(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not path.exists():
        return {}
    records = _read_jsonl(path)
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        key = (record["system"], record["query_sha256"])
        if key in cache:
            raise ValueError(f"duplicate cache key: {key}")
        if _query_sha256(record["query"]) != record["query_sha256"]:
            raise ValueError(f"query hash mismatch: {key}")
        cache[key] = record
    return cache


def _append_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


async def _fetch(
    client: StandardClient,
    *,
    system: str,
    query: str,
    attempts: int,
) -> dict[str, Any]:
    kwargs = GRAPH_KWARGS if system == "graph" else BASELINE_KWARGS
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        started = time.time()
        try:
            results = await client.search(query, top_k=100, rerank=True, **kwargs)
            if len(results) != 100:
                raise RuntimeError(f"expected 100 results, received {len(results)}")
            return {
                "system": system,
                "query_sha256": _query_sha256(query),
                "query": query,
                "elapsed_s": time.time() - started,
                "attempt": attempt,
                "ids": [_doc_id(result) for result in results],
                "distances": [float(result.distance) for result in results],
                "metadata": [_metadata(result) for result in results]
                if system == "graph"
                else [],
            }
        except BaseException as exc:  # retry and persist only successful rows
            last_error = exc
            if attempt < attempts:
                await asyncio.sleep(min(2**attempt, 10))
    assert last_error is not None
    raise RuntimeError(
        f"{system} replay failed after {attempts} attempts for {_query_sha256(query)}"
    ) from last_error


def _rank(query_ids: Iterable[list[str]], cutoff: int) -> list[str]:
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    serial = 0
    for ids in query_ids:
        for rank, doc_id in enumerate(ids[:cutoff]):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / math.log2(rank + 2)
            if doc_id not in first_seen:
                first_seen[doc_id] = serial
                serial += 1
    return sorted(scores, key=lambda doc_id: (-scores[doc_id], first_seen[doc_id]))[:100]


def _summarize(
    *,
    cache: dict[tuple[str, str], dict[str, Any]],
    per_problem: dict[str, dict[str, list[str]]],
    benchmark: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    modes = {
        "shared": {"baseline": "shared", "graph": "shared"},
        "baseline_queries": {"baseline": "baseline_own", "graph": "baseline_own"},
        "graph_queries": {"baseline": "graph_own", "graph": "graph_own"},
        "own_queries": {"baseline": "baseline_own", "graph": "graph_own"},
    }
    output: dict[str, Any] = {}
    for mode, system_query_keys in modes.items():
        output[mode] = {}
        for system, query_key in system_query_keys.items():
            output[mode][system] = {}
            for cutoff in CUTOFFS:
                scored = []
                per_rows = []
                for problem_id, query_sets in per_problem.items():
                    queries = query_sets[query_key]
                    ranked = _rank(
                        (
                            cache[(system, _query_sha256(query))]["ids"]
                            for query in queries
                        ),
                        cutoff,
                    )
                    scores = score_one(
                        ranked,
                        benchmark[problem_id]["premise_group"],
                        ks=list(SCORE_KS),
                    )
                    scored.append(scores)
                    per_rows.append(
                        {
                            "id": problem_id,
                            "query_count": len(queries),
                            "retrieved": ranked,
                            "scores": {
                                str(k): {
                                    "recall_group": scores["recall_group"][k],
                                    "covered": scores["covered"][k],
                                }
                                for k in SCORE_KS
                            },
                        }
                    )
                metrics = aggregate(scored, ks=list(SCORE_KS))
                output[mode][system][str(cutoff)] = {
                    "metrics_percent": {
                        metric: {str(k): value for k, value in values.items()}
                        for metric, values in metrics.items()
                    },
                    "per_problem": per_rows,
                }
    return output


async def _main(args: argparse.Namespace) -> None:
    graph_records = _read_jsonl(args.graph_records)
    baseline_records = _read_jsonl(args.baseline_records)
    if len(graph_records) != 69 or len(baseline_records) != 69:
        raise ValueError("expected 69 source records per system")
    queries, per_problem = _catalog(graph_records, baseline_records)
    benchmark_rows = json.loads(args.benchmark.read_text(encoding="utf-8"))
    benchmark = {row["id"]: row for row in benchmark_rows}
    missing = set(per_problem) - set(benchmark)
    if missing:
        raise ValueError(f"benchmark is missing IDs: {sorted(missing)}")

    args.output.mkdir(parents=True, exist_ok=True)
    cache_path = args.output / "query_results.jsonl"
    cache = _load_cache(cache_path)
    client = StandardClient(args.url, timeout=args.timeout)
    health = await client.health()
    if health.get("status") != "ok":
        raise RuntimeError(f"retriever health is not ok: {health}")

    manifest = {
        "scope": "fixed_top100_ranking_sliced_at_30_50_100",
        "design": "crossed_2x2_query_source_by_retrieval_system",
        "query_policy": "per-problem union of final top-level queries from both source runs; each exact query is fetched once from each retriever",
        "crossed_cells": [
            {"query_source": "baseline", "retrieval_system": "baseline"},
            {"query_source": "baseline", "retrieval_system": "graph"},
            {"query_source": "graph", "retrieval_system": "baseline"},
            {"query_source": "graph", "retrieval_system": "graph"},
        ],
        "scoring_modes": [
            "shared",
            "baseline_queries",
            "graph_queries",
            "own_queries",
        ],
        "n_problems": len(per_problem),
        "n_unique_queries": len(queries),
        "target_cache_records": len(queries) * len(SYSTEMS),
        "systems": list(SYSTEMS),
        "cutoffs": list(CUTOFFS),
        "score_ks": list(SCORE_KS),
        "baseline_request_kwargs": BASELINE_KWARGS,
        "graph_request_kwargs": GRAPH_KWARGS,
        "source": {
            "graph_records": str(args.graph_records.resolve()),
            "graph_sha256": _sha256(args.graph_records),
            "baseline_records": str(args.baseline_records.resolve()),
            "baseline_sha256": _sha256(args.baseline_records),
            "benchmark": str(args.benchmark.resolve()),
            "benchmark_sha256": _sha256(args.benchmark),
        },
        "retriever_url": args.url,
        "retriever_health": health,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    completed_this_run = 0
    for query_index, query in enumerate(queries):
        for system in SYSTEMS:
            key = (system, _query_sha256(query))
            if key in cache:
                continue
            record = await _fetch(
                client,
                system=system,
                query=query,
                attempts=args.attempts,
            )
            _append_record(cache_path, record)
            cache[key] = record
            completed_this_run += 1
            print(
                json.dumps(
                    {
                        "event": "progress",
                        "completed": len(cache),
                        "target": len(queries) * len(SYSTEMS),
                        "query_index": query_index,
                        "system": system,
                        "elapsed_s": record["elapsed_s"],
                    }
                ),
                flush=True,
            )
            if args.max_new_records and completed_this_run >= args.max_new_records:
                return

    target = len(queries) * len(SYSTEMS)
    if len(cache) != target:
        raise RuntimeError(f"cache is incomplete: {len(cache)}/{target}")
    summary = {
        "complete": True,
        "cache_records": len(cache),
        "target_cache_records": target,
        "mean_elapsed_s": sum(row["elapsed_s"] for row in cache.values()) / len(cache),
        "results": _summarize(
            cache=cache,
            per_problem=per_problem,
            benchmark=benchmark,
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"event": "complete", "summary": str(args.output / "summary.json")}))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-records", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--baseline-records", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--url", default="http://127.0.0.1:18003")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument(
        "--max-new-records",
        type=int,
        default=0,
        help="Stop after this many newly fetched rows (0 runs to completion).",
    )
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error("--attempts must be positive")
    if args.max_new_records < 0:
        parser.error("--max-new-records must be nonnegative")
    return args


if __name__ == "__main__":
    asyncio.run(_main(_parse_args()))

#!/usr/bin/env python3
"""Replay frozen MathlibMPR queries for a paired graph-artifact ablation.

The query strings and gold premise groups are inherited from the earlier
MathlibMPR fixed-query protocol.  Each invocation fetches exactly one active
graph system, allowing the dep-only and reverse-edge artifacts to be served in
separate processes on the same GPUs.  Existing dep-only graph rows can be
bootstrapped byte-for-byte from the prior crossed replay.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from leansearchv2 import StandardClient  # noqa: E402
from leansearchv2.eval.premise_metrics import aggregate, score_one  # noqa: E402
from replay_mathlibmpr_fixed_queries import (  # noqa: E402
    CUTOFFS,
    DEFAULT_BASELINE,
    DEFAULT_BENCHMARK,
    DEFAULT_GRAPH,
    GRAPH_KWARGS,
    SCORE_KS,
    _catalog,
    _doc_id,
    _metadata,
    _query_sha256,
    _rank,
    _read_jsonl,
    _sha256,
)


SYSTEMS = ("dep_only", "dep_rev03_loghub_theorem025")
DEFAULT_PRIOR_CACHE = REPO_ROOT / (
    "artifacts/mathlibmpr_fixed_query_cutoff_replay_top100_20260803/"
    "query_results.jsonl"
)
DEFAULT_OUTPUT = REPO_ROOT / (
    "artifacts/mathlibmpr_fixed_query_reverse03_loghub_theorem025_20260805"
)


def _append_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _load_cache(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not path.exists():
        return {}
    cache: dict[tuple[str, str], dict[str, Any]] = {}
    for record in _read_jsonl(path):
        key = (record["system"], record["query_sha256"])
        if key in cache:
            raise ValueError(f"duplicate cache key: {key}")
        if _query_sha256(record["query"]) != record["query_sha256"]:
            raise ValueError(f"query hash mismatch: {key}")
        cache[key] = record
    return cache


def _bootstrap_dep_only(
    *,
    prior_cache_path: Path,
    output_cache_path: Path,
    cache: dict[tuple[str, str], dict[str, Any]],
    allowed_hashes: set[str],
) -> int:
    if not prior_cache_path.exists():
        return 0
    copied = 0
    for prior in _read_jsonl(prior_cache_path):
        if prior.get("system") != "graph" or prior.get("query_sha256") not in allowed_hashes:
            continue
        record = dict(prior)
        record["system"] = "dep_only"
        record["provenance"] = {
            "copied_from": str(prior_cache_path.resolve()),
            "original_system": "graph",
        }
        key = (record["system"], record["query_sha256"])
        if key in cache:
            continue
        _append_record(output_cache_path, record)
        cache[key] = record
        copied += 1
    return copied


async def _fetch_graph(
    client: StandardClient,
    *,
    system: str,
    query: str,
    attempts: int,
) -> dict[str, Any]:
    last_error: BaseException | None = None
    for attempt in range(1, attempts + 1):
        started = time.time()
        try:
            results = await client.search(
                query,
                top_k=100,
                rerank=True,
                **GRAPH_KWARGS,
            )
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
                "metadata": [_metadata(result) for result in results],
            }
        except BaseException as exc:
            last_error = exc
            if attempt < attempts:
                await asyncio.sleep(min(2**attempt, 10))
    assert last_error is not None
    raise RuntimeError(
        f"{system} replay failed after {attempts} attempts for {_query_sha256(query)}"
    ) from last_error


def _bootstrap_ci(values: list[float], *, seed: int, resamples: int) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = [
        statistics.fmean(values[rng.randrange(len(values))] for _ in values)
        for _ in range(resamples)
    ]
    means.sort()
    lo = means[int(0.025 * (resamples - 1))]
    hi = means[int(0.975 * (resamples - 1))]
    return [100.0 * lo, 100.0 * hi]


def _summarize(
    *,
    cache: dict[tuple[str, str], dict[str, Any]],
    per_problem: dict[str, dict[str, list[str]]],
    benchmark: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    query_modes = {
        "shared": "shared",
        "baseline_queries": "baseline_own",
        "graph_queries": "graph_own",
    }
    output: dict[str, Any] = {}
    for mode, query_key in query_modes.items():
        output[mode] = {}
        per_system_scores: dict[str, dict[int, list[dict[str, Any]]]] = {
            system: {} for system in SYSTEMS
        }
        for system in SYSTEMS:
            output[mode][system] = {}
            for cutoff in CUTOFFS:
                rows: list[dict[str, Any]] = []
                scored: list[dict[str, Any]] = []
                for problem_id, query_sets in per_problem.items():
                    ranked = _rank(
                        (
                            cache[(system, _query_sha256(query))]["ids"]
                            for query in query_sets[query_key]
                        ),
                        cutoff,
                    )
                    score = score_one(
                        ranked,
                        benchmark[problem_id]["premise_group"],
                        ks=list(SCORE_KS),
                    )
                    scored.append(score)
                    rows.append(
                        {
                            "id": problem_id,
                            "query_count": len(query_sets[query_key]),
                            "retrieved": ranked,
                            "scores": {
                                str(k): {
                                    "recall_group": score["recall_group"][k],
                                    "covered": score["covered"][k],
                                }
                                for k in SCORE_KS
                            },
                        }
                    )
                per_system_scores[system][cutoff] = scored
                metrics = aggregate(scored, ks=list(SCORE_KS))
                output[mode][system][str(cutoff)] = {
                    "metrics_percent": {
                        metric: {str(k): value for k, value in values.items()}
                        for metric, values in metrics.items()
                    },
                    "per_problem": rows,
                }

        output[mode]["paired_delta_variant_minus_dep_only"] = {}
        for cutoff in CUTOFFS:
            output[mode]["paired_delta_variant_minus_dep_only"][str(cutoff)] = {}
            before = per_system_scores["dep_only"][cutoff]
            after = per_system_scores["dep_rev03_loghub_theorem025"][cutoff]
            for metric in ("recall_group", "covered"):
                output[mode]["paired_delta_variant_minus_dep_only"][str(cutoff)][metric] = {}
                for k in SCORE_KS:
                    deltas = [
                        float(a[metric][k]) - float(b[metric][k])
                        for a, b in zip(after, before, strict=True)
                    ]
                    output[mode]["paired_delta_variant_minus_dep_only"][str(cutoff)][metric][str(k)] = {
                        "mean_percentage_points": 100.0 * statistics.fmean(deltas),
                        "bootstrap_95_ci_percentage_points": _bootstrap_ci(
                            deltas,
                            seed=20260805 + cutoff * 100 + k,
                            resamples=10000,
                        ),
                        "improved_problem_count": sum(value > 0 for value in deltas),
                        "degraded_problem_count": sum(value < 0 for value in deltas),
                        "tied_problem_count": sum(value == 0 for value in deltas),
                    }
    return output


def _write_table(summary: dict[str, Any], path: Path) -> None:
    lines = [
        "# MathlibMPR fixed-query reverse-dependency ablation",
        "",
        "Primary mode: per-problem union of all frozen queries (`shared`).",
        "",
        "| System | c | Metric | " + " | ".join(f"k={k}" for k in SCORE_KS) + " |",
        "|---|---:|---|" + "---:|" * len(SCORE_KS),
    ]
    shared = summary["results"]["shared"]
    for system in SYSTEMS:
        for cutoff in CUTOFFS:
            metrics = shared[system][str(cutoff)]["metrics_percent"]
            for metric, label in (("recall_group", "Recall"), ("covered", "Covered")):
                values = " | ".join(f"{metrics[metric][str(k)]:.2f}" for k in SCORE_KS)
                lines.append(f"| {system} | {cutoff} | {label} | {values} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def _main(args: argparse.Namespace) -> None:
    graph_records = _read_jsonl(args.graph_records)
    baseline_records = _read_jsonl(args.baseline_records)
    queries, per_problem = _catalog(graph_records, baseline_records)
    if len(per_problem) != 69 or len(queries) != 2580:
        raise ValueError(
            f"frozen catalog mismatch: {len(per_problem)} problems, {len(queries)} queries"
        )
    benchmark_rows = json.loads(args.benchmark.read_text(encoding="utf-8"))
    benchmark = {row["id"]: row for row in benchmark_rows}

    args.output.mkdir(parents=True, exist_ok=True)
    cache_path = args.output / "query_results.jsonl"
    cache = _load_cache(cache_path)
    copied = _bootstrap_dep_only(
        prior_cache_path=args.prior_cache,
        output_cache_path=cache_path,
        cache=cache,
        allowed_hashes={_query_sha256(query) for query in queries},
    )

    preregistration = {
        "design": "paired fixed-query graph-artifact ablation",
        "primary_query_mode": "shared",
        "systems": list(SYSTEMS),
        "n_problems": len(per_problem),
        "n_unique_queries": len(queries),
        "cutoffs": list(CUTOFFS),
        "score_ks": list(SCORE_KS),
        "retrieval_request_kwargs": GRAPH_KWARGS,
        "frozen_variant": {
            "dep_weight": 1.0,
            "reverse_dependency_weight": 0.3,
            "reverse_dependency_hub_penalty": "1/log2(reference_frequency+1)",
            "reverse_dependency_theorem_like_weight": 1.0,
            "reverse_dependency_non_theorem_weight": 0.25,
            "same_module_weight": 0.0,
            "semantic_knn_weight": 0.0,
            "co_premise_weight": 0.0,
            "ppr_zscore_fusion_weight": 0.005,
        },
        "source": {
            "graph_records": str(args.graph_records.resolve()),
            "graph_sha256": _sha256(args.graph_records),
            "baseline_records": str(args.baseline_records.resolve()),
            "baseline_sha256": _sha256(args.baseline_records),
            "benchmark": str(args.benchmark.resolve()),
            "benchmark_sha256": _sha256(args.benchmark),
            "prior_dep_only_cache": str(args.prior_cache.resolve()),
            "prior_dep_only_cache_sha256_at_start": (
                _sha256(args.prior_cache) if args.prior_cache.exists() else None
            ),
        },
        "bootstrap_dep_only_rows_copied_this_run": copied,
    }
    prereg_path = args.output / "preregistered_protocol.json"
    if not prereg_path.exists():
        prereg_path.write_text(
            json.dumps(preregistration, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    client = StandardClient(args.url, timeout=args.timeout)
    health = await client.health()
    if health.get("status") != "ok":
        raise RuntimeError(f"retriever health is not ok: {health}")
    expected_profile = (
        "dep_only" if args.active_system == "dep_only" else "dep_rev03_loghub_theorem025"
    )
    actual_profile = ((health.get("graph") or {}).get("graph_edge_profile"))
    if actual_profile != expected_profile:
        raise RuntimeError(
            f"server graph profile mismatch: expected {expected_profile}, got {actual_profile}"
        )
    run_manifest = {
        "active_system": args.active_system,
        "query_selection": args.query_selection,
        "url": args.url,
        "health": health,
        "started_at_unix": time.time(),
        "cache_records_before_fetch": len(cache),
    }
    (args.output / f"run_manifest_{args.active_system}.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    active_queries = queries
    if args.query_selection == "first_shared_per_problem":
        active_queries = [
            query_sets["shared"][0]
            for query_sets in per_problem.values()
        ]
        if len(active_queries) != 69 or len(set(active_queries)) != 69:
            raise ValueError("expected 69 unique first-shared pilot queries")
    pending = [
        query for query in active_queries
        if (args.active_system, _query_sha256(query)) not in cache
    ]
    if args.max_new_records:
        pending = pending[: args.max_new_records]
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
                system=args.active_system,
                query=query,
                attempts=args.attempts,
            )
            async with lock:
                _append_record(cache_path, record)
                cache[(record["system"], record["query_sha256"])] = record
                completed += 1
                print(
                    json.dumps(
                        {
                            "event": "progress",
                            "system": args.active_system,
                            "completed_this_run": completed,
                            "pending_at_start": len(pending),
                            "system_total": sum(
                                key[0] == args.active_system for key in cache
                            ),
                            "selection_target": len(active_queries),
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

    counts = {system: sum(key[0] == system for key in cache) for system in SYSTEMS}
    progress = {
        "counts": counts,
        "target_per_system": len(queries),
        "complete": all(count == len(queries) for count in counts.values()),
    }
    (args.output / "progress.json").write_text(
        json.dumps(progress, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not progress["complete"]:
        print(json.dumps({"event": "active_system_complete", **progress}), flush=True)
        return

    summary = {
        "complete": True,
        "counts": counts,
        "results": _summarize(
            cache=cache,
            per_problem=per_problem,
            benchmark=benchmark,
        ),
    }
    summary_path = args.output / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _write_table(summary, args.output / "score_table.md")
    print(json.dumps({"event": "complete", "summary": str(summary_path)}), flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--active-system", choices=SYSTEMS, required=True)
    parser.add_argument("--graph-records", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--baseline-records", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--prior-cache", type=Path, default=DEFAULT_PRIOR_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--url", default="http://127.0.0.1:18003")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--max-new-records", type=int, default=0)
    parser.add_argument(
        "--query-selection",
        choices=("all", "first_shared_per_problem"),
        default="all",
    )
    args = parser.parse_args()
    if args.attempts < 1 or args.concurrency < 1 or args.max_new_records < 0:
        parser.error("attempts/concurrency must be positive and max-new-records nonnegative")
    return args


if __name__ == "__main__":
    asyncio.run(_main(_parse_args()))

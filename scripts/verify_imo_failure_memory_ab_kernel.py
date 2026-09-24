#!/usr/bin/env python3
"""Independently recompile every successful proof from IMO A/A2."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from leansearchv2.imo_eval.benchmark import load_imo_leanproofbench
from leansearchv2.minif2f_eval.compiler import SubprocessLeanCompiler


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _successful_event_proof(record: dict[str, Any]) -> str | None:
    pending: list[str | None] = []
    for event in record.get("events") or []:
        if not isinstance(event, dict):
            continue
        if event.get("type") == "model":
            for call in event.get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name") != "compile_lean":
                    continue
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                pending.append(
                    arguments.get("proof") if isinstance(arguments, dict) else None
                )
        elif event.get("type") == "failure_memory_action_blocked":
            if pending:
                pending.pop(0)
        elif event.get("type") == "compiler":
            proof = pending.pop(0) if pending else None
            if (event.get("result") or {}).get("success") is True:
                return proof if isinstance(proof, str) else None
    return None


async def _run(args: argparse.Namespace) -> None:
    arm_dirs = {
        args.a_label: Path(args.a_dir).resolve(),
        args.a2_label: Path(args.a2_dir).resolve(),
    }
    snapshots = {
        arm: yaml.safe_load(
            (directory / "config.snapshot.yaml").read_text(encoding="utf-8")
        )
        for arm, directory in arm_dirs.items()
    }
    dataset_paths = {
        Path(snapshot["dataset"]["path"]).resolve()
        for snapshot in snapshots.values()
    }
    if len(dataset_paths) != 1:
        raise ValueError("A/A2 dataset paths differ")
    dataset_path = next(iter(dataset_paths))
    problems = load_imo_leanproofbench(dataset_path, subset=args.subset)
    problem_map = {problem.problem_id: problem for problem in problems}
    compiler_configs = [
        snapshot["protocol"]["compiler"] for snapshot in snapshots.values()
    ]
    if compiler_configs[0] != compiler_configs[1]:
        raise ValueError("A/A2 compiler configs differ")
    config = compiler_configs[0]
    compiler = SubprocessLeanCompiler(
        config["project_dir"],
        lake_path=config.get("lake_path", "lake"),
        memory_hard_limit_mb=config.get("memory_hard_limit_mb"),
        max_output_bytes=int(config.get("max_output_bytes", 4 * 1024 * 1024)),
        use_os_sandbox=bool(config.get("use_os_sandbox", False)),
    )
    compiler.preflight()
    tasks: list[tuple[str, str, str]] = []
    extraction_checks: list[dict[str, Any]] = []
    for arm, directory in arm_dirs.items():
        for record in _read_jsonl(directory / "per_problem.jsonl"):
            if record.get("success") is not True:
                continue
            event_proof = _successful_event_proof(record)
            final_proof = record.get("final_proof")
            extraction_ok = isinstance(event_proof, str) and event_proof == final_proof
            extraction_checks.append(
                {
                    "arm": arm,
                    "problem_id": record.get("problem_id"),
                    "success_event_proof_matches_final": extraction_ok,
                }
            )
            if extraction_ok:
                tasks.append((arm, str(record["problem_id"]), event_proof))

    semaphore = asyncio.Semaphore(args.parallelism)
    cache: dict[tuple[str, str], Any] = {}
    cache_lock = asyncio.Lock()

    async def verify(item: tuple[str, str, str]) -> dict[str, Any]:
        arm, problem_id, proof = item
        key = (problem_id, proof)
        async with semaphore:
            async with cache_lock:
                cached_result = cache.get(key)
            if cached_result is None:
                result = await compiler.compile(
                    problem_map[problem_id], proof, timeout_s=args.timeout_s
                )
                async with cache_lock:
                    cache[key] = result
                reused = False
            else:
                result = cached_result
                reused = True
        return {
            "arm": arm,
            "problem_id": problem_id,
            "proof_sha256": hashlib.sha256(proof.encode("utf-8")).hexdigest(),
            "reused_identical_recheck": reused,
            "success": result.success,
            "complete": result.complete,
            "has_sorry": result.has_sorry,
            "rejected": result.rejected,
            "failure_kind": result.failure_kind,
            "error": result.error,
            "elapsed_s": result.elapsed_s,
        }

    results = await asyncio.gather(*(verify(item) for item in tasks))
    checks = {
        "all_success_records_have_matching_success_event_proof": all(
            row["success_event_proof_matches_final"] for row in extraction_checks
        ),
        "all_rechecks_successful": all(row["success"] is True for row in results),
        "all_rechecks_complete": all(row["complete"] is True for row in results),
        "no_recheck_has_sorry": all(row["has_sorry"] is False for row in results),
        "no_recheck_rejected": all(row["rejected"] is False for row in results),
        "all_rechecks_failure_kind_none": all(
            row["failure_kind"] == "none" for row in results
        ),
        "selected_subset_only": len(problem_map) == 30
        and all(
            value.startswith(f"PB-{args.subset.capitalize()}-")
            for value in problem_map
        ),
    }
    payload = {
        "schema_version": 1,
        "status": "PASS" if all(checks.values()) else "FAIL",
        "dataset": str(dataset_path),
        "subset": args.subset,
        "success_records": len(extraction_checks),
        "rechecks_executed": len(results),
        "unique_problem_proof_pairs": len(cache),
        "checks": checks,
        "extraction_checks": extraction_checks,
        "results": sorted(results, key=lambda row: (row["arm"], row["problem_id"])),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": payload["status"],
                "success_records": payload["success_records"],
                "unique_rechecks": payload["unique_problem_proof_pairs"],
                "checks": checks,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-dir", required=True)
    parser.add_argument("--a2-dir", required=True)
    parser.add_argument("--a-label", default="A_free")
    parser.add_argument("--a2-label", default="A2_failure_memory")
    parser.add_argument("--output", required=True)
    parser.add_argument("--subset", choices=("basic", "advanced"), default="basic")
    parser.add_argument("--parallelism", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=600.0)
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()

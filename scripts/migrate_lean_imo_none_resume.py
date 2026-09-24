#!/usr/bin/env python3
"""Replay 16K-truncated LEAN-IMO attempts, then seed a None-cap resume.

The source artifact remains immutable.  Every source trajectory containing a
model event with ``finish_reason == "length"`` is rerun with the target frozen
protocol and its original problem/system/sample/seed identity.  All other
source records are reused.  Once every replay is complete, the two sets are
merged into the target full-stage trajectory store so normal ``run-full`` can
continue the configured pass@k stage and problem subset.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import leansearchv2.minif2f_eval.runner as common_runner
from leansearchv2.lean_imo_eval.benchmark import load_lean_imo_basic
from leansearchv2.lean_imo_eval.fingerprint import current_execution_fingerprint
from leansearchv2.minif2f_eval.artifacts import AtomicArtifactStore, TrajectoryStore
from leansearchv2.minif2f_eval.trajectory import sample_seed
from reproduce_lean_imo_basic_qwen_tool_eval import FULL_STAGE
from reproduce_minif2f_qwen_tool_eval import _LocalAttemptAdapter


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _logical_key(record: Mapping[str, Any]) -> tuple[str, str, int]:
    return (
        str(record["problem_id"]),
        str(record["system"]),
        int(record["sample_index"]),
    )


def _was_length_truncated(record: Mapping[str, Any]) -> bool:
    return any(
        event.get("type") == "model" and event.get("finish_reason") == "length"
        for event in record.get("events", [])
    )


SOURCE_STAGE_NAME = "basic_pass128"


def _normalize_for_target(
    record: Mapping[str, Any], *, target_hash: str
) -> dict[str, Any]:
    """Retag a reused source record with the target stage identity."""

    normalized = dict(record)
    normalized["stage"] = FULL_STAGE.name
    normalized["split"] = FULL_STAGE.split
    normalized["config_hash"] = target_hash
    return normalized


def _trajectory_path(
    root: Path, config_hash: str, stage_name: str = FULL_STAGE.name
) -> Path:
    return root / "stages" / stage_name / config_hash / "trajectories.jsonl"


async def _replay(
    *,
    dataset_root: Path,
    source_records: list[dict[str, Any]],
    target_root: Path,
    target_hash: str,
    protocol: Any,
    concurrency: int,
) -> list[dict[str, Any]]:
    affected = [record for record in source_records if _was_length_truncated(record)]
    replay_path = (
        target_root
        / "migration"
        / "truncated_replays"
        / target_hash
        / "trajectories.jsonl"
    )
    replay_store = TrajectoryStore(replay_path, target_hash)
    existing = {_logical_key(record): record for record in replay_store.records}
    problems = {
        problem.problem_id: problem
        for problem in load_lean_imo_basic(dataset_root, "test")
    }
    pending = [
        record
        for record in affected
        if existing.get(_logical_key(record), {}).get("status") != "complete"
    ]
    adapter = _LocalAttemptAdapter(protocol, FULL_STAGE.name)
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    for record in pending:
        queue.put_nowait(record)
    worker_count = min(concurrency, max(1, len(pending)))
    for _ in range(worker_count):
        queue.put_nowait(None)

    async def worker() -> None:
        while True:
            source = await queue.get()
            try:
                if source is None:
                    return
                problem_id, system, sample_index = _logical_key(source)
                expected_seed = sample_seed(
                    protocol.base_seed, problem_id, sample_index
                )
                if int(source["seed"]) != expected_seed:
                    raise ValueError(
                        f"source seed mismatch for {problem_id}/{system}/{sample_index}"
                    )
                record = await adapter(
                    problems[problem_id], system, sample_index, expected_seed
                )
                replay_store.append(replace(record, config_hash=target_hash))
                print(
                    json.dumps(
                        {
                            "event": "replay_complete",
                            "problem_id": problem_id,
                            "system": system,
                            "sample_index": sample_index,
                            "status": record.status,
                            "success": record.success,
                            "timed_out": record.timed_out,
                            "elapsed_s": record.elapsed_s,
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
            finally:
                queue.task_done()

    workers = [asyncio.create_task(worker()) for _ in range(worker_count)]
    try:
        await asyncio.gather(*workers)
    except BaseException:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        raise
    finally:
        await adapter.model.aclose()

    replayed = replay_store.records
    replayed_by_key = {_logical_key(record): record for record in replayed}
    missing = [
        _logical_key(record)
        for record in affected
        if replayed_by_key.get(_logical_key(record), {}).get("status") != "complete"
    ]
    if missing:
        raise RuntimeError(
            f"{len(missing)} truncated replays remain incomplete; rerun migration"
        )
    return replayed


def _merge(
    *,
    source_records: list[dict[str, Any]],
    replayed: list[dict[str, Any]],
    target_root: Path,
    target_hash: str,
) -> dict[str, Any]:
    replayed_by_key = {_logical_key(record): record for record in replayed}
    merged: list[dict[str, Any]] = []
    stopped_groups: set[tuple[str, str]] = set()
    reused = 0
    replaced_count = 0
    dropped_after_new_success = 0
    for source in source_records:
        key = _logical_key(source)
        group = key[:2]
        if group in stopped_groups:
            dropped_after_new_success += 1
            continue
        if _was_length_truncated(source):
            chosen = replayed_by_key[key]
            replaced_count += 1
        else:
            chosen = source
            reused += 1
        normalized = _normalize_for_target(chosen, target_hash=target_hash)
        merged.append(normalized)
        if normalized.get("status") == "complete" and normalized.get("success"):
            stopped_groups.add(group)

    by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for record in merged:
        by_group.setdefault(_logical_key(record)[:2], []).append(record)
    for group, records in by_group.items():
        indices = sorted(int(record["sample_index"]) for record in records)
        if indices != list(range(len(indices))):
            raise ValueError(f"merged group is noncontiguous for {group}: {indices}")
        successes = [
            int(record["sample_index"])
            for record in records
            if record.get("status") == "complete" and record.get("success")
        ]
        if successes and max(indices) != min(successes):
            raise ValueError(f"merged group has records after success for {group}")

    target_path = _trajectory_path(target_root, target_hash)
    target_store = TrajectoryStore(target_path, target_hash)
    expected_keys = {_logical_key(record) for record in merged}
    existing_keys = {_logical_key(record) for record in target_store.records}
    extras = existing_keys - expected_keys
    if extras:
        raise ValueError(f"target full store already contains {len(extras)} extra keys")
    for record in merged:
        target_store.append(record)
    final_records = target_store.records
    if len(final_records) != len(merged):
        raise ValueError("target full store does not match the merged seed set")
    return {
        "source_record_count": len(source_records),
        "source_truncated_record_count": sum(
            _was_length_truncated(record) for record in source_records
        ),
        "replayed_record_count": replaced_count,
        "reused_untruncated_record_count": reused,
        "dropped_source_records_after_new_success": dropped_after_new_success,
        "merged_record_count": len(merged),
        "target_trajectory_path": str(target_path),
        "target_trajectory_sha256": _sha256(target_path),
    }


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    source_root = args.source_artifact_root.resolve()
    target_root = args.target_artifact_root.resolve()
    source_frozen = json.loads((source_root / "frozen_test_config.json").read_text())
    source_hash = str(source_frozen["frozen_config_hash"])
    source_path = _trajectory_path(source_root, source_hash, SOURCE_STAGE_NAME)
    source_records_all = TrajectoryStore(source_path, source_hash).records
    target_problems = load_lean_imo_basic(args.dataset_root, "test")
    if FULL_STAGE.problem_count is not None:
        target_problems = target_problems[: FULL_STAGE.problem_count]
    target_problem_ids = {problem.problem_id for problem in target_problems}
    source_records = [
        record
        for record in source_records_all
        if record["problem_id"] in target_problem_ids
        and int(record["sample_index"]) < FULL_STAGE.samples_per_problem
    ]
    protocol, target_frozen = common_runner.load_frozen_test_config(
        args.target_frozen_config
    )
    target_hash = str(target_frozen["frozen_config_hash"])
    if protocol.max_tokens is not None:
        raise ValueError("target protocol max_tokens must be null")
    if protocol.execution_fingerprint != current_execution_fingerprint():
        raise ValueError("target evaluator fingerprint differs from current source")
    if source_frozen["dataset"] != target_frozen["dataset"]:
        raise ValueError("source and target benchmark identities differ")
    if source_frozen["protocol"]["base_seed"] != protocol.base_seed:
        raise ValueError("source and target base seeds differ")

    affected = [record for record in source_records if _was_length_truncated(record)]
    AtomicArtifactStore(target_root).write_json(
        "migration_plan.json",
        {
            "schema_version": 1,
            "status": "REPLAYING_TRUNCATED_SOURCE_TRAJECTORIES",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_artifact_root": str(source_root),
            "source_frozen_config_hash": source_hash,
            "source_trajectory_path": str(source_path),
            "source_trajectory_sha256": _sha256(source_path),
            "source_snapshot_record_count": len(source_records_all),
            "source_records_selected_for_target_k": len(source_records),
            "source_records_excluded_outside_target_scope": len(source_records_all)
            - len(source_records),
            "target_problem_count": len(target_problems),
            "target_problem_ids": [problem.problem_id for problem in target_problems],
            "target_samples_per_problem": FULL_STAGE.samples_per_problem,
            "truncated_record_count": len(affected),
            "reused_record_count_before_new_early_stops": len(source_records)
            - len(affected),
            "target_frozen_config_hash": target_hash,
            "target_max_tokens": None,
            "replay_keys": [
                {
                    "problem_id": key[0],
                    "system": key[1],
                    "sample_index": key[2],
                }
                for key in map(_logical_key, affected)
            ],
        },
    )
    replayed = await _replay(
        dataset_root=args.dataset_root,
        source_records=source_records,
        target_root=target_root,
        target_hash=target_hash,
        protocol=protocol,
        concurrency=args.max_concurrency,
    )
    merged = _merge(
        source_records=source_records,
        replayed=replayed,
        target_root=target_root,
        target_hash=target_hash,
    )
    report = {
        "schema_version": 1,
        "status": "PASSED_READY_TO_RESUME_FULL",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "source_frozen_config_hash": source_hash,
        "target_frozen_config_hash": target_hash,
        **merged,
    }
    AtomicArtifactStore(target_root).write_json("migration_report.json", report)
    return report


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--source-artifact-root", type=Path, required=True)
    parser.add_argument("--target-artifact-root", type=Path, required=True)
    parser.add_argument("--target-frozen-config", type=Path, required=True)
    parser.add_argument("--max-concurrency", type=int, default=16)
    return parser


def main() -> int:
    args = _parser().parse_args()
    if args.max_concurrency < 1:
        raise ValueError("max-concurrency must be positive")
    print(json.dumps(asyncio.run(_run(args)), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

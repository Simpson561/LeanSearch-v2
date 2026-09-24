#!/usr/bin/env python3
"""Prepare and seed a LEAN-IMO refreeze after deadline-only runtime fixes."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from leansearchv2.lean_imo_eval.fingerprint import current_execution_fingerprint
from leansearchv2.minif2f_eval.artifacts import AtomicArtifactStore, TrajectoryStore
from leansearchv2.minif2f_eval.runner import protocol_hash
from leansearchv2.minif2f_eval.schema import ProtocolConfig


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def cmd_prepare(args: argparse.Namespace) -> int:
    source = _read_json(args.source_frozen)
    source_hash = str(source["frozen_config_hash"])
    source_protocol = ProtocolConfig.from_dict(source["protocol"])
    source_records = [
        json.loads(line)
        for line in args.source_replay.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    late_infrastructure = [
        {
            "problem_id": str(row["problem_id"]),
            "system": str(row["system"]),
            "sample_index": int(row["sample_index"]),
            "elapsed_s": float(row.get("elapsed_s", 0.0)),
            "final_error": str(row.get("final_error", "")),
        }
        for row in source_records
        if row.get("status") == "infrastructure_error"
        and float(row.get("elapsed_s", 0.0)) >= source_protocol.attempt_timeout_s
    ]
    repeated_budget_timeouts = [
        {
            "problem_id": str(row["problem_id"]),
            "system": str(row["system"]),
            "sample_index": int(row["sample_index"]),
            "elapsed_s": float(row.get("elapsed_s", 0.0)),
            "attempt_timeout_s": source_protocol.attempt_timeout_s,
            "model_calls": int(row.get("model_calls", 0)),
        }
        for row in source_records
        if row.get("status") == "complete"
        and bool(row.get("timed_out"))
        and float(row.get("elapsed_s", 0.0))
        >= 2 * source_protocol.attempt_timeout_s
    ]
    protocol = replace(
        source_protocol,
        execution_fingerprint=current_execution_fingerprint(),
    )
    selected_hash = protocol_hash(protocol)
    decision = dict(source["timeout_decision"])
    observations = dict(decision.get("observations", {}))
    observations.update(
        {
            "operation_deadline_fix_source_frozen_config_hash": source_hash,
            "operation_deadline_fix_source_replay_path": str(
                args.source_replay.resolve()
            ),
            "operation_deadline_fix_source_replay_sha256": _sha256(
                args.source_replay
            ),
            "operation_deadline_fix_trigger": {
                "problem_id": "PBBasic003",
                "system": "compiler_plus_graph_query",
                "sample_index": 7,
                "attempt_elapsed_s": 18700.24978255108,
                "first_model_elapsed_s": 9151.55364010483,
                "first_model_operation_retries": 1,
                "timed_out": True,
                "success": False,
            },
            "late_transport_exception_records": late_infrastructure,
            "model_retry_deadline_records": repeated_budget_timeouts,
        }
    )
    selection = dict(decision["selection"])
    reasons = list(selection.get("reasons", []))
    reasons.append(
        "After a blocking operation returns beyond the frozen attempt deadline, "
        "terminate before any subsequent model, retrieval, or compiler operation. "
        "This changes no within-deadline output and only removes work that cannot "
        "contribute a successful sample."
    )
    reasons.append(
        "If a cancellation-suppressing transport raises an exception only after "
        "the frozen attempt deadline, classify the attempt by total wall clock as "
        "a terminal timeout rather than an infrastructure error eligible for another "
        "full-budget retry. This changes no within-deadline output."
    )
    reasons.append(
        "Bound every model HTTP request and retry by the enclosing attempt's "
        "remaining absolute deadline. A ReadTimeout at the attempt boundary may "
        "not start another full-budget operation retry. This changes no "
        "within-deadline output and preserves the terminal timeout result."
    )
    selection["reasons"] = reasons
    selection["changed"] = False
    decision.update(
        {
            "created_at": _utc_now(),
            "decision_kind": "MODEL_RETRY_DEADLINE_BASIC10_PASS32",
            "observations": observations,
            "selected_protocol_hash": selected_hash,
            "selection": selection,
            "status": "PASSED_TIMEOUT_SELECTION",
            "runtime_fix_supersedes_frozen_config_hash": source_hash,
        }
    )
    store = AtomicArtifactStore(args.target_root)
    store.write_json("protocol.json", protocol.to_dict())
    store.write_json("timeout_decision.json", decision)
    store.write_json(
        "operation_deadline_refreeze_plan.json",
        {
            "schema_version": 1,
            "status": "PREPARED_FOR_REFREEZE",
            "created_at": _utc_now(),
            "scientific_protocol_change": False,
            "source_frozen_config_hash": source_hash,
            "source_protocol_hash": str(source["protocol_hash"]),
            "target_protocol_hash": selected_hash,
            "source_replay_path": str(args.source_replay.resolve()),
            "source_replay_sha256": _sha256(args.source_replay),
            "rationale": (
                "The source change enforces the already-frozen attempt timeout at "
                "operation boundaries, after cancellation-suppressing transports, "
                "and before every model HTTP retry."
            ),
            "excluded_late_infrastructure_record_count": len(late_infrastructure),
            "excluded_late_infrastructure_records": late_infrastructure,
            "model_retry_deadline_record_count": len(repeated_budget_timeouts),
            "model_retry_deadline_records": repeated_budget_timeouts,
        },
    )
    print(selected_hash)
    return 0


def cmd_seed(args: argparse.Namespace) -> int:
    source_frozen = _read_json(args.source_frozen)
    target_frozen = _read_json(args.target_frozen)
    source_hash = str(source_frozen["frozen_config_hash"])
    target_hash = str(target_frozen["frozen_config_hash"])
    timeout_s = float(target_frozen["protocol"]["attempt_timeout_s"])
    records = [
        json.loads(line)
        for line in args.source_replay.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    source_keys = [
        (str(row["problem_id"]), str(row["system"]), int(row["sample_index"]))
        for row in records
    ]
    if len(set(source_keys)) != len(source_keys):
        raise ValueError("source replay contains duplicate logical keys")
    excluded = [
        (key, row)
        for key, row in zip(source_keys, records)
        if row.get("status") != "complete"
    ]
    reusable = [
        (key, row)
        for key, row in zip(source_keys, records)
        if row.get("status") == "complete"
    ]
    invalid = [
        key
        for key, row in reusable
        if row.get("config_hash") != source_hash
        or (float(row.get("elapsed_s", 0.0)) >= timeout_s and not row.get("timed_out"))
        or (float(row.get("elapsed_s", 0.0)) >= timeout_s and row.get("success"))
    ]
    if invalid:
        raise ValueError(f"source replay has {len(invalid)} non-reusable records: {invalid[:5]}")
    target_path = (
        args.target_root
        / "migration"
        / "truncated_replays"
        / target_hash
        / "trajectories.jsonl"
    )
    target_store = TrajectoryStore(target_path, target_hash)
    existing = {
        (str(row["problem_id"]), str(row["system"]), int(row["sample_index"]))
        for row in target_store.records
    }
    for key, row in reusable:
        if key in existing:
            continue
        normalized = dict(row)
        normalized["config_hash"] = target_hash
        target_store.append(normalized)
    final_records = target_store.records
    if len(final_records) != len(reusable):
        raise ValueError("seeded replay count differs from the source snapshot")
    late_timeouts = sum(
        float(row.get("elapsed_s", 0.0)) >= timeout_s and bool(row.get("timed_out"))
        for _, row in reusable
    )
    payload = {
        "schema_version": 1,
        "status": "SEEDED_DEADLINE_EQUIVALENT_REPLAYS",
        "created_at": _utc_now(),
        "scientific_protocol_change": False,
        "source_frozen_config_hash": source_hash,
        "target_frozen_config_hash": target_hash,
        "attempt_timeout_s": timeout_s,
        "source_replay_path": str(args.source_replay.resolve()),
        "source_replay_sha256": _sha256(args.source_replay),
        "source_record_count": len(records),
        "reused_record_count": len(reusable),
        "excluded_record_count": len(excluded),
        "excluded_records": [
            {
                "problem_id": key[0],
                "system": key[1],
                "sample_index": key[2],
                "status": row.get("status"),
                "elapsed_s": row.get("elapsed_s"),
                "final_error": row.get("final_error"),
            }
            for key, row in excluded
        ],
        "within_deadline_record_count": len(reusable) - late_timeouts,
        "late_timed_out_record_count": late_timeouts,
        "late_unmarked_record_count": 0,
        "late_success_record_count": 0,
        "target_replay_path": str(target_path.resolve()),
        "target_replay_sha256": _sha256(target_path),
        "rationale": (
            "Within-deadline records are behaviorally unchanged. Records already "
            "marked timed_out remain terminal failures; the fix only prevents "
            "additional operations or model HTTP retries after their frozen deadline."
        ),
    }
    AtomicArtifactStore(args.target_root).write_json(
        "operation_deadline_reuse_manifest.json", payload
    )
    print(target_hash)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--source-frozen", type=Path, required=True)
    prepare.add_argument("--source-replay", type=Path, required=True)
    prepare.add_argument("--target-root", type=Path, required=True)
    prepare.set_defaults(func=cmd_prepare)
    seed = commands.add_parser("seed")
    seed.add_argument("--source-frozen", type=Path, required=True)
    seed.add_argument("--source-replay", type=Path, required=True)
    seed.add_argument("--target-root", type=Path, required=True)
    seed.add_argument("--target-frozen", type=Path, required=True)
    seed.set_defaults(func=cmd_seed)
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

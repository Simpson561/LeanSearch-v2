#!/usr/bin/env python3
"""Atomically retag reused LEAN-IMO rows with their target stage identity."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from leansearchv2.lean_imo_eval.benchmark import load_lean_imo_basic
from leansearchv2.minif2f_eval.artifacts import AtomicArtifactStore, TrajectoryStore
from leansearchv2.minif2f_eval.schema import record_key
from reproduce_lean_imo_basic_qwen_tool_eval import FULL_STAGE


SOURCE_STAGE_NAME = "basic_pass128"


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return (
        "".join(
            json.dumps(
                row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
            for row in rows
        ).encode("utf-8")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--frozen-config", type=Path, required=True)
    args = parser.parse_args()

    frozen = json.loads(args.frozen_config.read_text())
    target_hash = str(frozen["frozen_config_hash"])
    report_path = args.artifact_root / "migration_report.json"
    report = json.loads(report_path.read_text())
    if report.get("status") != "PASSED_READY_TO_RESUME_FULL":
        raise ValueError("migration report is not ready for full-stage resume")
    if report.get("target_frozen_config_hash") != target_hash:
        raise ValueError("migration report and frozen config hashes differ")

    trajectory_path = Path(report["target_trajectory_path"])
    if not trajectory_path.resolve().is_relative_to(args.artifact_root.resolve()):
        raise ValueError("target trajectory path is outside artifact root")
    rows = TrajectoryStore(trajectory_path, target_hash).records
    expected_count = int(report["merged_record_count"])
    if len(rows) != expected_count:
        raise ValueError(f"expected {expected_count} merged rows, found {len(rows)}")

    source_stage_count = sum(row["stage"] == SOURCE_STAGE_NAME for row in rows)
    expected_retagged = int(report["reused_untruncated_record_count"])
    if source_stage_count != expected_retagged:
        raise ValueError(
            f"expected {expected_retagged} source-stage rows, found {source_stage_count}"
        )
    unexpected_stages = sorted(
        {row["stage"] for row in rows} - {SOURCE_STAGE_NAME, FULL_STAGE.name}
    )
    if unexpected_stages:
        raise ValueError(f"unexpected trajectory stages: {unexpected_stages}")

    repaired: list[dict[str, Any]] = []
    for row in rows:
        normalized = dict(row)
        normalized["stage"] = FULL_STAGE.name
        normalized["split"] = FULL_STAGE.split
        repaired.append(normalized)

    problems = load_lean_imo_basic(args.dataset_root, FULL_STAGE.split)[: FULL_STAGE.problem_count]
    expected_keys = {
        (
            FULL_STAGE.name,
            FULL_STAGE.split,
            problem.problem_id,
            system,
            sample_index,
            target_hash,
        )
        for problem in problems
        for system in frozen["protocol"]["systems"]
        for sample_index in range(FULL_STAGE.samples_per_problem)
    }
    actual_keys = {record_key(row) for row in repaired}
    if len(actual_keys) != len(repaired):
        raise ValueError("retagging would create duplicate trajectory keys")
    extras = actual_keys - expected_keys
    if extras:
        raise ValueError(f"retagging still leaves {len(extras)} unexpected keys")

    old_bytes = trajectory_path.read_bytes()
    old_sha256 = _sha256_bytes(old_bytes)
    if report.get("target_trajectory_sha256") != old_sha256:
        raise ValueError("migration report trajectory hash does not match disk")
    new_bytes = _jsonl_bytes(repaired)
    new_sha256 = _sha256_bytes(new_bytes)
    relative_path = trajectory_path.resolve().relative_to(args.artifact_root.resolve())
    AtomicArtifactStore(args.artifact_root).write_bytes(relative_path, new_bytes)

    verified = TrajectoryStore(trajectory_path, target_hash).records
    if len(verified) != expected_count or any(
        row["stage"] != FULL_STAGE.name or row["split"] != FULL_STAGE.split
        for row in verified
    ):
        raise ValueError("repaired trajectory store failed post-write validation")

    repaired_at = datetime.now(timezone.utc).isoformat()
    repair = {
        "schema_version": 1,
        "status": "PASSED_TARGET_STAGE_IDENTITY_REPAIR",
        "repaired_at": repaired_at,
        "target_frozen_config_hash": target_hash,
        "record_count": expected_count,
        "retagged_record_count": source_stage_count,
        "source_stage": SOURCE_STAGE_NAME,
        "target_stage": FULL_STAGE.name,
        "target_split": FULL_STAGE.split,
        "old_trajectory_sha256": old_sha256,
        "new_trajectory_sha256": new_sha256,
        "scientific_protocol_change": False,
        "model_outputs_changed": False,
    }
    report["target_trajectory_sha256_before_stage_identity_repair"] = old_sha256
    report["target_trajectory_sha256"] = new_sha256
    report["stage_identity_repair"] = {
        "status": repair["status"],
        "repaired_at": repaired_at,
        "retagged_record_count": source_stage_count,
    }
    store = AtomicArtifactStore(args.artifact_root)
    store.write_json("migration_stage_identity_repair.json", repair)
    store.write_json("migration_report.json", report)
    print(json.dumps(repair, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

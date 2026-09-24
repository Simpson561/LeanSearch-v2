#!/usr/bin/env python3
"""Recover paid FATE-H reasoning trajectories after a telemetry-only failure.

The original event ledger and abnormal-trajectory ledger remain immutable.  We
copy the first Problem_27 trajectory into the selected cell after correcting a
known concurrent-snapshot attribution bug, and copy the already normal
Problem_28/29 trajectories that finished while the runner was unwinding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


USAGE_KEYS = (
    "requests",
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)
P27_TRAJECTORY = "ccb0749f-a464-4b75-9f5a-ae27e707ceb0"
NORMAL_TRAJECTORIES = {
    "50b76df1-a938-4f11-8172-cff764f2b184",
    "cecdba7c-dea0-4675-a2c2-5d24ec32201e",
}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _usage(events: list[dict[str, Any]], phase: str) -> dict[str, int]:
    return {
        key: sum(
            int((event.get("usage_delta") or {}).get(key, 0))
            for event in events
            if event.get("phase") == phase
        )
        for key in USAGE_KEYS
    }


def _repair_p27(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("id") != "Problem_27" or row.get("usage_trajectory_id") != P27_TRAJECTORY:
        raise RuntimeError("unexpected Problem_27 recovery row")
    if row.get("run_completed_normally") is not True or row.get("telemetry_valid") is not False:
        raise RuntimeError("Problem_27 row is not the expected telemetry-only failure")
    expected_errors = {
        "reasoning event usage does not match client aggregate",
        "a cancelled call reported nonzero usage",
    }
    if set(row.get("telemetry_errors") or []) != expected_errors:
        raise RuntimeError(f"unexpected Problem_27 telemetry errors: {row.get('telemetry_errors')}")

    events = list(row.get("api_call_events") or [])
    corrected = 0
    for event in events:
        if event.get("status") != "cancelled":
            continue
        if not any(int((event.get("usage_delta") or {}).get(key, 0)) for key in USAGE_KEYS):
            continue
        event["raw_usage_delta_before_repair"] = dict(event["usage_delta"])
        event["raw_cost_usd_before_repair"] = float(event.get("cost_usd", 0.0))
        event["usage_delta"] = {key: 0 for key in USAGE_KEYS}
        event["cost_usd"] = 0.0
        event["telemetry_repair"] = (
            "zeroed concurrent shared-client snapshot inherited from completed sibling calls"
        )
        corrected += 1
    if corrected != 2:
        raise RuntimeError(f"expected exactly two corrected cancelled events, found {corrected}")
    if _usage(events, "proof_stage") != row["proof_stage_api_usage"]:
        raise RuntimeError("repaired Problem_27 proof usage mismatch")
    if _usage(events, "reasoning_prefetch") != row["reasoning_api_usage"]:
        raise RuntimeError("repaired Problem_27 reasoning usage mismatch")
    event_cost = sum(float(event.get("cost_usd", 0.0)) for event in events)
    if abs(event_cost - float(row["total_api_cost_usd"])) > 1e-8:
        raise RuntimeError("repaired Problem_27 event cost mismatch")

    row["api_call_events"] = events
    row["telemetry_valid"] = True
    row["telemetry_errors"] = []
    row["telemetry_repair"] = {
        "kind": "concurrent_cancelled_snapshot_attribution",
        "corrected_cancelled_events": corrected,
        "selection_rule": "first chronological completed trajectory for Problem_27",
        "raw_trajectory_preserved_in": "abnormal_trajectories.jsonl",
    }
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--backup-dir", required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    backup_dir = Path(args.backup_dir).resolve()
    selected_path = root / "reasoning_adaptive" / "per_problem.jsonl"
    abnormal_path = root / "abnormal_trajectories.jsonl"
    manifest_path = root / "recovery_20260824.json"
    if manifest_path.exists():
        raise RuntimeError(f"recovery manifest already exists: {manifest_path}")

    selected = _jsonl(selected_path)
    abnormal = _jsonl(abnormal_path)
    before_ids = [str(row["id"]) for row in selected]
    if len(before_ids) != 26 or len(before_ids) != len(set(before_ids)):
        raise RuntimeError(f"expected 26 unique selected rows, found {len(before_ids)}")
    if {"Problem_27", "Problem_28", "Problem_29"}.intersection(before_ids):
        raise RuntimeError("one or more recovery problems are already selected")

    by_trajectory = {str(row.get("usage_trajectory_id")): row for row in abnormal}
    target_ids = {P27_TRAJECTORY, *NORMAL_TRAJECTORIES}
    if not target_ids <= set(by_trajectory):
        raise RuntimeError("one or more recovery trajectories are missing")
    p27 = _repair_p27(json.loads(json.dumps(by_trajectory[P27_TRAJECTORY])))
    normal_rows = [json.loads(json.dumps(by_trajectory[item])) for item in NORMAL_TRAJECTORIES]
    for row in normal_rows:
        if row.get("run_completed_normally") is not True or row.get("telemetry_valid") is not True:
            raise RuntimeError(f"{row.get('id')}: stranded trajectory is not normal and valid")
    recovered = [p27, *normal_rows]
    if {str(row["id"]) for row in recovered} != {"Problem_27", "Problem_28", "Problem_29"}:
        raise RuntimeError("recovery trajectory/problem mapping changed")

    combined = selected + recovered
    combined.sort(key=lambda row: max(
        float(event["ended_at_unix_s"]) for event in row.get("api_call_events") or []
    ))
    if len(combined) != 29 or len({str(row["id"]) for row in combined}) != 29:
        raise RuntimeError("recovered selected rows are not 29 unique problems")

    backup_dir.mkdir(parents=True, exist_ok=True)
    backup_path = backup_dir / "reasoning_adaptive.per_problem.before_recovery.jsonl"
    if backup_path.exists():
        raise RuntimeError(f"backup already exists: {backup_path}")
    shutil.copy2(selected_path, backup_path)
    before_sha = _sha256(selected_path)
    abnormal_sha = _sha256(abnormal_path)
    _atomic_jsonl(selected_path, combined)
    after_sha = _sha256(selected_path)
    manifest = {
        "schema_version": 1,
        "applied_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_path": str(selected_path),
        "selected_backup_path": str(backup_path),
        "selected_sha256_before": before_sha,
        "selected_sha256_after": after_sha,
        "abnormal_ledger_path": str(abnormal_path),
        "abnormal_ledger_sha256_unchanged": abnormal_sha,
        "selected_n_before": 26,
        "selected_n_after": 29,
        "recovered": [
            {"problem_id": row["id"], "trajectory_id": row["usage_trajectory_id"]}
            for row in recovered
        ],
        "policy": (
            "repair the first paid Problem_27 trajectory deterministically; "
            "reuse fully completed telemetry-valid Problem_28/29 trajectories; "
            "do not rerun or select among outcomes"
        ),
    }
    _atomic_json(manifest_path, manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

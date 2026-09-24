#!/usr/bin/env python3
"""Reclassify deterministic model-context exhaustion as a terminal failure.

The trajectory runner intentionally permits an ``infrastructure_error`` record
to be followed by a replacement for the same key.  A vLLM 400 response caused
by an input that already exceeds the model's fixed context window is not
transient infrastructure: replaying the identical seed and history cannot make
the request fit.  This script appends schema-valid terminal replacements while
preserving the original error and event history for auditability.

No generation, retrieval, compiler, or frozen-protocol source is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from leansearchv2.minif2f_eval.artifacts import TrajectoryStore, record_key


CONTEXT_MARKERS = (
    "maximum context length is 262144 tokens",
    "prompt contains at least 262145 input tokens",
    "requested 0 output tokens",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_lines(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise RuntimeError(f"blank line {line_number} in {path}")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise RuntimeError(f"line {line_number} is not an object")
            rows.append(value)
    return rows


def _latest_by_key(rows: list[dict[str, Any]]) -> dict[tuple, dict[str, Any]]:
    latest: dict[tuple, dict[str, Any]] = {}
    for row in rows:
        latest[record_key(row)] = row
    return latest


def _is_context_exhaustion(row: dict[str, Any]) -> bool:
    error = str(row.get("final_error") or "")
    return (
        row.get("status") == "infrastructure_error"
        and not row.get("success")
        and not row.get("timed_out")
        and all(marker in error for marker in CONTEXT_MARKERS)
    )


def _terminal_replacement(row: dict[str, Any]) -> dict[str, Any]:
    replacement = dict(row)
    original_error = str(row.get("final_error") or "")
    replacement["status"] = "complete"
    replacement["success"] = False
    replacement["timed_out"] = False
    replacement["final_error"] = (
        "model context window exhausted at 262144 tokens; terminal unsolved "
        f"sample; original error: {original_error}"
    )
    events = list(row.get("events") or [])
    events.append(
        {
            "type": "model_context_window_exhausted",
            "classification": "terminal_model_limit",
            "model_max_context_tokens": 262144,
            "original_error": original_error,
        }
    )
    replacement["events"] = events
    return replacement


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-path", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    path = args.trajectory_path.resolve()
    manifest_path = args.manifest_path.resolve()
    rows_before = _load_lines(path)
    latest_before = _latest_by_key(rows_before)
    candidates = [
        row for _, row in sorted(latest_before.items()) if _is_context_exhaustion(row)
    ]
    config_hashes = {str(row.get("config_hash") or "") for row in latest_before.values()}
    if len(config_hashes) != 1 or "" in config_hashes:
        raise RuntimeError(f"expected exactly one non-empty config hash: {config_hashes}")

    before_sha = _sha256(path)
    appended = 0
    if args.apply:
        store = TrajectoryStore(path, next(iter(config_hashes)))
        for row in candidates:
            if store.append(_terminal_replacement(row)):
                appended += 1

    rows_after = _load_lines(path)
    latest_after = _latest_by_key(rows_after)
    remaining = [row for row in latest_after.values() if _is_context_exhaustion(row)]
    if args.apply and remaining:
        raise RuntimeError(f"{len(remaining)} matching records remain unrepaired")

    manifest = {
        "schema_version": 1,
        "action": "append_terminal_replacements_for_deterministic_context_exhaustion",
        "applied": bool(args.apply),
        "trajectory_path": str(path),
        "config_hash": next(iter(config_hashes)),
        "markers": list(CONTEXT_MARKERS),
        "candidate_count": len(candidates),
        "appended_replacement_count": appended,
        "candidate_keys": [list(record_key(row)) for row in candidates],
        "physical_line_count_before": len(rows_before),
        "physical_line_count_after": len(rows_after),
        "unique_key_count_before": len(latest_before),
        "unique_key_count_after": len(latest_after),
        "trajectory_sha256_before": before_sha,
        "trajectory_sha256_after": _sha256(path),
        "remaining_matching_infrastructure_errors": len(remaining),
    }
    if args.apply:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

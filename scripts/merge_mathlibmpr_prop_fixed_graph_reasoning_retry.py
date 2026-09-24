#!/usr/bin/env python3
"""Merge the eight infrastructure-retry rows into the fixed Graph cell.

The raw 50-row run is immutable evidence.  Its first eight rows were produced
while every Graph retrieval request silently degraded to an empty result.  A
strict-error, serial retry was subsequently run for exactly those eight ids.
This script validates both inputs and writes a separate corrected artifact;
it never edits either source run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


USAGE_KEYS = (
    "requests",
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _add_usage(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    return {
        key: sum(int((row.get(field) or {}).get(key, 0)) for row in rows)
        for key in USAGE_KEYS
    }


def _cost(usage: dict[str, int]) -> float:
    return (
        usage["input_tokens"] * 2.0
        + usage["output_tokens"] * 12.0
        + usage["cache_creation_input_tokens"] * 2.5
        + usage["cache_read_input_tokens"] * 0.2
    ) / 1_000_000


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--retry-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    raw_path = args.raw_root / "graph_reasoning" / "per_problem.jsonl"
    retry_path = args.retry_root / "graph_reasoning" / "per_problem.jsonl"
    raw = _read_jsonl(raw_path)
    retry = _read_jsonl(retry_path)
    if len(raw) != 50 or len({row["id"] for row in raw}) != 50:
        raise RuntimeError("raw Graph reasoning cell must contain 50 unique ids")
    if len(retry) != 8 or len({row["id"] for row in retry}) != 8:
        raise RuntimeError("retry cell must contain 8 unique ids")

    retry_by_id = {str(row["id"]): row for row in retry}
    raw_by_id = {str(row["id"]): row for row in raw}
    if not set(retry_by_id) <= set(raw_by_id):
        raise RuntimeError("retry ids are not a subset of the raw cell")
    for row in retry:
        if not row.get("attempts"):
            raise RuntimeError(f"retry row {row['id']} has no proof attempts")
        trace = row.get("reasoning_trace") or {}
        if not trace.get("entries"):
            raise RuntimeError(f"retry row {row['id']} still has empty retrieval")
        if any(trace.get("branch_errors") or []):
            raise RuntimeError(f"retry row {row['id']} has branch errors")

    corrected = [retry_by_id.get(str(row["id"]), row) for row in raw]
    proof_usage = _add_usage(corrected, "proof_stage_api_usage")
    reasoning_usage = _add_usage(corrected, "reasoning_api_usage")
    total_usage = {
        key: proof_usage[key] + reasoning_usage[key] for key in USAGE_KEYS
    }
    solved = sum(bool(row.get("success")) for row in corrected)
    strict_solved = sum(bool(row.get("strict_success")) for row in corrected)
    summary = {
        "benchmark": "MathlibMPR-Prop",
        "mode": "graph_reasoning_fixed_corrected",
        "complete": True,
        "n": 50,
        "target_n": 50,
        "solved": solved,
        "accuracy": solved / 50,
        "strict_solved": strict_solved,
        "strict_accuracy": strict_solved / 50,
        "validation_mode": "paper_raw",
        "proof_stage_api_usage": proof_usage,
        "reasoning_api_usage": reasoning_usage,
        "total_api_usage": total_usage,
        "proof_stage_api_cost_usd": _cost(proof_usage),
        "reasoning_api_cost_usd": _cost(reasoning_usage),
        "total_api_cost_usd": _cost(total_usage),
    }

    raw_replaced = [raw_by_id[problem_id] for problem_id in retry_by_id]
    provenance = {
        "raw_per_problem": str(raw_path.resolve()),
        "raw_sha256": _sha256(raw_path),
        "retry_per_problem": str(retry_path.resolve()),
        "retry_sha256": _sha256(retry_path),
        "replaced_ids": list(retry_by_id),
        "raw_replaced_solved": sum(bool(row.get("success")) for row in raw_replaced),
        "retry_solved": sum(bool(row.get("success")) for row in retry),
        "raw_replaced_cost_usd": sum(float(row.get("total_api_cost_usd", 0)) for row in raw_replaced),
        "retry_cost_usd": sum(float(row.get("total_api_cost_usd", 0)) for row in retry),
        "raw_corrupted_calls_are_excluded_from_corrected_cost": True,
    }

    cell = args.output_root / "graph_reasoning_fixed_corrected"
    _atomic_write(
        cell / "per_problem.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in corrected),
    )
    _atomic_write(cell / "summary.json", json.dumps(summary, indent=2) + "\n")
    _atomic_write(
        args.output_root / "merge_manifest.json",
        json.dumps(provenance, indent=2) + "\n",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

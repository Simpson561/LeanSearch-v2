#!/usr/bin/env python3
"""Merge interrupted/retried adaptive-reasoning cells without mutating raw runs.

The primary use is to combine a partial 50-problem run with disjoint recovery
rows and, optionally, replace protocol-invalid rows with strict retries.  Every
input remains immutable; the script writes a new audited cell plus provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IDS = ROOT / "benchmark" / "MathlibMPR_Prop_ids.txt"
USAGE_KEYS = (
    "requests",
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)
MODE_TO_SOURCE = {
    "reasoning_adaptive": "adaptive_standard_search",
    "graph_reasoning_adaptive": "adaptive_graph_search",
}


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


def _load_ids(path: Path) -> list[str]:
    ids = [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(ids) != 50 or len(set(ids)) != 50:
        raise RuntimeError(f"expected 50 unique benchmark ids, found {len(ids)}")
    return ids


def _usage(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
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


def _audit_row(row: dict[str, Any], *, mode: str) -> list[str]:
    problem_id = str(row.get("id"))
    errors: list[str] = []
    if not row.get("attempts"):
        errors.append(f"{problem_id}: no proof attempts")
    reasoning = row.get("reasoning_trace") or {}
    if int(reasoning.get("branch_budget", -1)) != 2:
        errors.append(f"{problem_id}: branch_budget is not 2")
    if not reasoning.get("entries"):
        errors.append(f"{problem_id}: empty initial reasoning entries")
    branch_errors = [error for error in reasoning.get("branch_errors") or [] if error]
    if branch_errors:
        errors.append(f"{problem_id}: branch errors: {branch_errors}")

    source = MODE_TO_SOURCE[mode]
    dynamic = [
        trace
        for trace in row.get("retrieval_trace") or []
        if trace.get("source") == source
    ]
    query_calls = int((row.get("budget") or {}).get("query_calls", -1))
    if len(dynamic) != query_calls:
        errors.append(
            f"{problem_id}: {len(dynamic)} dynamic traces != {query_calls} query calls"
        )
    for trace in dynamic:
        query_count = len(trace.get("dynamic_queries") or [])
        if query_count != 5:
            errors.append(
                f"{problem_id}: round {trace.get('round')} has {query_count} queries"
            )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True, help="Partial/raw per_problem.jsonl")
    parser.add_argument(
        "--supplement", type=Path, action="append", default=[],
        help="Disjoint recovery per_problem.jsonl; may be repeated",
    )
    parser.add_argument(
        "--replacement", type=Path, action="append", default=[],
        help="Strict retry per_problem.jsonl replacing an existing id; may be repeated",
    )
    parser.add_argument("--output-cell", type=Path, required=True)
    parser.add_argument("--ids", type=Path, default=DEFAULT_IDS)
    parser.add_argument("--mode", choices=tuple(MODE_TO_SOURCE), required=True)
    args = parser.parse_args()

    ordered_ids = _load_ids(args.ids)
    expected = set(ordered_ids)
    base_rows = _read_jsonl(args.base)
    rows_by_id: dict[str, dict[str, Any]] = {}
    source_by_id: dict[str, str] = {}

    def add_disjoint(rows: list[dict[str, Any]], source: Path) -> None:
        for row in rows:
            problem_id = str(row.get("id"))
            if problem_id in rows_by_id:
                raise RuntimeError(f"duplicate non-replacement id {problem_id}")
            rows_by_id[problem_id] = row
            source_by_id[problem_id] = str(source.resolve())

    add_disjoint(base_rows, args.base)
    for path in args.supplement:
        add_disjoint(_read_jsonl(path), path)

    replaced: list[dict[str, Any]] = []
    for path in args.replacement:
        replacement_rows = _read_jsonl(path)
        for row in replacement_rows:
            problem_id = str(row.get("id"))
            if problem_id not in rows_by_id:
                raise RuntimeError(f"replacement id {problem_id} is absent from base+supplements")
            replaced.append({
                "id": problem_id,
                "old_source": source_by_id[problem_id],
                "new_source": str(path.resolve()),
                "old_success": bool(rows_by_id[problem_id].get("success")),
                "new_success": bool(row.get("success")),
                "old_cost_usd": float(rows_by_id[problem_id].get("total_api_cost_usd", 0)),
                "new_cost_usd": float(row.get("total_api_cost_usd", 0)),
            })
            rows_by_id[problem_id] = row
            source_by_id[problem_id] = str(path.resolve())

    actual = set(rows_by_id)
    if actual != expected:
        raise RuntimeError(
            f"merged ids differ from benchmark: missing={sorted(expected-actual)}, "
            f"extra={sorted(actual-expected)}"
        )
    rows = [rows_by_id[problem_id] for problem_id in ordered_ids]
    protocol_errors = [error for row in rows for error in _audit_row(row, mode=args.mode)]
    if protocol_errors:
        raise RuntimeError("protocol audit failed:\n" + "\n".join(protocol_errors))

    proof_usage = _usage(rows, "proof_stage_api_usage")
    reasoning_usage = _usage(rows, "reasoning_api_usage")
    total_usage = {
        key: proof_usage[key] + reasoning_usage[key] for key in USAGE_KEYS
    }
    solved = sum(bool(row.get("success")) for row in rows)
    summary = {
        "benchmark": "MathlibMPR-Prop",
        "mode": args.mode,
        "complete": True,
        "n": 50,
        "target_n": 50,
        "solved": solved,
        "accuracy": solved / 50,
        "validation_mode": "paper_raw",
        "proof_stage_api_usage": proof_usage,
        "reasoning_api_usage": reasoning_usage,
        "total_api_usage": total_usage,
        "proof_stage_api_cost_usd": _cost(proof_usage),
        "reasoning_api_cost_usd": _cost(reasoning_usage),
        "total_api_cost_usd": _cost(total_usage),
        "protocol_audit_pass": True,
    }
    all_sources = [args.base, *args.supplement, *args.replacement]
    manifest = {
        "mode": args.mode,
        "inputs": [
            {"path": str(path.resolve()), "sha256": _sha256(path)}
            for path in all_sources
        ],
        "replacements": replaced,
        "ordered_ids_path": str(args.ids.resolve()),
        "ordered_ids_sha256": _sha256(args.ids),
        "protocol_audit_pass": True,
        "protocol_errors": [],
    }
    _atomic_write(
        args.output_cell / "per_problem.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
    )
    _atomic_write(args.output_cell / "summary.json", json.dumps(summary, indent=2) + "\n")
    _atomic_write(
        args.output_cell / "merge_manifest.json", json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

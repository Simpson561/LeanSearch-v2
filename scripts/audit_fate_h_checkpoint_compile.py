#!/usr/bin/env python3
"""Fresh-Lean audit of corrected successes in an incomplete FATE-H cell."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from leansearchv2.prove import LeanInteractVerifier
from leansearchv2.prove.integrity import (
    find_forbidden_keywords,
    validate_proof_integrity,
)


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmark" / "FATE-H.jsonl"


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


async def run(args: argparse.Namespace) -> int:
    root = Path(args.input).resolve()
    rows = _jsonl(root / args.mode / "per_problem.jsonl")[: args.n]
    if len(rows) != args.n or len({str(row["id"]) for row in rows}) != args.n:
        raise RuntimeError(f"expected {args.n} unique selected rows, found {len(rows)}")
    prefixes = {
        str(row.get("name") or row.get("problem_id")): (
            str(row.get("header") or "") + str(row["formal_statement"])
        ).strip()
        for row in _jsonl(BENCHMARK)
    }
    candidates: list[tuple[str, int, str]] = []
    for row in rows:
        for attempt in row.get("attempts") or []:
            proof = str(attempt.get("proof") or "")
            if int(attempt.get("round", -1)) > args.k:
                continue
            if attempt.get("success") is not True or attempt.get("integrity_valid") is not True:
                continue
            if find_forbidden_keywords(proof):
                continue
            candidates.append((str(row["id"]), int(attempt["round"]), proof))
            break

    verifier = LeanInteractVerifier(
        project_dir=str(Path(args.lean_project_dir).resolve()),
        lean_version="v4.28.0-rc1",
        auto_build_project=False,
    )
    rechecks: list[dict[str, Any]] = []
    try:
        prewarm = await verifier.verify(
            "import Mathlib\nexample : True := by\n  trivial", timeout_s=args.timeout_s
        )
        if not prewarm.success or not prewarm.complete or prewarm.has_sorry:
            raise RuntimeError(f"Lean REPL prewarm failed: {prewarm.error_msg}")
        for index, (problem_id, round_index, proof) in enumerate(candidates, start=1):
            result = await verifier.verify(proof, timeout_s=args.timeout_s)
            integrity = validate_proof_integrity(proof, prefixes[problem_id])
            valid = (
                result.success
                and result.complete
                and not result.has_sorry
                and integrity.valid
                and not find_forbidden_keywords(proof)
            )
            rechecks.append({
                "problem_id": problem_id,
                "success_round": round_index,
                "proof_sha256": _sha256(proof),
                "compiler_success": result.success,
                "compiler_complete": result.complete,
                "compiler_has_sorry": result.has_sorry,
                "compiler_error": result.error_msg,
                "immutable_prefix_valid": integrity.statement_prefix_valid,
                "proof_integrity_valid": integrity.valid,
                "forbidden_keywords": list(find_forbidden_keywords(proof)),
                "corrected_valid": valid,
            })
            if index % 10 == 0 or index == len(candidates):
                print(f"REVERIFY {index}/{len(candidates)}", flush=True)
    finally:
        await verifier.close()

    payload = {
        "schema_version": 1,
        "benchmark": "FATE-H",
        "mode": args.mode,
        "selected_n": args.n,
        "pass_k": args.k,
        "candidate_count": len(candidates),
        "status": "PASS" if all(row["corrected_valid"] for row in rechecks) else "FAIL",
        "rechecks": rechecks,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, output)
    print(json.dumps({key: payload[key] for key in ("status", "mode", "selected_n", "pass_k", "candidate_count")}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--lean-project-dir", default=str(ROOT / "external" / "Mathlib4"))
    parser.add_argument("--timeout-s", type=float, default=600)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.n < 1 or args.k < 0 or args.timeout_s <= 0:
        parser.error("n and timeout must be positive; k must be non-negative")
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())

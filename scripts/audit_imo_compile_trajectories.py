#!/usr/bin/env python3
"""Audit free-form compile_lean trajectories without rerunning the model."""

from __future__ import annotations

import argparse
import json
from collections import Counter, deque
from pathlib import Path
from typing import Any

from leansearchv2.imo_eval.compile_repair import (
    classify_lean_error,
    classify_proof_edit,
    error_fingerprint,
    normalize_lean_error,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _compile_attempts(record: dict[str, Any]) -> list[dict[str, Any]]:
    pending: deque[dict[str, Any]] = deque()
    attempts: list[dict[str, Any]] = []
    model_call = 0
    previous_proof: str | None = None
    for event in record.get("events") or []:
        if event.get("type") == "model":
            model_call += 1
            for call in event.get("tool_calls") or []:
                function = call.get("function") or {}
                if function.get("name") != "compile_lean":
                    continue
                try:
                    arguments = json.loads(function.get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                pending.append(
                    {
                        "model_call": model_call,
                        "proof": arguments.get("proof") if isinstance(arguments, dict) else None,
                    }
                )
        elif event.get("type") == "failure_memory_action_blocked":
            # A2 consumes a compile_lean tool submission without executing the
            # compiler when that exact proof is already a deterministic known
            # failure. Remove it from the FIFO so the next actual compiler
            # event remains paired with the proof that produced it.
            if pending:
                pending.popleft()
        elif event.get("type") == "compiler":
            result = dict(event.get("result") or {})
            generated = pending.popleft() if pending else {"model_call": model_call, "proof": None}
            proof = generated.get("proof")
            edit = classify_proof_edit(previous_proof, proof) if isinstance(proof, str) else {"kind": "invalid"}
            if isinstance(proof, str):
                previous_proof = proof
            classification = classify_lean_error(str(result.get("error") or ""))
            attempts.append(
                {
                    "compiler_call": len(attempts) + 1,
                    "model_call": generated["model_call"],
                    "proof": proof,
                    "success": bool(result.get("success")),
                    "complete": bool(result.get("complete")),
                    "has_sorry": bool(result.get("has_sorry")),
                    "rejected": bool(result.get("rejected")),
                    "failure_kind": result.get("failure_kind"),
                    "primary_error_category": classification["primary"],
                    "error_categories": classification["categories"],
                    "error_fingerprint": error_fingerprint(str(result.get("error") or "")),
                    "normalized_error": normalize_lean_error(str(result.get("error") or "")),
                    "proof_edit": edit,
                }
            )
    return attempts


def audit(records: list[dict[str, Any]], *, source: Path) -> dict[str, Any]:
    per_problem: list[dict[str, Any]] = []
    primary_categories: Counter[str] = Counter()
    edits: Counter[str] = Counter()
    total_failed = 0
    repeated_failed = 0
    repaired_successes = 0
    valid_successes = 0
    for record in sorted(records, key=lambda row: row["problem_id"]):
        attempts = _compile_attempts(record)
        failures = [attempt for attempt in attempts if not attempt["success"]]
        successes = [attempt for attempt in attempts if attempt["success"]]
        fingerprints: Counter[str] = Counter(attempt["error_fingerprint"] for attempt in failures)
        repeated = sum(max(count - 1, 0) for count in fingerprints.values())
        total_failed += len(failures)
        repeated_failed += repeated
        primary_categories.update(attempt["primary_error_category"] for attempt in failures)
        edits.update(
            attempt["proof_edit"]["kind"]
            for attempt in attempts
            if attempt["proof_edit"]["kind"] != "initial"
        )
        first_success = successes[0] if successes else None
        repaired = bool(first_success and first_success["compiler_call"] > 1)
        repaired_successes += repaired
        success_valid = bool(
            first_success
            and first_success["complete"]
            and not first_success["has_sorry"]
            and not first_success["rejected"]
        )
        valid_successes += success_valid
        per_problem.append(
            {
                "problem_id": record["problem_id"],
                "success": bool(record.get("success")),
                "kernel_valid_success": success_valid,
                "model_calls": int(record.get("model_calls", 0)),
                "compiler_calls": int(record.get("compiler_calls", 0)),
                "query_calls": int(record.get("query_calls", 0)),
                "failed_compiles": len(failures),
                "repeated_error_occurrences": repeated,
                "unique_error_fingerprints": len(fingerprints),
                "repaired_after_failure": repaired,
                "first_success_model_call": first_success["model_call"] if first_success else None,
                "first_success_compiler_call": first_success["compiler_call"] if first_success else None,
                "proof_edit_counts": dict(Counter(
                    attempt["proof_edit"]["kind"]
                    for attempt in attempts
                    if attempt["proof_edit"]["kind"] != "initial"
                )),
                "primary_error_counts": dict(Counter(
                    attempt["primary_error_category"] for attempt in failures
                )),
            }
        )
    denominator = max(total_failed, 1)
    edit_denominator = max(sum(edits.values()), 1)
    return {
        "schema_version": 1,
        "source": str(source),
        "n": len(records),
        "unique_problem_ids": len({record["problem_id"] for record in records}),
        "successful_problems": sum(bool(record.get("success")) for record in records),
        "kernel_valid_successes": valid_successes,
        "repaired_successes_after_at_least_one_failed_compile": repaired_successes,
        "totals": {
            "model_calls": sum(int(record.get("model_calls", 0)) for record in records),
            "compiler_calls": sum(int(record.get("compiler_calls", 0)) for record in records),
            "query_calls": sum(int(record.get("query_calls", 0)) for record in records),
            "failed_compiles": total_failed,
            "repeated_error_occurrences": repeated_failed,
        },
        "repeated_error_ratio_over_failed_compiles": repeated_failed / denominator,
        "proof_edit_counts": dict(edits),
        "proof_edit_ratios": {key: value / edit_denominator for key, value in edits.items()},
        "primary_error_counts": dict(primary_categories),
        "per_problem": per_problem,
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Free compile_lean trajectory audit",
        "",
        f"Source: `{summary['source']}`",
        "",
        "## Aggregate",
        "",
        f"- Problems: {summary['n']} ({summary['unique_problem_ids']} unique)",
        f"- Successful / kernel-valid: {summary['successful_problems']} / {summary['kernel_valid_successes']}",
        "- Repaired after at least one failed compile: "
        f"{summary['repaired_successes_after_at_least_one_failed_compile']}",
        f"- Model calls: {summary['totals']['model_calls']}",
        f"- Compiler calls: {summary['totals']['compiler_calls']}",
        f"- Failed compiles: {summary['totals']['failed_compiles']}",
        f"- Repeated error occurrences: {summary['totals']['repeated_error_occurrences']} "
        f"({summary['repeated_error_ratio_over_failed_compiles']:.2%} of failed compiles)",
        "",
        "### Primary Lean error categories",
        "",
        "| Category | Count |",
        "|---|---:|",
    ]
    for category, count in sorted(summary["primary_error_counts"].items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {category} | {count} |")
    lines.extend([
        "",
        "### Successive proof edit behavior",
        "",
        "| Edit class | Count | Ratio |",
        "|---|---:|---:|",
    ])
    for kind, count in sorted(summary["proof_edit_counts"].items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {kind} | {count} | {summary['proof_edit_ratios'][kind]:.2%} |")
    lines.extend([
        "",
        "## Per problem",
        "",
        "| Problem | Success | Model calls | Compiler calls | First success model/compiler | Failed compiles | Repeated errors | Local / revision / rewrite |",
        "|---|---:|---:|---:|---|---:|---:|---|",
    ])
    for row in summary["per_problem"]:
        edits = row["proof_edit_counts"]
        edit_text = f"{edits.get('local_patch', 0)} / {edits.get('substantial_revision', 0)} / {edits.get('full_rewrite', 0)}"
        first = (
            f"{row['first_success_model_call']}/{row['first_success_compiler_call']}"
            if row["first_success_model_call"] is not None else "—"
        )
        lines.append(
            f"| {row['problem_id']} | {'yes' if row['success'] else 'no'} | "
            f"{row['model_calls']} | {row['compiler_calls']} | {first} | "
            f"{row['failed_compiles']} | {row['repeated_error_occurrences']} | {edit_text} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    source = Path(args.input).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary = audit(_read_jsonl(source), source=source)
    (output / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "audit.md").write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps({key: summary[key] for key in (
        "n", "successful_problems", "kernel_valid_successes",
        "repaired_successes_after_at_least_one_failed_compile",
        "repeated_error_ratio_over_failed_compiles", "proof_edit_counts",
        "primary_error_counts",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Score one v3 32+31 checkpoint against the same IDs in the old 32+8 run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from leansearchv2.prove.integrity import (
    split_sorry_proof_hole,
    validate_proof_integrity,
)


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
KS = (8, 16, 32)
MODE_LABELS = {
    "none": "no_retrieval",
    "standard": "leansearch_standard",
    "graph": "graph_standard",
    "reasoning_adaptive": "leansearch_reasoning",
    "graph_reasoning_adaptive": "graph_reasoning",
}
EXPECTED = {
    "mathlibmpr_prop": 50,
    "fate_h": 100,
    "lean_imo_basic": 30,
    "lean_imo_advanced": 30,
}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _new_root(benchmark: str, memory: bool) -> Path:
    suffix = "failure_memory" if memory else "no_failure_memory"
    return ARTIFACTS / (
        f"corrected_prompt_v3_{benchmark}_gemini31pro_high_32_31_"
        f"{suffix}_20260908"
    )


def _old_analysis(benchmark: str, memory: bool) -> Path | None:
    if benchmark == "mathlibmpr_prop" and not memory:
        return None
    if benchmark == "mathlibmpr_prop":
        stem = "mathlibmpr_prop_gemini31pro_high_failure_memory_paper_raw_32_8_20260828"
    elif benchmark == "fate_h" and not memory:
        return ARTIFACTS / (
            "fate_h_gemini31pro_high_a2_table3_20260819/"
            "analysis_corrected_reference_20260906.json"
        )
    elif benchmark == "fate_h":
        stem = "fate_h_gemini31pro_high_failure_memory_paper_raw_32_8_20260828"
    else:
        mem = "failure_memory" if memory else "no_failure_memory"
        stem = f"{benchmark}_gemini31pro_high_{mem}_paper_raw_32_8_20260906"
    return ARTIFACTS / stem / "final_analysis.json"


def _old_mathlib_root(mode: str) -> Path:
    if mode in {"none", "standard", "graph"}:
        return ARTIFACTS / "mathlibmpr_prop_gemini31pro_high_a2_table3_20260811" / mode
    if mode == "reasoning_adaptive":
        return ARTIFACTS / (
            "mathlibmpr_prop_gemini31pro_high_a2_table3_"
            "paper_reasoning_lean_corrected_20260814/reasoning_adaptive"
        )
    return ARTIFACTS / (
        "mathlibmpr_prop_gemini31pro_high_a2_table3_"
        "paper_reasoning_graph_20260814/graph_reasoning_adaptive"
    )


def _new_pass(rows: list[dict[str, Any]], k: int) -> set[str]:
    return {
        str(row["id"])
        for row in rows
        if any(
            attempt.get("success") is True
            and attempt.get("integrity_valid") is True
            and int(attempt["round"]) <= k
            for attempt in row.get("attempts") or []
        )
    }


def _cost_at_k(rows: list[dict[str, Any]], k: int) -> float:
    total = 0.0
    for row in rows:
        events = row.get("api_call_events")
        if not isinstance(events, list):
            raise RuntimeError(f"{row.get('id')}: missing per-call cost events")
        for event in events:
            phase = str(event.get("phase") or "")
            proof_round = event.get("proof_round")
            if phase == "reasoning_prefetch" or (
                phase == "proof_stage"
                and proof_round is not None
                and int(proof_round) <= k
            ):
                total += float(event.get("cost_usd", 0.0))
    return total


def _old_from_analysis(
    path: Path, mode: str, ids: set[str]
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    cell = report["cells"][MODE_LABELS[mode]]
    raw = {
        str(k): ids & set(cell["pass_at_k"][str(k)]["solved_ids"])
        for k in KS
    }
    corrected = {
        str(k): ids & set(cell["pass_at_k_corrected"][str(k)]["solved_ids"])
        for k in KS
    }
    return raw, corrected


def _old_mathlib_no_memory(
    mode: str, ids: set[str]
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    benchmark = {
        str(item["id"]): item
        for item in json.loads((ROOT / "benchmark/MathlibMPR.json").read_text())
    }
    rows = _jsonl(_old_mathlib_root(mode) / "per_problem.jsonl")
    raw = {str(k): set() for k in KS}
    corrected = {str(k): set() for k in KS}
    for row in rows:
        problem_id = str(row["id"])
        if problem_id not in ids:
            continue
        contract = split_sorry_proof_hole(benchmark[problem_id]["formal_statement"])
        for attempt in row.get("attempts") or []:
            if attempt.get("success") is not True:
                continue
            proof = str(attempt.get("proof") or "")
            valid = validate_proof_integrity(
                proof, contract.prefix, contract.suffix
            ).valid
            for k in KS:
                if int(attempt["round"]) <= k:
                    raw[str(k)].add(problem_id)
                    if valid:
                        corrected[str(k)].add(problem_id)
    return raw, corrected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=EXPECTED, required=True)
    parser.add_argument("--memory", choices=("off", "on"), required=True)
    parser.add_argument("--mode", choices=MODE_LABELS, required=True)
    parser.add_argument("--boundary", type=int, required=True)
    args = parser.parse_args()

    memory = args.memory == "on"
    expected = EXPECTED[args.benchmark]
    if args.boundary <= 0 or args.boundary > expected or args.boundary % 10:
        raise ValueError("boundary must be a positive multiple of 10 within the cell")
    path = _new_root(args.benchmark, memory) / args.mode / "per_problem.jsonl"
    all_rows = _jsonl(path)
    if len(all_rows) < args.boundary:
        raise RuntimeError(f"only {len(all_rows)} rows exist; need {args.boundary}")
    rows = all_rows[: args.boundary]
    ids = [str(row["id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise RuntimeError("new checkpoint contains duplicate IDs")
    id_set = set(ids)

    old_path = _old_analysis(args.benchmark, memory)
    if old_path is None:
        old_raw, old_corrected = _old_mathlib_no_memory(args.mode, id_set)
    else:
        old_raw, old_corrected = _old_from_analysis(
            old_path, args.mode, id_set
        )

    new = {str(k): _new_pass(rows, k) for k in KS}
    payload = {
        "benchmark": args.benchmark,
        "memory": args.memory,
        "mode": args.mode,
        "n": args.boundary,
        "ids": ids,
        "new_corrected_pass_at_k": {
            str(k): {"solved": len(new[str(k)]), "accuracy": len(new[str(k)]) / len(rows)}
            for k in KS
        },
        "old_paper_pass_at_k": {
            str(k): {"solved": len(old_raw[str(k)]), "accuracy": len(old_raw[str(k)]) / len(rows)}
            for k in KS
        },
        "old_corrected_pass_at_k": {
            str(k): {
                "solved": len(old_corrected[str(k)]),
                "accuracy": len(old_corrected[str(k)]) / len(rows),
            }
            for k in KS
        },
        "new_cost_at_k_usd": {str(k): _cost_at_k(rows, k) for k in KS},
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audit frozen A2/G1/G2 graph-expand experiments on IMO Basic30."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from analyze_imo_free_multiroute_ab import _arm_payload, _read_json, _read_jsonl
from audit_imo_compile_trajectories import audit
from leansearchv2.imo_eval.free_multiroute import compare_formal_progress


def _snapshot(event: dict[str, Any]) -> dict[str, Any] | None:
    if event.get("type") != "failure_memory_observation":
        return None
    value = ((event.get("state") or {}).get("formal_snapshot"))
    return value if isinstance(value, dict) else None


def _ordinary_declarations(record: dict[str, Any]) -> set[str]:
    result: set[str] = set()
    for event in record.get("events") or []:
        if not isinstance(event, dict) or event.get("type") != "query":
            continue
        for row in (event.get("result") or {}).get("results") or []:
            if not isinstance(row, dict):
                continue
            name = row.get("name") or row.get("declaration")
            if isinstance(name, str) and name:
                result.add(name)
    return result


def _proof_uses_exact_declaration(proof: str, declaration: str) -> bool:
    # Lean declaration names use dots, apostrophes, underscores, alphanumerics,
    # and Unicode identifier characters.  The conservative boundary prevents a
    # declaration from matching only as a prefix of a longer qualified name.
    escaped = re.escape(declaration)
    return re.search(rf"(?<![\w'.]){escaped}(?![\w'])", proof) is not None


def _expand_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []
    intent_counts: Counter[str] = Counter()
    seed_counts: Counter[str] = Counter()
    hops_counts: Counter[str] = Counter()
    top_k_counts: Counter[str] = Counter()
    validation_errors: Counter[str] = Counter()
    successful_problems_with_expand: list[str] = []
    successes_using_graph_only: list[dict[str, Any]] = []

    for record in sorted(rows, key=lambda row: str(row["problem_id"])):
        events = record.get("events") or []
        ordinary = _ordinary_declarations(record)
        proof = record.get("final_proof") if record.get("success") else None
        problem_calls: list[dict[str, Any]] = []
        for index, event in enumerate(events):
            if not isinstance(event, dict) or event.get("type") != "graph_expand":
                continue
            arguments = event.get("arguments") or {}
            result = event.get("result") or {}
            intent = str(arguments.get("intent") or result.get("intent") or "")
            seeds = arguments.get("seeds") or result.get("seeds") or []
            max_hops = arguments.get("max_hops", result.get("max_hops"))
            top_k = arguments.get("top_k", result.get("top_k"))
            intent_counts[intent] += 1
            hops_counts[str(max_hops)] += 1
            top_k_counts[str(top_k)] += 1
            for seed in seeds:
                seed_counts[str(seed)] += 1

            returned = {
                str(row["declaration"])
                for row in result.get("results") or []
                if isinstance(row, dict) and row.get("declaration")
            }
            graph_only = returned - ordinary
            exact_uses = sorted(
                declaration
                for declaration in graph_only
                if isinstance(proof, str)
                and _proof_uses_exact_declaration(proof, declaration)
            )

            previous = next(
                (
                    value
                    for prior in reversed(events[:index])
                    if isinstance(prior, dict)
                    and (value := _snapshot(prior)) is not None
                ),
                None,
            )
            following: list[dict[str, Any]] = []
            for later in events[index + 1 :]:
                if not isinstance(later, dict):
                    continue
                value = _snapshot(later)
                if value is not None:
                    following.append(value)
                    if len(following) == 2:
                        break
            comparisons = [
                compare_formal_progress(previous, value) for value in following
            ] if previous is not None else []
            made_progress = any(item["made_progress"] for item in comparisons)
            error = result.get("error")
            if error:
                validation_errors[str(result.get("failure_kind") or error)] += 1
            call = {
                "problem_id": record["problem_id"],
                "call_index": len(problem_calls) + 1,
                "intent": intent,
                "seeds": [str(value) for value in seeds],
                "max_hops": max_hops,
                "top_k": top_k,
                "returned_declarations": len(returned),
                "graph_only_declarations": len(graph_only),
                "graph_only_declarations_used_in_final_proof": exact_uses,
                "comparable_prior_compile": previous is not None,
                "following_compiles_observed": len(following),
                "formal_progress_within_next_two_compiles": made_progress,
                "formal_progress_comparisons": comparisons,
                "error": error,
                "failure_kind": result.get("failure_kind"),
            }
            calls.append(call)
            problem_calls.append(call)

        if problem_calls and record.get("success"):
            successful_problems_with_expand.append(str(record["problem_id"]))
            used = sorted(
                {
                    declaration
                    for call in problem_calls
                    for declaration in call[
                        "graph_only_declarations_used_in_final_proof"
                    ]
                }
            )
            if used:
                successes_using_graph_only.append(
                    {"problem_id": record["problem_id"], "declarations": used}
                )

    comparable = [call for call in calls if call["comparable_prior_compile"]]
    progressed = [
        call
        for call in comparable
        if call["formal_progress_within_next_two_compiles"]
    ]
    return {
        "calls": len(calls),
        "problems_with_calls": sorted({str(call["problem_id"]) for call in calls}),
        "successful_problems_with_calls": successful_problems_with_expand,
        "intent_distribution": dict(sorted(intent_counts.items())),
        "seed_distribution": dict(sorted(seed_counts.items())),
        "max_hops_distribution": dict(sorted(hops_counts.items())),
        "top_k_distribution": dict(sorted(top_k_counts.items())),
        "validation_error_distribution": dict(sorted(validation_errors.items())),
        "formal_progress": {
            "comparable_calls": len(comparable),
            "progressed_calls": len(progressed),
            "rate": len(progressed) / len(comparable) if comparable else None,
        },
        "successful_problems_using_graph_expand_only_declarations": successes_using_graph_only,
        "per_call": calls,
    }


def _validity(
    rows: list[dict[str, Any]], summary: dict[str, Any], *, expected_system: str
) -> dict[str, Any]:
    ids = [str(row.get("problem_id")) for row in rows]
    expand_events = [
        event
        for row in rows
        for event in row.get("events") or []
        if isinstance(event, dict) and event.get("type") == "graph_expand"
    ]
    checks = {
        "n_is_30": len(rows) == 30,
        "unique_ids": len(ids) == len(set(ids)),
        "basic_only": all(value.startswith("PB-Basic-") for value in ids),
        "summary_complete": summary.get("complete") is True,
        "system_matches": summary.get("system") == expected_system,
        "no_infrastructure_errors": all(
            row.get("status") != "infrastructure_error" for row in rows
        ),
        "all_model_calls_within_32": all(
            int(row.get("model_calls", 0)) <= 32 for row in rows
        ),
        "all_compiler_calls_within_32": all(
            int(row.get("compiler_calls", 0)) <= 32 for row in rows
        ),
        "all_query_calls_within_8": all(
            int(row.get("query_calls", 0)) <= 8 for row in rows
        ),
        "all_expand_calls_within_32": all(
            sum(
                isinstance(event, dict) and event.get("type") == "graph_expand"
                for event in row.get("events") or []
            )
            <= 32
            for row in rows
        ),
        "summary_expand_count_matches_events": int(
            (summary.get("tool_usage") or {}).get("graph_expand_calls", 0)
        )
        == len(expand_events),
        "config_hash_matches_summary": all(
            row.get("config_hash") == summary.get("protocol_hash") for row in rows
        ),
    }
    return {"pass": all(checks.values()), "checks": checks}


def _arm(directory: Path, expected_system: str) -> dict[str, Any]:
    rows = _read_jsonl(directory / "per_problem.jsonl")
    summary = _read_json(directory / "summary.json")
    audited = audit(rows, source=directory / "per_problem.jsonl")
    payload = _arm_payload(rows, summary, audited)
    payload["totals"]["graph_expand_calls"] = int(
        (summary.get("tool_usage") or {}).get("graph_expand_calls", 0)
    )
    payload["expand"] = _expand_statistics(rows)
    payload["validity"] = _validity(
        rows, summary, expected_system=expected_system
    )
    return payload


def analyze(a2_dir: Path, g1_dir: Path, g2_dir: Path) -> dict[str, Any]:
    arms = {
        "A2": _arm(a2_dir, "compiler_plus_graph_query"),
        "G1": _arm(g1_dir, "compiler_plus_graph_query_expand_g1"),
        "G2": _arm(g2_dir, "compiler_plus_graph_query_expand_g2"),
    }
    a2_solved = set(arms["A2"]["solved_problem_ids"])
    paired: dict[str, Any] = {}
    for name in ("G1", "G2"):
        solved = set(arms[name]["solved_problem_ids"])
        paired[name] = {
            "delta_solved_vs_A2": len(solved) - len(a2_solved),
            "only_expand_arm": sorted(solved - a2_solved),
            "only_A2": sorted(a2_solved - solved),
            "shared": sorted(solved & a2_solved),
        }
    g2 = arms["G2"]
    efficiency_reductions = {
        key: 1 - g2["totals"][key] / max(arms["A2"]["totals"][key], 1)
        for key in ("model_calls", "compiler_calls")
    }
    efficiency_reductions["reference_cost_usd"] = 1 - g2[
        "reference_cost_usd"
    ] / max(arms["A2"]["reference_cost_usd"], 1e-12)
    graph_only_successes = g2["expand"][
        "successful_problems_using_graph_expand_only_declarations"
    ]
    acceptance = {
        "accuracy_gate": g2["solved"] >= arms["A2"]["solved"] + 1,
        "efficiency_gate": g2["solved"] >= 16
        and any(value >= 0.15 for value in efficiency_reductions.values()),
        "graph_expand_only_use_gate": bool(graph_only_successes),
        "efficiency_reductions": efficiency_reductions,
    }
    acceptance["pass"] = bool(
        (acceptance["accuracy_gate"] or acceptance["efficiency_gate"])
        and acceptance["graph_expand_only_use_gate"]
        and all(arm["validity"]["pass"] for arm in arms.values())
    )
    return {
        "schema_version": 1,
        "status": "PASS"
        if all(arm["validity"]["pass"] for arm in arms.values())
        else "AUDIT_FAILED",
        "arms": arms,
        "paired": paired,
        "acceptance": acceptance,
        "source": {
            "A2": str(a2_dir),
            "G1": str(g1_dir),
            "G2": str(g2_dir),
        },
    }


def _render(result: dict[str, Any]) -> str:
    lines = [
        "# A2 / G1 / G2 graph-expand audit",
        "",
        f"Validity: **{result['status']}**",
        "",
        "| Arm | solved | solve@8 | solve@16 | solve@32 | model | compiler | ordinary query | graph_expand | cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("A2", "G1", "G2"):
        arm = result["arms"][name]
        totals = arm["totals"]
        lines.append(
            f"| {name} | {arm['solved']}/30 | {arm['solve_at']['8']} | "
            f"{arm['solve_at']['16']} | {arm['solve_at']['32']} | "
            f"{totals['model_calls']} | {totals['compiler_calls']} | "
            f"{totals['query_calls']} | {totals['graph_expand_calls']} | "
            f"${arm['reference_cost_usd']:.3f} |"
        )
    for name in ("G1", "G2"):
        paired = result["paired"][name]
        expand = result["arms"][name]["expand"]
        lines.extend(
            [
                "",
                f"## {name}",
                "",
                f"- {name}-only: {', '.join(paired['only_expand_arm']) or 'none'}",
                f"- A2-only: {', '.join(paired['only_A2']) or 'none'}",
                f"- expand calls/problems: {expand['calls']} / {len(expand['problems_with_calls'])}",
                f"- intent: {json.dumps(expand['intent_distribution'], ensure_ascii=False, sort_keys=True)}",
                f"- seed: {json.dumps(expand['seed_distribution'], ensure_ascii=False, sort_keys=True)}",
                f"- formal progress: {expand['formal_progress']['progressed_calls']}/{expand['formal_progress']['comparable_calls']}",
                "- successful uses of graph-expand-only declarations: "
                + (
                    json.dumps(
                        expand[
                            "successful_problems_using_graph_expand_only_declarations"
                        ],
                        ensure_ascii=False,
                    )
                    or "none"
                ),
            ]
        )
    lines.extend(
        [
            "",
            f"Acceptance: **{result['acceptance']['pass']}**",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a2-dir", required=True)
    parser.add_argument("--g1-dir", required=True)
    parser.add_argument("--g2-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    result = analyze(
        Path(args.a2_dir).resolve(),
        Path(args.g1_dir).resolve(),
        Path(args.g2_dir).resolve(),
    )
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "comparison.md").write_text(_render(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "solved": {
                    name: arm["solved"] for name, arm in result["arms"].items()
                },
                "acceptance": result["acceptance"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

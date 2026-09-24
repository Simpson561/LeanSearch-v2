#!/usr/bin/env python3
"""Build immutable, human-readable dossiers for the MathlibMPR route audit.

This utility does not judge or alter any result.  It collects the frozen
benchmark statement, official premise groups, and every executed reasoning
branch from two evaluation artifacts into one Markdown file per problem.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            problem_id = record["id"]
            if problem_id in records:
                raise ValueError(f"duplicate id {problem_id!r} in {path}:{line_number}")
            records[problem_id] = record
    return records


def display_name(entry: dict[str, Any]) -> str:
    return str(entry.get("name") or entry.get("doc_id") or "<unnamed>")


def render_gold_groups(groups: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for index, group in enumerate(groups, 1):
        aliases = ", ".join(f"`{name}`" for name in group.get("docs", []))
        lines.append(f"{index}. **{group.get('kind', 'unknown')}**: {aliases}")
    return lines or ["_No official premise groups recorded._"]


def render_branch(branch_index: int, branch: dict[str, Any] | None) -> list[str]:
    if branch is None:
        return [f"#### Branch {branch_index}", "", "_Not executed (early stop)._", ""]

    lines = [
        f"#### Branch {branch_index}",
        "",
        f"- Status: `{branch.get('sketch_status', 'unknown')}`",
        f"- Big-loop revisions: `{branch.get('big_loop_count', 'unknown')}`",
        "",
        "**Proposed route**",
        "",
    ]
    for step in branch.get("informal_steps", []):
        step_id = step.get("step_id", "?")
        description = str(step.get("description", "")).strip()
        reasoning = str(step.get("reasoning", "")).strip()
        lines.append(f"- Step {step_id}: {description}")
        if reasoning:
            lines.append(f"  - Rationale: {reasoning}")

    definition_queries = branch.get("definition_queries", [])
    highlevel_queries = branch.get("highlevel_queries", [])
    if definition_queries or highlevel_queries:
        lines.extend(["", "**Final search queries**", ""])
        for query in definition_queries:
            lines.append(f"- Definition: {query}")
        for query in highlevel_queries:
            lines.append(f"- High-level: {query}")

    quality = str(branch.get("quality_reasoning", "")).strip()
    if quality:
        lines.extend(["", "**First-pass quality review**", "", quality])

    entries = branch.get("entries", [])
    if entries:
        lines.extend(["", "**Branch retrieval ranking**", ""])
        for rank, entry in enumerate(entries, 1):
            doc_id = entry.get("doc_id", "")
            suffix = f" — `{doc_id}`" if doc_id and doc_id != display_name(entry) else ""
            lines.append(f"{rank}. `{display_name(entry)}`{suffix}")
    lines.append("")
    return lines


def render_system(label: str, record: dict[str, Any]) -> list[str]:
    scores = record.get("scores", {})
    score_cells = []
    for cutoff in (5, 10, 20, 30, 50):
        score = scores.get(str(cutoff), {})
        recall = float(score.get("recall_group", 0.0))
        covered = int(score.get("covered", 0))
        score_cells.append(f"@{cutoff}: R={recall:.4f}, C={covered}")

    lines = [
        f"### {label}",
        "",
        f"- Winning record status: `{record.get('sketch_status', 'unknown')}`",
        f"- Winning branch: `{record.get('winning_branch')}`",
        f"- Branch statuses: `{record.get('branch_statuses', [])}`",
        f"- Strict scores: {'; '.join(score_cells)}",
        "",
    ]
    for branch_index, branch in enumerate(record.get("branch_results", []), 1):
        lines.extend(render_branch(branch_index, branch))
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    baseline = load_jsonl(args.baseline)
    graph = load_jsonl(args.graph)
    benchmark_ids = [problem["id"] for problem in benchmark]

    for label, records in (("baseline", baseline), ("graph", graph)):
        missing = sorted(set(benchmark_ids) - records.keys())
        extra = sorted(records.keys() - set(benchmark_ids))
        if missing or extra:
            raise ValueError(f"{label} id mismatch: missing={missing}, extra={extra}")

    args.output.mkdir(parents=True, exist_ok=True)
    index_lines = [
        "# MathlibMPR route-audit dossiers",
        "",
        "Generated evidence only; no adjudication is implied by this index.",
        "",
    ]

    for problem in benchmark:
        problem_id = problem["id"]
        lines = [
            f"# {problem_id}: route-audit dossier",
            "",
            f"- PR: `{problem.get('pr')}`",
            f"- Formal result: `{problem.get('formal_main_result', '')}`",
            f"- Natural-language result: {problem.get('NL_main_result', '')}",
            "",
            "## Frozen formal statement",
            "",
            "```lean",
            str(problem.get("formal_statement", "")).rstrip(),
            "```",
            "",
            "## Official benchmark premise groups",
            "",
            *render_gold_groups(problem.get("premise_group", [])),
            "",
            "## Frozen system records",
            "",
            *render_system("LeanSearch v2 baseline", baseline[problem_id]),
            *render_system("Graph Search + rank fusion", graph[problem_id]),
            "## Second-review decision (to be completed)",
            "",
            "- Decision: `pending`",
            "- System-independent alternative route groups: `pending`",
            "- Exact declarations and source/type evidence: `pending`",
            "- Per-system matched declarations and ranks: `pending`",
            "- Compilation status or unresolved proof gap: `pending`",
            "",
        ]
        dossier_path = args.output / f"{problem_id}.md"
        dossier_path.write_text("\n".join(lines), encoding="utf-8")
        index_lines.append(f"- [{problem_id}]({problem_id}.md)")

    (args.output / "README.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"wrote {len(benchmark_ids)} dossiers to {args.output}")


if __name__ == "__main__":
    main()

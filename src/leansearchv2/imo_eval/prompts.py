"""Prompt and tool schemas for IMO-LeanProofBench native-tool trajectories."""

from __future__ import annotations

from typing import Any

from leansearchv2.minif2f_eval.retrieval import graph_expand_tool_definition, tool_definition
from leansearchv2.minif2f_eval.schema import MiniF2FProblem


SYSTEM_PROMPT = """You are proving one difficult olympiad theorem in Lean 4 and Mathlib.
Work autonomously by calling the provided tools; respond with tool calls rather
than a prose-only answer. The theorem statement is immutable. Submit only a
complete proof body beginning with `by` to compile_lean; the host inserts it
into the frozen theorem and performs a semantic axiom audit. Never use sorry,
admit, axiom, unsafe, opaque, new declarations, or any change to the theorem.

Use search_mathlib whenever a relevant declaration name or signature is
uncertain. Queries should be concise and can be adapted after compiler errors.
If a provider-side Google Search tool is available, use it when public Lean or
Mathlib documentation and examples can clarify syntax or lemma usage. To avoid
benchmark leakage, never search for the benchmark problem ID, its exact theorem
statement, or a published solution to the problem.
After each failed compile, inspect the exact diagnostic, revise the proof, and
continue until compile_lean succeeds or the tool budget is exhausted. Prefer
robust Mathlib lemmas and structured intermediate `have` steps over guessing
declaration names. Do not stop merely because a candidate failed."""


STRUCTURED_REPAIR_SUFFIX = """

The host manages a structured compile-repair protocol. Every failed
compile_lean response includes a `structured_feedback` object. Obey its
`action` exactly:
- `local_patch`: keep all proof fragments that reached elaboration, change the
  smallest failing fragment, and resubmit the complete `by ...` proof.
- `switch_route`: abandon the current failing mechanism and start a materially
  different proof route. Do not repeat the failed block verbatim.
The host may reset the conversation when switching routes. Search results and
failed routes remain preserved in the experiment artifact. Never stop at a
proof sketch; every candidate must be checked with compile_lean."""


FREE_MULTI_ROUTE_SUFFIX = """

The host manages several independent free proof routes. This is not the
structured repair protocol: you retain full freedom on every turn to make a
local edit, substantially revise or completely rewrite the proof, query
Mathlib, or abandon the current mechanism. The host never forces a particular
repair action.

Each route retains its own Lean candidate, compiler diagnostics, unresolved
goals, query history, and soft remaining-budget share. The host uses only
formal Lean signals to choose which route to resume and always preserves the
best candidate seen on every route. A complete rewrite may be kept as a new
route rather than destroying the old one. Avoid repeating the same query in
the same proof state. Always submit complete `by ...` proof bodies to
compile_lean and continue until one passes the kernel audit or the global
budget is exhausted."""


FREE_FAILURE_MEMORY_SUFFIX = """

The host maintains a compact problem-level memory of deterministic Lean
dead ends while preserving one ordinary free conversation trajectory. After a
failed compile, the tool response may contain a `failure_memory` summary of
formal states and proof actions already known to fail. Do not repeat a listed
tactic, lemma, declaration, or modification in the same formal state.

This memory is advisory and never selects a repair method: you remain free to
make a local edit, completely rewrite the proof, change the mathematical
strategy, or query Mathlib. A complete rewrite remains part of this same
conversation and does not create a route. Continue until the first proof
passes the kernel audit or the global budget is exhausted."""


GRAPH_EXPAND_SUFFIX = """

You also have graph_expand. Pass 1-3 exact declaration names already known to
you (for example from search_mathlib or a compiler diagnostic), choose 1 or 2
hops and 10, 20, or 50 results. Its output contains declaration, Lean type,
rank, seed, hop count, and relation. It uses only the frozen local dependency
graph and does not perform another semantic search. Use it when the immediate
neighborhood of a concrete declaration may expose a missing premise,
generalization, concept, or bridge; do not invent seed names."""


def initial_messages(problem: MiniF2FProblem) -> list[dict[str, Any]]:
    category = f"\nCategory: {problem.category}" if problem.category else ""
    user = (
        "Lean header:\n"
        f"```lean\n{problem.header.rstrip()}\n```\n\n"
        "Immutable theorem statement:\n"
        f"```lean\n{problem.formal_statement.rstrip()}\n```\n\n"
        "Informal problem:\n"
        f"{problem.informal_statement.strip()}"
        f"{category}\n\n"
        "Find and verify a complete Lean proof using the tools."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def structured_initial_messages(problem: MiniF2FProblem) -> list[dict[str, Any]]:
    """Build the same immutable task prompt plus the structured repair contract."""

    messages = initial_messages(problem)
    messages[0]["content"] = str(messages[0]["content"]) + STRUCTURED_REPAIR_SUFFIX
    return messages


def free_multiroute_initial_messages(
    problem: MiniF2FProblem,
) -> list[dict[str, Any]]:
    """Build the unchanged task prompt plus the non-prescriptive A1 contract."""

    messages = initial_messages(problem)
    messages[0]["content"] = str(messages[0]["content"]) + FREE_MULTI_ROUTE_SUFFIX
    return messages


def free_failure_memory_initial_messages(
    problem: MiniF2FProblem,
) -> list[dict[str, Any]]:
    """Build the unchanged task prompt plus the advisory A2 memory contract."""

    messages = initial_messages(problem)
    messages[0]["content"] = (
        str(messages[0]["content"]) + FREE_FAILURE_MEMORY_SUFFIX
    )
    return messages


def free_failure_memory_graph_expand_initial_messages(
    problem: MiniF2FProblem,
) -> list[dict[str, Any]]:
    messages = free_failure_memory_initial_messages(problem)
    messages[0]["content"] = str(messages[0]["content"]) + GRAPH_EXPAND_SUFFIX
    return messages


def compiler_tool_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "compile_lean",
            "description": (
                "Compile and axiom-audit one complete `by ...` proof body for the "
                "immutable IMO theorem. Returns exact Lean diagnostics on failure."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "proof": {
                        "type": "string",
                        "description": (
                            "The complete proof body beginning with `by`. Do not include "
                            "imports, the theorem statement, or new declarations."
                        ),
                    }
                },
                "required": ["proof"],
                "additionalProperties": False,
            },
        },
    }


def tools_for_system(system: str) -> list[dict[str, Any]]:
    tools = [compiler_tool_definition()]
    query = tool_definition(system)
    if query is not None:
        tools.append(query)
    graph_expand = graph_expand_tool_definition(system)
    if graph_expand is not None:
        tools.append(graph_expand)
    return tools

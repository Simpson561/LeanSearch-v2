"""Frozen prompts and tool schemas for the MiniF2F tool-use evaluation."""

from __future__ import annotations

from typing import Any

from .retrieval import tool_definition
from .schema import MiniF2FProblem


SYSTEM_PROMPT = """You are proving one Lean 4 theorem in Mathlib.
Respond with tool calls, not prose. Every proof candidate must be submitted to
compile_lean as one complete proof body in the form `by ...`; never stop before
compile_lean reports success or the tool budget is exhausted. If compilation
fails, use the exact diagnostic to repair the proof and call compile_lean again.
Do not use sorry, admit, axioms, unsafe bypasses, or modify the theorem
statement. When search_mathlib is available, use it only for a missing lemma or
definition, keep the query concise, and then submit a proof to compile_lean.
Use returned declaration names exactly when helpful. A proof body must stay
under 2500 characters and 80 lines. Prefer short Mathlib tactics and named
declarations; never expand a long manual derivation or enumerate a long list of
cases. If a full proof is difficult, submit the best concise candidate rather
than an oversized candidate that cannot be compiled."""


def initial_messages(problem: MiniF2FProblem) -> list[dict[str, Any]]:
    user = (
        "Lean header:\n"
        f"```lean\n{problem.header.rstrip()}\n```\n\n"
        "Immutable theorem statement:\n"
        f"```lean\n{problem.formal_statement.rstrip()}\n```\n\n"
        "Informal statement:\n"
        f"{problem.informal_statement.strip()}\n\n"
        "Find and verify a complete Lean proof."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def compiler_tool_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "compile_lean",
            "description": (
                "Compile one concise candidate `by ...` proof for the immutable theorem; "
                "the proof must be under 2500 characters and 80 lines."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "proof": {
                        "type": "string",
                        "description": (
                            "A complete Lean proof beginning with `by`, under 2500 "
                            "characters and 80 lines; do not enumerate long case lists."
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
    return tools

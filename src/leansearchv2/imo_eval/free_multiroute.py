"""Auditable formal-progress signals for free multi-route proof search.

This module deliberately does not prescribe a repair action.  It extracts
conservative signals from the existing ``compile_lean`` result so the host can
softly prioritize independent Gemini conversations while preserving every
route's best candidate.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from .compile_repair import (
    classify_lean_error,
    classify_proof_edit,
    normalize_lean_error,
)


_LINE_COLUMN_PATTERNS = (
    re.compile(r"line\s+(\d+),\s*column\s+(\d+)", re.IGNORECASE),
    re.compile(r"Main\.lean:(\d+):(\d+)", re.IGNORECASE),
)
_GOAL_PATTERN = re.compile(r"(?m)^\s*⊢\s*(.*)$")
_ERROR_PATTERN = re.compile(r"(?im)(?:^|:\s*)error:")
_HELPER_PATTERN = re.compile(
    r"(?m)^\s*(?:have|let|set|suffices|obtain|rcases)\b"
)
_SPACE_PATTERN = re.compile(r"\s+")


# Later stages are not universally easier, so this is only a weak tiebreaker.
_CATEGORY_STAGE = {
    "syntax_or_parse": 0,
    "unknown_declaration": 1,
    "typeclass_inference": 2,
    "type_mismatch": 2,
    "rewrite_or_tactic": 3,
    "unsolved_goals": 4,
    "other": 1,
}


def _first_error_position(error: str) -> tuple[int, int]:
    positions: list[tuple[int, int, int]] = []
    for pattern in _LINE_COLUMN_PATTERNS:
        for match in pattern.finditer(error):
            positions.append((match.start(), int(match.group(1)), int(match.group(2))))
    if not positions:
        return 0, 0
    _, line, column = min(positions)
    return line, column


def formal_snapshot(
    proof: str,
    result_payload: dict[str, Any],
) -> dict[str, Any]:
    """Extract a stable, JSON-serializable snapshot of Lean formal progress."""

    error = str(result_payload.get("error") or "")
    normalized = normalize_lean_error(error)
    classification = classify_lean_error(error)
    line, column = _first_error_position(error)
    proof_lines = proof.splitlines()
    # Lean locations include the immutable wrapper.  The absolute position is
    # still comparable within one problem.  The clipped prefix is explicitly
    # approximate and is used only as a tiebreaking signal.
    prefix_lines = min(max(line - 1, 0), len(proof_lines)) if line else 0
    prefix_text = "\n".join(proof_lines[:prefix_lines])
    goals = [match.group(1).strip() for match in _GOAL_PATTERN.finditer(error)]
    return {
        "success": bool(result_payload.get("success")),
        "failure_kind": str(result_payload.get("failure_kind") or "other"),
        "primary_error_category": classification["primary"],
        "error_categories": classification["categories"],
        "normalized_error": normalized,
        "error_fingerprint": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
        "diagnostic_error_count": max(len(_ERROR_PATTERN.findall(error)), 1)
        if error
        else 0,
        "unresolved_goal_count": len(goals),
        "unresolved_goals": goals,
        "error_line": line,
        "error_column": column,
        "approx_elaborated_prefix_lines": prefix_lines,
        "approx_elaborated_prefix_chars": len(prefix_text),
        "helper_steps_before_error": len(_HELPER_PATTERN.findall(prefix_text)),
        "proof_lines": len(proof_lines),
        "proof_chars": len(proof),
    }


def formal_score(snapshot: dict[str, Any]) -> list[int]:
    """Return a lexicographic score used only for soft route prioritization."""

    if snapshot.get("success"):
        return [1, 0, 0, 0, 0, 0]
    goals = int(snapshot.get("unresolved_goal_count", 0))
    errors = int(snapshot.get("diagnostic_error_count", 0))
    category = str(snapshot.get("primary_error_category") or "other")
    return [
        0,
        int(snapshot.get("error_line", 0)),
        int(snapshot.get("approx_elaborated_prefix_chars", 0)),
        -goals,
        int(snapshot.get("helper_steps_before_error", 0)),
        _CATEGORY_STAGE.get(category, 1) - errors,
    ]


def compare_formal_progress(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
) -> dict[str, Any]:
    """Conservatively identify concrete progress without prescribing an edit."""

    if previous is None:
        return {
            "made_progress": True,
            "same_normalized_error": False,
            "reasons": ["first_candidate_on_route"],
            "regressions": [],
            "score": formal_score(current),
        }
    same_error = (
        str(previous.get("normalized_error") or "")
        == str(current.get("normalized_error") or "")
    )
    if current.get("success"):
        return {
            "made_progress": True,
            "same_normalized_error": False,
            "reasons": ["kernel_verified_success"],
            "regressions": [],
            "score": formal_score(current),
        }
    reasons: list[str] = []
    regressions: list[str] = []
    previous_goals = int(previous.get("unresolved_goal_count", 0))
    current_goals = int(current.get("unresolved_goal_count", 0))
    if previous_goals and current_goals < previous_goals:
        reasons.append("fewer_unresolved_goals")
    elif current_goals > previous_goals:
        regressions.append("more_unresolved_goals")
    previous_line = int(previous.get("error_line", 0))
    current_line = int(current.get("error_line", 0))
    if current_line > previous_line:
        reasons.append("error_position_moved_forward")
    elif previous_line and current_line and current_line < previous_line:
        regressions.append("error_position_moved_backward")
    previous_prefix = int(previous.get("approx_elaborated_prefix_chars", 0))
    current_prefix = int(current.get("approx_elaborated_prefix_chars", 0))
    if current_prefix > previous_prefix:
        reasons.append("longer_elaborated_prefix")
    previous_helpers = int(previous.get("helper_steps_before_error", 0))
    current_helpers = int(current.get("helper_steps_before_error", 0))
    if current_helpers > previous_helpers and current_line >= previous_line:
        reasons.append("new_helper_steps_before_error")
    previous_errors = int(previous.get("diagnostic_error_count", 0))
    current_errors = int(current.get("diagnostic_error_count", 0))
    if current_errors < previous_errors:
        reasons.append("fewer_compiler_errors")
    previous_category = str(previous.get("primary_error_category") or "other")
    current_category = str(current.get("primary_error_category") or "other")
    if (
        current_category != previous_category
        and _CATEGORY_STAGE.get(current_category, 1)
        > _CATEGORY_STAGE.get(previous_category, 1)
        and current_line >= previous_line
    ):
        reasons.append("meaningful_error_stage_change")
    return {
        # Location and goal-count progress can be real even when normalizing
        # volatile locations makes the remaining diagnostic text identical.
        "made_progress": bool(reasons),
        "same_normalized_error": same_error,
        "reasons": reasons,
        "regressions": regressions,
        "unresolved_goal_delta": current_goals - previous_goals,
        "observed_goals_resolved": max(previous_goals - current_goals, 0),
        "score": formal_score(current),
        "previous_score": formal_score(previous),
    }


def proof_state_fingerprint(
    proof: str | None,
    snapshot: dict[str, Any] | None,
) -> str:
    material = {
        "proof": str(proof or ""),
        "error_fingerprint": (snapshot or {}).get("error_fingerprint"),
        "unresolved_goals": (snapshot or {}).get("unresolved_goals", []),
    }
    rendered = json.dumps(material, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def normalized_query(query: str) -> str:
    return _SPACE_PATTERN.sub(" ", query.strip().lower())


def is_materially_distinct(
    proof: str,
    prior_proofs: list[str],
    *,
    similarity_threshold: float,
) -> tuple[bool, float]:
    """Judge route diversity using the existing proof-edit similarity audit."""

    if not prior_proofs:
        return True, 0.0
    similarities = [
        float(classify_proof_edit(previous, proof).get("line_similarity") or 0.0)
        for previous in prior_proofs
        if previous
    ]
    maximum = max(similarities, default=0.0)
    return maximum < similarity_threshold, maximum


def dynamic_budget_share(remaining: int | None, active_routes: int) -> int | None:
    """Expose a soft, reassignable per-route share without imposing a hard cap."""

    if remaining is None:
        return None
    return int(math.ceil(max(remaining, 0) / max(active_routes, 1)))

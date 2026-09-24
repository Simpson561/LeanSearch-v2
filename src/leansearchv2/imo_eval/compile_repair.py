"""Structured Lean compiler diagnostics and proof-edit analysis.

The functions in this module do not compile Lean and do not change the
``compile_lean`` tool.  They turn the existing compiler result into a stable,
auditable feedback record that can be shown to a model or analyzed offline.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections import Counter
from typing import Any


ERROR_CATEGORIES = (
    "syntax_or_parse",
    "unknown_declaration",
    "type_mismatch",
    "typeclass_inference",
    "rewrite_or_tactic",
    "unsolved_goals",
    "other",
)


_CATEGORY_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "syntax_or_parse": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"unexpected token",
            r"unexpected end of input",
            r"unterminated",
            r"invalid syntax",
            r"parser error",
            r"expected (?:a |an )?(?:token|term|command|identifier)",
            r"declaration has metavariables",
            r"candidate proof must start with `by`",
            r"forbidden Lean bypass token 'command:",
        )
    ),
    "unknown_declaration": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"unknown (?:identifier|constant|declaration|namespace|tactic)",
            r"invalid field notation",
            r"invalid field\b",
            r"unknown parser",
        )
    ),
    "type_mismatch": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"type mismatch",
            r"application type mismatch",
            r"has type[\s\S]{0,800}?but is expected to have type",
            r"function expected at",
            r"type is not known to be inhabited",
            r"invalid argument name",
            r"invalid 'calc' step",
            r"numerals are data in Lean, but the expected type is a proposition",
            r"expected type must not contain free variables",
        )
    ),
    "typeclass_inference": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"failed to synthesize",
            r"failed to infer instance",
            r"typeclass instance problem",
            r"cannot synthesize",
            r"synthesized opaque value",
        )
    ),
    "rewrite_or_tactic": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"tactic [`']?rw[`']? failed",
            r"rewrite tactic failed",
            r"did not find instance of the pattern",
            r"`simp` made no progress",
            r"simp made no progress",
            r"tactic [`'][^`']+[`'] failed",
            r"no goals to be solved",
            r"linarith failed",
            r"omega could not prove",
            r"deterministic\) timeout",
            r"maximum recursion depth has been reached",
            r"tactic `decide` proved that the proposition",
            r"'change' tactic failed",
        )
    ),
    "unsolved_goals": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"unsolved goals?",
            r"declaration uses 'sorry'",
            r"contains metavariables",
            r"goal is not assigned",
            r"candidate proof rejected: forbidden Lean bypass token 'sorry'",
            r"warning: declaration uses [`']sorry[`']",
            r"`exact\?` could not close the goal",
        )
    ),
}


def classify_lean_error(error: str) -> dict[str, Any]:
    """Classify a Lean diagnostic into the requested repair categories.

    ``primary`` follows the first matching diagnostic position. ``categories``
    is multi-label because one compiler call can report several independent
    errors.
    """

    value = str(error or "")
    matches: list[tuple[int, str]] = []
    for category, patterns in _CATEGORY_PATTERNS.items():
        positions = [match.start() for pattern in patterns if (match := pattern.search(value))]
        if positions:
            matches.append((min(positions), category))
    matches.sort(key=lambda item: (item[0], ERROR_CATEGORIES.index(item[1])))
    categories = [category for _, category in matches]
    if not categories:
        categories = ["other"]
    return {
        "primary": categories[0],
        "categories": categories,
    }


_PATH_RE = re.compile(r"/(?:tmp|var/tmp)/[^\s:]+/Main\.lean")
_LOCATION_RE = re.compile(
    r"(?:line\s+\d+,\s*column\s+\d+:\s*)|(?:Main\.lean:\d+:\d+:\s*)",
    re.IGNORECASE,
)
_SPACE_RE = re.compile(r"[ \t]+")


def normalize_lean_error(error: str, *, max_chars: int = 4000) -> str:
    """Remove volatile paths and locations while retaining the proof state."""

    value = _PATH_RE.sub("Main.lean", str(error or ""))
    value = _LOCATION_RE.sub("", value)
    lines = [_SPACE_RE.sub(" ", line.rstrip()) for line in value.splitlines()]
    value = "\n".join(line for line in lines if line.strip()).strip()
    return value[:max_chars]


def error_fingerprint(error: str) -> str:
    normalized = normalize_lean_error(error)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def diagnostic_progress(
    previous_error: str | None,
    current_error: str,
) -> dict[str, Any]:
    """Conservatively determine whether a diagnostic materially changed."""

    current_norm = normalize_lean_error(current_error)
    current_class = classify_lean_error(current_error)
    if previous_error is None:
        return {
            "made_progress": True,
            "same_error": False,
            "reason": "first_failed_compile",
            "primary_category": current_class["primary"],
        }
    previous_norm = normalize_lean_error(previous_error)
    previous_class = classify_lean_error(previous_error)
    same_error = current_norm == previous_norm
    previous_error_count = max(previous_norm.lower().count("error:"), 1)
    current_error_count = max(current_norm.lower().count("error:"), 1)
    category_changed = current_class["primary"] != previous_class["primary"]
    made_progress = (
        not same_error
        and (current_error_count < previous_error_count or category_changed)
    )
    reason = "same_normalized_error" if same_error else (
        "fewer_errors_or_new_stage" if made_progress else "changed_without_clear_progress"
    )
    return {
        "made_progress": made_progress,
        "same_error": same_error,
        "reason": reason,
        "primary_category": current_class["primary"],
        "previous_primary_category": previous_class["primary"],
        "current_error_count": current_error_count,
        "previous_error_count": previous_error_count,
    }


def classify_proof_edit(previous: str | None, current: str) -> dict[str, Any]:
    """Classify successive complete proof submissions by retained line content."""

    if previous is None:
        return {
            "kind": "initial",
            "line_similarity": None,
            "retained_line_ratio": None,
            "changed_lines": None,
        }
    old_lines = [line.rstrip() for line in previous.splitlines() if line.strip()]
    new_lines = [line.rstrip() for line in current.splitlines() if line.strip()]
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks())
    denominator = max(len(old_lines), len(new_lines), 1)
    retained = matched / denominator
    changed = len(old_lines) + len(new_lines) - 2 * matched
    similarity = matcher.ratio()
    if (similarity >= 0.70 and retained >= 0.55) or (
        changed <= 8 and retained >= 0.45
    ):
        kind = "local_patch"
    elif similarity < 0.35 or retained <= 0.35:
        kind = "full_rewrite"
    else:
        kind = "substantial_revision"
    return {
        "kind": kind,
        "line_similarity": similarity,
        "retained_line_ratio": retained,
        "changed_lines": changed,
        "previous_lines": len(old_lines),
        "current_lines": len(new_lines),
    }


def structured_feedback(
    *,
    proof: str,
    result_payload: dict[str, Any],
    previous_error: str | None,
    previous_proof: str | None,
    route_id: int,
    repeat_count: int,
    route_switch: bool,
) -> dict[str, Any]:
    """Build the model-visible structured repair contract for one failure."""

    error = str(result_payload.get("error") or "")
    classification = classify_lean_error(error)
    progress = diagnostic_progress(previous_error, error)
    edit = classify_proof_edit(previous_proof, proof)
    action = "switch_route" if route_switch else "local_patch"
    instruction = (
        "Stop extending the current proof. Start a materially different proof route; "
        "do not copy the failing block verbatim. Previously elaborated ideas may be "
        "reused only after changing the failing mechanism."
        if route_switch
        else
        "Patch only the smallest failing fragment. Preserve declarations and `have` "
        "steps that elaborated before the first diagnostic. Submit the complete proof "
        "body after making that local change."
    )
    return {
        "schema_version": 1,
        "route_id": route_id,
        "action": action,
        "primary_error_category": classification["primary"],
        "error_categories": classification["categories"],
        "error_fingerprint": error_fingerprint(error),
        "same_error_repeat_count": repeat_count,
        "proof_edit_from_previous": edit,
        "proof_state_progress": progress,
        "repair_instruction": instruction,
        "constraints": {
            "preserve_elaborated_prefix": not route_switch,
            "modify_smallest_failing_fragment": not route_switch,
            "must_submit_complete_by_proof": True,
            "forbidden": ["sorry", "admit", "new axiom", "theorem mutation"],
        },
    }


def summarize_error_categories(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(str(row.get("primary_error_category") or "other") for row in rows)
    return {category: counts.get(category, 0) for category in ERROR_CATEGORIES}


def feedback_as_user_message(feedback: dict[str, Any]) -> str:
    return (
        "STRUCTURED_COMPILE_REPAIR\n"
        + json.dumps(feedback, ensure_ascii=False, sort_keys=True)
    )

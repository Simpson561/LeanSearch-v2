from __future__ import annotations

from leansearchv2.imo_eval.compile_repair import (
    classify_lean_error,
    classify_proof_edit,
    diagnostic_progress,
    normalize_lean_error,
    structured_feedback,
)


def test_requested_error_categories_are_recognized() -> None:
    examples = {
        "syntax_or_parse": "unexpected token 'end'; expected term",
        "unknown_declaration": "unknown identifier 'Nat.foo_bar'",
        "type_mismatch": "Type mismatch\n  h\nhas type Nat but is expected to have type Int",
        "typeclass_inference": "failed to synthesize OfNat α 2",
        "rewrite_or_tactic": "tactic 'rw' failed, did not find instance of the pattern",
        "unsolved_goals": "unsolved goals\nx : Nat\n⊢ x = x",
    }
    for expected, diagnostic in examples.items():
        assert classify_lean_error(diagnostic)["primary"] == expected


def test_error_normalization_removes_volatile_path_and_location() -> None:
    left = "/tmp/a/Main.lean:12:4: error: Type mismatch\n  x"
    right = "/tmp/b/Main.lean:99:7: error: Type mismatch\n  x"
    assert normalize_lean_error(left) == normalize_lean_error(right)


def test_proof_edit_distinguishes_patch_and_rewrite() -> None:
    original = "by\n  have h : x = x := by rfl\n  exact h"
    patch = "by\n  have h : x = x := by simp\n  exact h"
    rewrite = "by\n  omega"
    assert classify_proof_edit(original, patch)["kind"] == "local_patch"
    assert classify_proof_edit(original, rewrite)["kind"] == "full_rewrite"


def test_repeated_diagnostic_is_no_progress_and_switches_route() -> None:
    error = "line 3, column 2: error: unsolved goals\n⊢ x = y"
    progress = diagnostic_progress(error, error)
    assert progress["same_error"] is True
    assert progress["made_progress"] is False
    feedback = structured_feedback(
        proof="by\n  simp",
        result_payload={"error": error, "success": False},
        previous_error=error,
        previous_proof="by\n  rfl",
        route_id=2,
        repeat_count=2,
        route_switch=True,
    )
    assert feedback["action"] == "switch_route"
    assert feedback["primary_error_category"] == "unsolved_goals"
    assert feedback["constraints"]["preserve_elaborated_prefix"] is False

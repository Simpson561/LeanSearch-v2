from __future__ import annotations

from pathlib import Path

from leansearchv2.lean_imo_eval.benchmark import (
    EXPECTED_TEST_SHA256,
    PILOT_PROBLEM_IDS,
    dataset_manifest,
    load_lean_imo_basic,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "data/lean_imo_bench/superhuman-96fa-basic-solutions-25"


def test_pinned_dataset_identity_and_proof_free_rows() -> None:
    identity = dataset_manifest(DATASET)
    problems = load_lean_imo_basic(DATASET, "test")
    assert identity["test_jsonl_sha256"] == EXPECTED_TEST_SHA256
    assert identity["problem_count"] == len(problems) == 25
    assert all(problem.formal_statement.rstrip().endswith(":= sorry") for problem in problems)
    assert all("solution" not in problem.informal_statement.lower() for problem in problems)


def test_timeout_pilot_is_fixed_and_represents_geometry() -> None:
    pilot = load_lean_imo_basic(DATASET, "timeout_pilot")
    assert tuple(problem.problem_id for problem in pilot) == PILOT_PROBLEM_IDS
    assert all(problem.split == "timeout_pilot" for problem in pilot)
    assert pilot[-1].category == "Geometry"

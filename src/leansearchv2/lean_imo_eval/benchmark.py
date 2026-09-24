"""Load the pinned, proof-free LEAN-IMO-Bench published Basic subset."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from leansearchv2.minif2f_eval.artifacts import canonical_json_hash
from leansearchv2.minif2f_eval.schema import MiniF2FProblem


EXPECTED_UPSTREAM_COMMIT = "96fa6c4cc3a9bb7450ee7b6773b659d3a030dace"
EXPECTED_TEST_SHA256 = "b48f8375102ec73f6f5808729926ce55be3d865f18b70714756de6faa43c9958"
EXPECTED_PROBLEM_COUNT = 25
PILOT_PROBLEM_IDS = (
    "PBBasic001",  # algebra, IMO-easy
    "PBBasic006",  # algebra, IMO-medium
    "PBBasic012",  # combinatorics, IMO-medium, custom structures
    "PBBasic016",  # combinatorics, pre-IMO, custom inductive definitions
    "PBBasic024",  # number theory, IMO-medium
    "PBBasic027",  # geometry, the sole published Basic geometry problem
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_source_manifest(root: Path) -> dict[str, Any]:
    path = root / "manifest.json"
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"dataset manifest must be an object: {path}")
    if value.get("upstream_commit") != EXPECTED_UPSTREAM_COMMIT:
        raise ValueError("LEAN-IMO upstream commit differs from the pinned revision")
    if value.get("problem_count") != EXPECTED_PROBLEM_COUNT:
        raise ValueError("LEAN-IMO Basic published-solution count differs from 25")
    if value.get("reference_solution_proofs_in_test_jsonl") is not False:
        raise ValueError("LEAN-IMO test JSONL proof-exclusion attestation is missing")
    return value


def dataset_manifest(root: str | Path) -> dict[str, Any]:
    """Return a compact identity for the exact public 25-problem test set."""

    dataset_root = Path(root)
    source = _load_source_manifest(dataset_root)
    test_path = dataset_root / "test.jsonl"
    test_sha = _sha256(test_path)
    if test_sha != EXPECTED_TEST_SHA256:
        raise ValueError(f"LEAN-IMO test.jsonl hash drift: {test_sha}")
    problem_ids = source.get("problem_ids")
    if not isinstance(problem_ids, list) or len(problem_ids) != EXPECTED_PROBLEM_COUNT:
        raise ValueError("LEAN-IMO manifest has invalid problem_ids")
    return {
        "schema_version": 1,
        "status": "PINNED_PROOF_FREE_DATASET",
        "dataset": source.get("dataset"),
        "upstream_commit": EXPECTED_UPSTREAM_COMMIT,
        "problem_count": EXPECTED_PROBLEM_COUNT,
        "problem_ids": problem_ids,
        "problem_ids_sha256": canonical_json_hash(problem_ids),
        "test_jsonl_sha256": test_sha,
        "source_manifest_sha256": _sha256(dataset_root / "manifest.json"),
        "prepared_preflight_sha256": source["prepared_statements_preflight"]["sha256"],
        "reference_solution_proofs_materialized": False,
    }


def _required_string(row: dict[str, Any], field: str, location: str) -> str:
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a nonempty string at {location}")
    return value


def load_lean_imo_basic(root: str | Path, split: str) -> list[MiniF2FProblem]:
    """Load either the full test set or the fixed representative timeout pilot."""

    if split not in {"test", "timeout_pilot"}:
        raise ValueError("split must be test or timeout_pilot")
    dataset_root = Path(root)
    identity = dataset_manifest(dataset_root)
    rows: list[MiniF2FProblem] = []
    seen: set[str] = set()
    with (dataset_root / "test.jsonl").open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"test.jsonl:{line_number} must be an object")
            location = f"test.jsonl:{line_number}"
            problem_id = _required_string(value, "id", location)
            if problem_id in seen:
                raise ValueError(f"duplicate LEAN-IMO problem id: {problem_id}")
            seen.add(problem_id)
            if value.get("split") != "test":
                raise ValueError(f"unexpected split for {problem_id}")
            formal = _required_string(value, "formal_statement", location)
            if formal.count("sorry") != 1 or not formal.rstrip().endswith(":= sorry"):
                raise ValueError(f"proof-free placeholder contract failed for {problem_id}")
            rows.append(
                MiniF2FProblem(
                    problem_id=problem_id,
                    split="test",
                    formal_statement=formal,
                    header=_required_string(value, "header", location),
                    informal_statement=_required_string(value, "informal_stmt", location),
                    source_index=int(value.get("source_index", line_number - 1)),
                    category=_required_string(value, "category", location),
                )
            )
    if len(rows) != identity["problem_count"]:
        raise ValueError(f"expected 25 LEAN-IMO rows, found {len(rows)}")
    if [row.problem_id for row in rows] != identity["problem_ids"]:
        raise ValueError("LEAN-IMO row order differs from the pinned manifest")
    if split == "test":
        return rows
    by_id = {row.problem_id: row for row in rows}
    if set(PILOT_PROBLEM_IDS) - set(by_id):
        raise ValueError("timeout pilot selection is absent from the pinned dataset")
    return [replace(by_id[problem_id], split="timeout_pilot") for problem_id in PILOT_PROBLEM_IDS]

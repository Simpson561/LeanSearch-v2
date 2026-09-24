"""Staged, resumable MiniF2F execution with a fail-closed test freeze gate."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .artifacts import AtomicArtifactStore, TrajectoryStore, canonical_json_hash
from .benchmark import load_minif2f, validation_manifest
from .metrics import (
    PASS_K_VALUES,
    aggregate_per_problem,
    paired_bootstrap_ci,
    paired_rescue_loss,
    pass_at_k,
)
from .fingerprint import current_execution_fingerprint
from .prompts import SYSTEM_PROMPT, tools_for_system
from .schema import MiniF2FProblem, ProtocolConfig, TrajectoryRecord, record_key
from .trajectory import sample_seed


SYSTEMS = (
    "compiler_only",
    "compiler_plus_standard_query",
    "compiler_plus_graph_query",
)


def _counterbalanced_systems(sample_index: int) -> tuple[str, ...]:
    offset = sample_index % len(SYSTEMS)
    return SYSTEMS[offset:] + SYSTEMS[:offset]


@dataclass(frozen=True)
class StageSpec:
    name: str
    split: str
    problem_count: int | None
    samples_per_problem: int
    predecessor: str | None = None
    requires_frozen_config: bool = False


STAGES: dict[str, StageSpec] = {
    "smoke": StageSpec("smoke", "valid", 5, 4),
    "valid_20_pass16": StageSpec(
        "valid_20_pass16", "valid", 20, 16, predecessor="smoke"
    ),
    "valid_50_pass32": StageSpec(
        "valid_50_pass32", "valid", 50, 32, predecessor="smoke"
    ),
    "valid_full_pass128": StageSpec(
        "valid_full_pass128", "valid", None, 128, predecessor="valid_50_pass32"
    ),
    "test_pass128": StageSpec(
        "test_pass128",
        "test",
        None,
        128,
        requires_frozen_config=True,
    ),
}


class StageContractError(RuntimeError):
    """Raised when stage ordering, identity, or cardinality is invalid."""


class FreezeGateError(StageContractError):
    """Raised before any test rows are read when the freeze gate is invalid."""


class IncompleteStageError(StageContractError):
    """Raised after persisting a summary for incomplete infrastructure work."""


AttemptCallable = Callable[
    [MiniF2FProblem, str, int, int], Awaitable[TrajectoryRecord]
]


def protocol_hash(protocol: ProtocolConfig) -> str:
    return canonical_json_hash(protocol.to_dict())


def stage_spec(name: str) -> StageSpec:
    try:
        return STAGES[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown MiniF2F stage {name!r}; expected one of: {', '.join(STAGES)}"
        ) from exc


def _stage_dir(root: Path, spec: StageSpec, config_hash: str) -> Path:
    return root / "stages" / spec.name / config_hash


def _trajectory_path(root: Path, spec: StageSpec, config_hash: str) -> Path:
    return _stage_dir(root, spec, config_hash) / "trajectories.jsonl"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise StageContractError(f"artifact must be a JSON object: {path}")
    return value


def _plain_json(value: Any) -> Any:
    """Normalize tuples and other JSON-compatible containers to disk form."""

    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def write_protocol_artifact(
    protocol: ProtocolConfig, artifact_root: str | Path
) -> dict[str, Any]:
    """Write the mutable validation protocol and its content identity."""

    root = Path(artifact_root)
    payload = {
        "schema_version": 1,
        "status": "MUTABLE_VALIDATION_PROTOCOL",
        "protocol_hash": protocol_hash(protocol),
        "protocol": protocol.to_dict(),
        "execution_fingerprint": protocol.execution_fingerprint,
        "prompt": SYSTEM_PROMPT,
        "tool_definitions": {
            system: tools_for_system(system) for system in SYSTEMS
        },
        "metric_definitions": {
            "pass_at_k": (
                "fraction of problems with a compiler-verified success among "
                "deterministic sample indices [0,k)"
            ),
            "paired_unit": "split/problem_id/sample_index with identical seeds",
            "retrieved_usage": "textual_identifier_match heuristic",
        },
    }
    normalized = _plain_json(payload)
    AtomicArtifactStore(root).write_json("protocol.json", normalized)
    return normalized


def build_prefreeze_audit(
    *,
    dataset_root: str | Path,
    artifact_root: str | Path,
    model_path: str | Path | None = None,
    extra_identity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write an audit without parsing or materializing any test examples."""

    dataset = validation_manifest(dataset_root)
    model: dict[str, Any] = {"path": str(model_path) if model_path else None}
    if model_path is not None:
        path = Path(model_path)
        model["exists"] = path.exists()
        if path.exists():
            model["files"] = [
                {
                    "path": candidate.relative_to(path).as_posix(),
                    "size_bytes": candidate.stat().st_size,
                }
                for candidate in sorted(path.glob("*.json"))
                if candidate.is_file()
            ]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        ).stdout.strip()
    except OSError:
        head = ""
    payload = {
        "schema_version": 1,
        "status": "PASSED_PREFREEZE_AUDIT",
        "created_at": _utc_now(),
        "test_rows_materialized": False,
        "dataset": dataset,
        "model": model,
        "code": {"git_head": head or None},
        "identity": dict(extra_identity or {}),
    }
    AtomicArtifactStore(artifact_root).write_json(
        "benchmark_model_audit.json", payload
    )
    return payload


def _select_problems(dataset_root: str | Path, spec: StageSpec) -> list[MiniF2FProblem]:
    problems = load_minif2f(dataset_root, spec.split)
    if spec.problem_count is None:
        return problems
    if len(problems) < spec.problem_count:
        raise StageContractError(
            f"stage {spec.name} needs {spec.problem_count} problems, found {len(problems)}"
        )
    return problems[: spec.problem_count]


def _expected_keys(
    spec: StageSpec,
    problems: Sequence[MiniF2FProblem],
    config_hash: str,
) -> set[tuple[str, str, str, str, int, str]]:
    return {
        (spec.name, spec.split, problem.problem_id, system, sample, config_hash)
        for problem in problems
        for system in SYSTEMS
        for sample in range(spec.samples_per_problem)
    }


def _completion_from_records(
    *,
    spec: StageSpec,
    problems: Sequence[MiniF2FProblem],
    config_hash: str,
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    expected = _expected_keys(spec, problems, config_hash)
    actual_records = {record_key(record): record for record in records}
    actual = set(actual_records)
    extras = sorted(actual - expected)
    infrastructure = sorted(
        record_key(record)
        for record in records
        if record.get("status") == "infrastructure_error"
    )
    records_by_group: dict[tuple[str, str], dict[int, Mapping[str, Any]]] = {}
    for key, record in actual_records.items():
        if key in expected:
            records_by_group.setdefault((key[2], key[3]), {})[key[4]] = record

    unresolved_missing: list[tuple[str, str, str, str, int, str]] = []
    early_stopped_missing: list[tuple[str, str, str, str, int, str]] = []
    invalid_groups: list[dict[str, Any]] = []
    early_stopped_groups = 0
    for problem in problems:
        for system in SYSTEMS:
            group_records = records_by_group.get((problem.problem_id, system), {})
            indices = sorted(group_records)
            contiguous = indices == list(range(len(indices)))
            all_complete = all(
                record.get("status") == "complete"
                for record in group_records.values()
            )
            full = contiguous and len(indices) == spec.samples_per_problem
            terminal_success = bool(
                indices
                and all_complete
                and group_records[indices[-1]].get("success")
            )
            group_complete = all_complete and (full or (contiguous and terminal_success))
            if contiguous and terminal_success and not full:
                early_stopped_groups += 1

            group_missing = [
                (
                    spec.name,
                    spec.split,
                    problem.problem_id,
                    system,
                    sample_index,
                    config_hash,
                )
                for sample_index in range(spec.samples_per_problem)
                if sample_index not in group_records
            ]
            if group_complete:
                early_stopped_missing.extend(group_missing)
            else:
                unresolved_missing.extend(group_missing)
                if not contiguous or (indices and all_complete and not full):
                    invalid_groups.append(
                        {
                            "problem_id": problem.problem_id,
                            "system": system,
                            "sample_indices": indices,
                            "reason": (
                                "noncontiguous_sample_indices"
                                if not contiguous
                                else "partial_prefix_without_terminal_success"
                            ),
                        }
                    )
    return {
        "expected_trajectories": len(expected),
        "recorded_trajectories": len(actual),
        "missing_count": len(unresolved_missing),
        "early_stopped_trajectory_count": len(early_stopped_missing),
        "early_stopped_group_count": early_stopped_groups,
        "extra_count": len(extras),
        "infrastructure_error_count": len(infrastructure),
        "missing_keys": [list(key) for key in unresolved_missing[:100]],
        "early_stopped_keys": [list(key) for key in early_stopped_missing[:100]],
        "extra_keys": [list(key) for key in extras[:100]],
        "infrastructure_error_keys": [list(key) for key in infrastructure[:100]],
        "invalid_groups": invalid_groups[:100],
        "complete": (
            not unresolved_missing
            and not extras
            and not infrastructure
            and not invalid_groups
        ),
    }


def _load_stage_records(
    root: Path, spec: StageSpec, config_hash: str
) -> list[dict[str, Any]]:
    return TrajectoryStore(
        _trajectory_path(root, spec, config_hash), config_hash
    ).records


def _smoke_readiness(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    # The compiler itself is exercised independently by ``tool-smoke``.  This
    # trajectory-level gate checks that native tool generation reaches a real
    # Lean invocation for a large majority of samples.  A small fraction of
    # difficult problems can legitimately exhaust the generation limit while
    # constructing the JSON tool arguments; those are proof failures (and stay
    # failures in pass@k), not an integration outage.
    minimum_compiler_coverage = 0.85
    minimum_query_coverage = 0.50
    total = len(records)
    query_records = [
        record for record in records if record["system"] != "compiler_only"
    ]
    def exercised_compiler(record: Mapping[str, Any]) -> bool:
        return any(
            event.get("type") == "compiler"
            and (event.get("result") or {}).get("failure_kind")
            not in {None, "configuration", "infrastructure"}
            for event in record.get("events", [])
        )

    def exercised_query(record: Mapping[str, Any]) -> bool:
        return any(
            event.get("type") == "query"
            and (event.get("result") or {}).get("error") is None
            and (event.get("result") or {}).get("failure_kind", "none") == "none"
            for event in record.get("events", [])
        )

    compiler_coverage = (
        sum(int(exercised_compiler(record)) for record in records) / total
        if total
        else 0.0
    )
    query_coverage = (
        sum(int(exercised_query(record)) for record in query_records)
        / len(query_records)
        if query_records
        else 0.0
    )
    passed = (
        compiler_coverage >= minimum_compiler_coverage
        and query_coverage >= minimum_query_coverage
    )
    return {
        "status": "PASSED" if passed else "FAILED",
        "compiler_call_coverage": compiler_coverage,
        "minimum_compiler_call_coverage": minimum_compiler_coverage,
        "query_call_coverage": query_coverage,
        "minimum_query_call_coverage": minimum_query_coverage,
        "requires_problem_success": False,
    }


def require_completed_predecessor(
    *,
    dataset_root: str | Path,
    artifact_root: str | Path,
    protocol: ProtocolConfig,
    predecessor: str,
) -> None:
    spec = stage_spec(predecessor)
    problems = _select_problems(dataset_root, spec)
    hashed = protocol_hash(protocol)
    records = _load_stage_records(Path(artifact_root), spec, hashed)
    completion = _completion_from_records(
        spec=spec, problems=problems, config_hash=hashed, records=records
    )
    if not completion["complete"]:
        raise StageContractError(
            f"stage {predecessor} must be complete for protocol {hashed} before continuing"
        )
    if spec.name == "smoke" and _smoke_readiness(records)["status"] != "PASSED":
        raise StageContractError(
            f"stage {predecessor} completed rows but failed the tool-readiness gate"
        )


def _validate_frozen_payload(payload: Mapping[str, Any]) -> ProtocolConfig:
    required = {"frozen_config_hash", "protocol_hash", "protocol", "identity", "dataset"}
    missing = sorted(required - set(payload))
    if missing:
        raise FreezeGateError(f"frozen config is missing fields: {', '.join(missing)}")
    material = {
        key: value
        for key, value in payload.items()
        if key not in {"frozen_config_hash", "created_at"}
    }
    expected = canonical_json_hash(material)
    if payload["frozen_config_hash"] != expected:
        raise FreezeGateError("frozen config content hash does not match its payload")
    protocol = ProtocolConfig.from_dict(payload["protocol"])
    if protocol_hash(protocol) != payload["protocol_hash"]:
        raise FreezeGateError("frozen protocol hash drift detected")
    return protocol


def load_frozen_test_config(path: str | Path) -> tuple[ProtocolConfig, dict[str, Any]]:
    target = Path(path)
    if not target.is_file():
        raise FreezeGateError(f"test stage requires frozen config: {target}")
    payload = _load_json(target)
    return _validate_frozen_payload(payload), payload


def freeze_test_config(
    *,
    dataset_root: str | Path,
    artifact_root: str | Path,
    protocol: ProtocolConfig,
    identity: Mapping[str, Any],
    require_pinned_dataset: bool = True,
) -> dict[str, Any]:
    """Freeze validation-selected settings without reading test split rows."""

    required_identity = {"model", "benchmark", "lean", "retrieval", "code", "hardware"}
    missing_identity = sorted(required_identity - set(identity))
    if missing_identity:
        raise FreezeGateError(
            "freeze identity is missing sections: " + ", ".join(missing_identity)
        )
    for predecessor in ("smoke", "valid_50_pass32"):
        require_completed_predecessor(
            dataset_root=dataset_root,
            artifact_root=artifact_root,
            protocol=protocol,
            predecessor=predecessor,
        )
    dataset = validation_manifest(dataset_root)
    if dataset["test_rows_materialized"]:
        raise FreezeGateError("pre-freeze dataset manifest materialized test rows")
    if require_pinned_dataset:
        test_sources = dataset["splits"]["test_source_attestation"]["source_files"]
        test_count = sum(int(source["row_count_from_metadata"]) for source in test_sources)
        if not dataset.get("revision_attested"):
            raise FreezeGateError("MiniF2F dataset revision/checksums are not attested")
        if dataset["splits"]["valid"]["count"] != 244 or test_count != 244:
            raise FreezeGateError(
                f"expected pinned MiniF2F 244/244 rows, got "
                f"{dataset['splits']['valid']['count']}/{test_count}"
            )
    material: dict[str, Any] = {
        "schema_version": 2,
        "status": "FROZEN_FOR_TEST",
        "protocol_hash": protocol_hash(protocol),
        "protocol": protocol.to_dict(),
        "identity": dict(identity),
        "dataset": dataset,
        "test_rows_materialized_during_freeze": False,
    }
    payload = {**material, "created_at": _utc_now()}
    payload["frozen_config_hash"] = canonical_json_hash(material)
    normalized = _plain_json(payload)
    target = Path(artifact_root) / "frozen_test_config.json"
    if target.is_file():
        existing = _load_json(target)
        _validate_frozen_payload(existing)
        if existing["frozen_config_hash"] != normalized["frozen_config_hash"]:
            raise FreezeGateError(
                "a different frozen test config already exists; refusing to overwrite it"
            )
        return existing
    AtomicArtifactStore(artifact_root).write_json("frozen_test_config.json", normalized)
    return normalized


def _validate_record_identity(
    record: TrajectoryRecord,
    *,
    spec: StageSpec,
    problem: MiniF2FProblem,
    system: str,
    sample_index: int,
    config_hash: str,
    seed: int,
) -> None:
    expected = (
        spec.name,
        spec.split,
        problem.problem_id,
        system,
        sample_index,
        config_hash,
    )
    if record_key(record) != expected:
        raise StageContractError(
            f"attempt returned trajectory key {record_key(record)!r}, expected {expected!r}"
        )
    if record.seed != seed:
        raise StageContractError(
            f"attempt returned seed {record.seed}, expected {seed} for {expected!r}"
        )


def _exception_record(
    *,
    spec: StageSpec,
    problem: MiniF2FProblem,
    system: str,
    sample_index: int,
    config_hash: str,
    seed: int,
    error: BaseException,
) -> TrajectoryRecord:
    message = f"{type(error).__name__}: {error}"
    return TrajectoryRecord(
        stage=spec.name,
        split=spec.split,
        problem_id=problem.problem_id,
        system=system,
        sample_index=sample_index,
        config_hash=config_hash,
        seed=seed,
        status="infrastructure_error",
        success=False,
        final_proof="",
        final_error=message,
        compiler_calls=0,
        query_calls=0,
        timed_out=False,
        retrieved_results=[],
        events=[{"type": "runner_exception", "error": message}],
    )


def summarize_stage(
    *,
    spec: StageSpec,
    protocol: ProtocolConfig,
    problems: Sequence[MiniF2FProblem],
    records: Sequence[Mapping[str, Any]],
    execution_config_hash: str | None = None,
) -> dict[str, Any]:
    hashed = protocol_hash(protocol)
    effective_hash = execution_config_hash or hashed
    problem_ids = [problem.problem_id for problem in problems]
    completion = _completion_from_records(
        spec=spec, problems=problems, config_hash=effective_hash, records=records
    )
    summary: dict[str, Any] = {
        "schema_version": 1,
        "stage": spec.name,
        "split": spec.split,
        "protocol_hash": hashed,
        "execution_config_hash": effective_hash,
        "problem_count": len(problems),
        "problem_ids": problem_ids,
        "problem_ids_sha256": canonical_json_hash(problem_ids),
        "samples_per_problem": spec.samples_per_problem,
        "systems": list(SYSTEMS),
        "completion": completion,
        "status": (
            "PENDING_REVERIFICATION"
            if completion["complete"] and spec.requires_frozen_config
            else "PASSED"
            if completion["complete"]
            else "INCOMPLETE"
        ),
        "metrics": {},
        "paired": {},
    }
    if not completion["complete"]:
        return summary
    if spec.requires_frozen_config:
        summary["finalization"] = {
            "state": "PENDING_REVERIFICATION",
            "terminal": False,
            "phase": "reverification",
            "reverification_status": "NOT_RUN",
            "analysis_status": "NOT_RUN",
            "retryable": True,
            "error": None,
        }
    by_system = {
        system: sorted(
            (record for record in records if record["system"] == system),
            key=lambda record: (record["problem_id"], record["sample_index"]),
        )
        for system in SYSTEMS
    }
    for system, system_records in by_system.items():
        pass_metrics = {
            str(k): pass_at_k(system_records, k)
            for k in PASS_K_VALUES
            if k <= spec.samples_per_problem
        }
        per_problem = aggregate_per_problem(system_records)
        records_by_problem_sample = {
            (str(row["problem_id"]), int(row["sample_index"])): row
            for row in system_records
        }
        for problem_id, row in per_problem.items():
            first_success = row["first_success_sample_index"]
            row["first_success_proof_sha256"] = (
                hashlib.sha256(
                    str(
                        records_by_problem_sample[(problem_id, first_success)][
                            "final_proof"
                        ]
                    ).encode("utf-8")
                ).hexdigest()
                if first_success is not None
                else None
            )
        summary["metrics"][system] = {
            "pass_at_k": pass_metrics,
            "per_problem": per_problem,
            "total_compiler_calls": sum(row["compiler_calls"] for row in system_records),
            "total_query_calls": sum(row["query_calls"] for row in system_records),
            "total_model_calls": sum(row["model_calls"] for row in system_records),
            "timeout_count": sum(bool(row["timed_out"]) for row in system_records),
        }
    if spec.name == "smoke":
        summary["readiness"] = _smoke_readiness(records)
        if summary["readiness"]["status"] != "PASSED":
            summary["status"] = "FAILED_READINESS"
    pairs = (
        ("compiler_to_standard", "compiler_only", "compiler_plus_standard_query"),
        (
            "standard_to_graph",
            "compiler_plus_standard_query",
            "compiler_plus_graph_query",
        ),
    )
    for label, reference, candidate in pairs:
        summary["paired"][label] = {}
        for k in PASS_K_VALUES:
            if k > spec.samples_per_problem:
                continue
            summary["paired"][label][str(k)] = {
                "rescue_loss": paired_rescue_loss(
                    by_system[reference], by_system[candidate], k=k
                ),
                "bootstrap": paired_bootstrap_ci(
                    by_system[reference],
                    by_system[candidate],
                    k=k,
                    n_resamples=protocol.bootstrap_resamples,
                    seed=protocol.bootstrap_seed,
                ),
            }
    return summary


def _write_stage_summary(
    root: Path,
    spec: StageSpec,
    hashed: str,
    summary: Mapping[str, Any],
) -> None:
    store = AtomicArtifactStore(root)
    store.write_json(
        Path("stages") / spec.name / hashed / "summary.json", dict(summary)
    )
    if spec.name == "smoke":
        store.write_json("smoke_summary.json", dict(summary))
    elif spec.split == "valid":
        valid_path = root / "valid_summary.json"
        current: dict[str, Any] = {
            "schema_version": 1,
            "protocol_hash": hashed,
            "stages": {},
        }
        if valid_path.is_file():
            existing = _load_json(valid_path)
            if existing.get("protocol_hash") != hashed:
                existing = current
            current = existing
        current.setdefault("stages", {})[spec.name] = dict(summary)
        store.write_json("valid_summary.json", current)


async def run_stage(
    *,
    dataset_root: str | Path,
    artifact_root: str | Path,
    protocol: ProtocolConfig,
    stage_name: str,
    attempt: AttemptCallable,
    max_concurrency: int = 1,
    frozen_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute or exactly resume one stage and persist every final attempt."""

    if type(max_concurrency) is not int or max_concurrency < 1:
        raise ValueError("max_concurrency must be a positive integer")
    spec = stage_spec(stage_name)
    hashed = protocol_hash(protocol)
    execution_hash = hashed

    # This gate deliberately precedes _select_problems, the first operation
    # capable of materializing test rows.
    if spec.requires_frozen_config:
        if frozen_config_path is None:
            raise FreezeGateError("test_pass128 requires --frozen-config")
        frozen_protocol, frozen_payload = load_frozen_test_config(frozen_config_path)
        if protocol.execution_fingerprint != current_execution_fingerprint():
            raise FreezeGateError(
                "test evaluator fingerprint differs from current source"
            )
        if protocol_hash(frozen_protocol) != hashed:
            raise FreezeGateError("test protocol differs from frozen protocol")
        current_dataset = validation_manifest(dataset_root)
        if current_dataset != frozen_payload["dataset"]:
            raise FreezeGateError(
                "benchmark identity drifted after freeze; refusing to read test rows"
            )
        execution_hash = str(frozen_payload["frozen_config_hash"])
    elif spec.predecessor is not None:
        require_completed_predecessor(
            dataset_root=dataset_root,
            artifact_root=artifact_root,
            protocol=protocol,
            predecessor=spec.predecessor,
        )

    problems = _select_problems(dataset_root, spec)
    root = Path(artifact_root)
    store = TrajectoryStore(
        _trajectory_path(root, spec, execution_hash), execution_hash
    )
    expected = _expected_keys(spec, problems, execution_hash)
    existing = {record_key(record): record for record in store.records}
    extras = set(existing) - expected
    if extras:
        raise StageContractError(
            f"trajectory store contains {len(extras)} unexpected keys for {stage_name}"
        )
    existing_by_group: dict[
        tuple[str, str], dict[int, Mapping[str, Any]]
    ] = {}
    for key, record in existing.items():
        existing_by_group.setdefault((key[2], key[3]), {})[key[4]] = record
    jobs: list[tuple[MiniF2FProblem, str, int]] = []
    for problem in problems:
        for system in SYSTEMS:
            group = existing_by_group.get((problem.problem_id, system), {})
            indices = sorted(group)
            if indices != list(range(len(indices))):
                raise StageContractError(
                    "trajectory store contains noncontiguous sample indices for "
                    f"{problem.problem_id}/{system}: {indices}"
                )
            completed_successes = [
                index
                for index, record in group.items()
                if record.get("status") == "complete" and record.get("success")
            ]
            first_pending = next(
                (
                    index
                    for index in indices
                    if group[index].get("status") != "complete"
                ),
                len(indices),
            )
            if any(index > first_pending for index in indices):
                raise StageContractError(
                    "trajectory store contains records after an incomplete sample for "
                    f"{problem.problem_id}/{system}: {indices}"
                )
            if completed_successes:
                # Existing legacy full-budget artifacts may contain attempts
                # after the first success.  They remain valid and immutable;
                # resume never schedules any additional tail.
                if (
                    len(indices) < spec.samples_per_problem
                    and not group[indices[-1]].get("success")
                ):
                    raise StageContractError(
                        "trajectory store contains a partial prefix with records after "
                        f"its success for {problem.problem_id}/{system}: {indices}"
                    )
                continue
            if first_pending < spec.samples_per_problem:
                jobs.append((problem, system, first_pending))

    queue: asyncio.Queue[tuple[MiniF2FProblem, str, int] | None] = asyncio.Queue()
    for job in jobs:
        queue.put_nowait(job)
    for _ in range(min(max_concurrency, max(1, len(jobs)))):
        queue.put_nowait(None)

    async def worker() -> None:
        while True:
            job = await queue.get()
            try:
                if job is None:
                    return
                problem, system, first_sample_index = job
                for sample_index in range(
                    first_sample_index, spec.samples_per_problem
                ):
                    seed = sample_seed(protocol.base_seed, problem.problem_id, sample_index)
                    final: TrajectoryRecord | None = None
                    for retry in range(protocol.infrastructure_retries + 1):
                        try:
                            record = await attempt(problem, system, sample_index, seed)
                        except Exception as exc:
                            record = _exception_record(
                                spec=spec,
                                problem=problem,
                                system=system,
                                sample_index=sample_index,
                                config_hash=hashed,
                                seed=seed,
                                error=exc,
                            )
                        _validate_record_identity(
                            record,
                            spec=spec,
                            problem=problem,
                            system=system,
                            sample_index=sample_index,
                            config_hash=hashed,
                            seed=seed,
                        )
                        final = record
                        if record.status == "complete":
                            break
                        if retry >= protocol.infrastructure_retries:
                            break
                    assert final is not None
                    if execution_hash != hashed:
                        final = replace(final, config_hash=execution_hash)
                    # Persistence is the early-stop commit point: no later
                    # index in this problem/system chain is invoked after a
                    # successful complete record has been durably appended.
                    store.append(final)
                    if final.status != "complete" or final.success:
                        break
            finally:
                queue.task_done()

    worker_count = min(max_concurrency, max(1, len(jobs)))
    workers = [asyncio.create_task(worker()) for _ in range(worker_count)]
    try:
        await asyncio.gather(*workers)
    except BaseException:
        for task in workers:
            task.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        raise

    records = store.records
    summary = summarize_stage(
        spec=spec,
        protocol=protocol,
        problems=problems,
        records=records,
        execution_config_hash=execution_hash,
    )
    # A complete frozen test stage is only a predecessor for finalization.
    # Publish that predecessor on its first completion, but never overwrite an
    # existing immutable terminal mirror when the stage is resumed.
    pending_frozen_test = (
        spec.requires_frozen_config
        and summary["status"] == "PENDING_REVERIFICATION"
    )
    terminal_canonical_exists = (root / "test_summary.json").is_file()
    if not pending_frozen_test or not terminal_canonical_exists:
        _write_stage_summary(root, spec, execution_hash, summary)
    if not summary["completion"]["complete"]:
        raise IncompleteStageError(
            f"stage {stage_name} is incomplete: {summary['completion']}"
        )
    expected_status = (
        "PENDING_REVERIFICATION" if spec.requires_frozen_config else "PASSED"
    )
    if summary["status"] != expected_status:
        raise StageContractError(
            f"stage {stage_name} failed readiness: {summary.get('readiness')}"
        )
    return summary


def _failure_category(record: Mapping[str, Any]) -> str:
    if record["status"] == "infrastructure_error":
        return "infrastructure"
    if record["timed_out"]:
        return "timeout"
    error = str(record.get("final_error") or "").lower()
    if "syntax" in error or "unexpected token" in error or "parser" in error:
        return "syntax"
    if "unknown constant" in error or "unknown identifier" in error:
        return "missing_lemma_or_name"
    if "tactic" in error or "unsolved goals" in error:
        return "tactic_or_unsolved_goal"
    if "budget" in error:
        return "budget_exhausted"
    if not error:
        return "model_stopped"
    return "proof_failure"


def write_analysis_artifacts(
    root: str | Path,
    spec: StageSpec,
    protocol: ProtocolConfig,
    records: Sequence[Mapping[str, Any]],
    execution_config_hash: str | None = None,
) -> dict[str, Any]:
    """Regenerate deterministic per-problem, proof, error, and report files."""

    artifact_root = Path(root)
    hashed = protocol_hash(protocol)
    effective_hash = execution_config_hash or hashed
    by_system = {
        system: sorted(
            (record for record in records if record["system"] == system),
            key=lambda record: (record["problem_id"], record["sample_index"]),
        )
        for system in SYSTEMS
    }
    per_problem_rows: list[dict[str, Any]] = []
    for system in SYSTEMS:
        aggregate = aggregate_per_problem(by_system[system])
        for problem_id, payload in sorted(aggregate.items()):
            per_problem_rows.append({"system": system, **payload})
            successes = [
                row
                for row in by_system[system]
                if row["problem_id"] == problem_id and row["success"]
            ]
            if successes:
                first = min(successes, key=lambda row: row["sample_index"])
                proof_payload = {
                    "stage": spec.name,
                    "split": spec.split,
                    "problem_id": problem_id,
                    "system": system,
                    "sample_index": first["sample_index"],
                    "seed": first["seed"],
                    "protocol_hash": hashed,
                    "execution_config_hash": effective_hash,
                    "proof": first["final_proof"],
                }
                AtomicArtifactStore(artifact_root).write_json(
                    Path("successful_proofs") / system / f"{problem_id}.json",
                    proof_payload,
                )
    _atomic_write_text(
        artifact_root / "test_per_problem.jsonl",
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in per_problem_rows
        ),
    )
    categories = {
        system: dict(
            sorted(Counter(_failure_category(row) for row in rows if not row["success"]).items())
        )
        for system, rows in by_system.items()
    }
    analysis = {
        "schema_version": 1,
        "status": "PASSED",
        "stage": spec.name,
        "protocol_hash": hashed,
        "execution_config_hash": effective_hash,
        "failure_categories": categories,
        "usage_heuristic": "textual_identifier_match",
        "notes": [
            "retrieved-lemma usage is textual, not elaborated dependency usage",
            "test results must not be used to change the frozen protocol",
        ],
    }
    AtomicArtifactStore(artifact_root).write_json("error_analysis.json", analysis)
    report = [
        "# MiniF2F Qwen tool-use evaluation",
        "",
        f"- Stage: `{spec.name}`",
        f"- Protocol hash: `{hashed}`",
        f"- Execution config hash: `{effective_hash}`",
        f"- Systems: {', '.join(SYSTEMS)}",
        "- Success requires compiler verification.",
        "- Retrieved-lemma usage is the `textual_identifier_match` heuristic.",
        "",
        "See `test_summary.json`, `test_per_problem.jsonl`, and "
        "`error_analysis.json` for machine-readable results.",
        "",
    ]
    _atomic_write_text(artifact_root / "report.md", "\n".join(report))
    return analysis


def analyze_saved_stage(
    *,
    artifact_root: str | Path,
    protocol: ProtocolConfig,
    stage_name: str,
    execution_config_hash: str | None = None,
    dataset_root: str | Path | None = None,
) -> dict[str, Any]:
    spec = stage_spec(stage_name)
    hashed = execution_config_hash or protocol_hash(protocol)
    records = _load_stage_records(Path(artifact_root), spec, hashed)
    if not records:
        raise StageContractError(f"no saved trajectories for {stage_name}")
    if dataset_root is None:
        raise StageContractError("dataset_root is required to validate saved-stage completeness")
    problems = _select_problems(dataset_root, spec)
    completion = summarize_stage(
        spec=spec,
        protocol=protocol,
        problems=problems,
        records=records,
        execution_config_hash=hashed,
    )["completion"]
    if not completion["complete"]:
        raise IncompleteStageError(
            f"cannot analyze incomplete stage {stage_name}: {completion}"
        )
    return write_analysis_artifacts(
        Path(artifact_root),
        spec,
        protocol,
        records,
        execution_config_hash=hashed,
    )

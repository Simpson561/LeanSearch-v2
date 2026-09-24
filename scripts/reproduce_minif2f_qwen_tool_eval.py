#!/usr/bin/env python3
"""Run the staged Qwen3.6 MiniF2F tool-use evaluation locally."""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import fcntl
import functools
import hashlib
import json
import math
import random
import subprocess
import sys
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, Awaitable, Callable

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from leansearchv2.minif2f_eval.artifacts import (
    AtomicArtifactStore,
    TrajectoryStore,
    canonical_json_hash,
)
from leansearchv2.minif2f_eval.benchmark import load_minif2f, validation_manifest
from leansearchv2.minif2f_eval.compiler import SubprocessLeanCompiler
from leansearchv2.minif2f_eval.fingerprint import current_execution_fingerprint
from leansearchv2.minif2f_eval.model import QwenToolClient
from leansearchv2.minif2f_eval.retrieval import LeanSearchQueryTool
from leansearchv2.minif2f_eval.runtime import attest_runtime
from leansearchv2.minif2f_eval.runner import (
    STAGES,
    SYSTEMS,
    analyze_saved_stage,
    build_prefreeze_audit,
    freeze_test_config,
    load_frozen_test_config,
    protocol_hash,
    run_stage,
    stage_spec,
    summarize_stage,
    write_protocol_artifact,
)
from leansearchv2.minif2f_eval.schema import MiniF2FProblem, ProtocolConfig
from leansearchv2.minif2f_eval.trajectory import AttemptRunner


DEFAULT_DATASET = (
    REPO_ROOT / "data" / "minif2f" / "yangky11-5746-cat-informal-lean4"
)
DEFAULT_ARTIFACTS = REPO_ROOT / "artifacts" / "minif2f_qwen_tool_eval"


class FinalizationContractError(RuntimeError):
    """A deterministic finalization schema or identity contract violation."""


class TerminalPublicationConflict(FinalizationContractError):
    """A different immutable terminal marker won the publication race."""


class FinalizationOperationalError(RuntimeError):
    """A non-proof compiler outcome that must not become benchmark failure."""

    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class TerminalReverificationFailure(RuntimeError):
    """The immutable test result is a terminal proof reverification failure."""

    def __init__(self, summary: Mapping[str, Any]) -> None:
        super().__init__(
            "successful-proof reverification failed: FAILED_REVERIFICATION"
        )
        self.summary = dict(summary)


class TrajectoryInputChangedError(FinalizationOperationalError):
    """The append-only trajectory input changed during post-run finalization."""

    def __init__(self, message: str = "trajectory input changed during finalization") -> None:
        super().__init__(message, retryable=True)


_FINALIZATION_LOCK_INITIAL_POLL_S = 0.002
_FINALIZATION_LOCK_MAX_POLL_S = 0.05
_ACTIVE_FINALIZATION_LOCKS: contextvars.ContextVar[tuple[tuple[str, int], ...]] = (
    contextvars.ContextVar("active_finalization_locks", default=())
)


def _open_finalization_lock(path: Path):
    return path.open("a+b")


def _try_finalization_lock(handle: Any) -> bool:
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _unlock_finalization_lock(handle: Any) -> None:
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _close_finalization_lock(handle: Any) -> None:
    handle.close()


@asynccontextmanager
async def _finalization_transaction(root: str | Path):
    """Serialize canonical compare-through-commit in-process and cross-process.

    Kernel ``flock`` does not guarantee FIFO ordering.  Contended waiters use
    bounded exponential polling to reduce wakeups; finalization is rare enough
    that stronger queue fairness is not part of this contract.  Same-task,
    same-root nesting is rejected instead of polling forever.
    """

    artifact_root = Path(root)
    artifact_root.mkdir(parents=True, exist_ok=True)
    root_key = str(artifact_root.resolve())
    task = asyncio.current_task()
    task_identity = id(task)
    active = _ACTIVE_FINALIZATION_LOCKS.get()
    if (root_key, task_identity) in active:
        raise RuntimeError("finalization transaction is non-reentrant for one task/root")
    active_token = _ACTIVE_FINALIZATION_LOCKS.set(
        (*active, (root_key, task_identity))
    )
    handle = None
    acquired = False
    poll_interval = _FINALIZATION_LOCK_INITIAL_POLL_S
    try:
        handle = _open_finalization_lock(artifact_root / ".test-finalization.lock")
        while not acquired:
            acquired = _try_finalization_lock(handle)
            if not acquired:
                await asyncio.sleep(poll_interval)
                poll_interval = min(
                    poll_interval * 1.5, _FINALIZATION_LOCK_MAX_POLL_S
                )
        yield
    finally:
        try:
            try:
                if acquired:
                    _unlock_finalization_lock(handle)
            finally:
                if handle is not None:
                    _close_finalization_lock(handle)
        finally:
            _ACTIVE_FINALIZATION_LOCKS.reset(active_token)


def _read_mapping(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    with target.open("r", encoding="utf-8") as handle:
        if target.suffix.lower() in {".yaml", ".yml"}:
            value = yaml.safe_load(handle)
        else:
            value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be an object: {target}")
    return value


def _load_protocol(path: str | Path) -> ProtocolConfig:
    payload = _read_mapping(path)
    if "protocol" in payload:
        payload = payload["protocol"]
    protocol = ProtocolConfig.from_dict(payload)
    current = current_execution_fingerprint()
    if protocol.execution_fingerprint:
        if protocol.execution_fingerprint != current:
            raise ValueError(
                "protocol execution fingerprint differs from the current evaluator code"
            )
        return protocol
    return replace(protocol, execution_fingerprint=current)


def _compiler(protocol: ProtocolConfig) -> SubprocessLeanCompiler:
    config = protocol.compiler
    project_dir = config.get("project_dir")
    if not project_dir:
        raise ValueError("protocol.compiler.project_dir is required")
    return SubprocessLeanCompiler(
        project_dir,
        lake_path=config.get("lake_path", "lake"),
        memory_hard_limit_mb=config.get("memory_hard_limit_mb"),
        max_output_bytes=int(config.get("max_output_bytes", 4 * 1024 * 1024)),
        use_os_sandbox=bool(config.get("use_os_sandbox", False)),
    )


class _LocalAttemptAdapter:
    def __init__(self, protocol: ProtocolConfig, stage: str) -> None:
        model_config = protocol.model
        self.protocol = protocol
        self.stage = stage
        self.model = QwenToolClient(
            base_url=str(model_config.get("base_url", "http://127.0.0.1:18001")),
            model=str(model_config.get("served_model_name", "Qwen/Qwen3.6-27B")),
            api_key=str(model_config.get("api_key", "local")),
            timeout_s=float(model_config.get("timeout_s", protocol.attempt_timeout_s)),
            operation_retries=int(model_config.get("operation_retries", 0)),
        )
        self.compiler = _compiler(protocol)
        retriever_url = str(
            protocol.retrieval.get("base_url", "http://127.0.0.1:8000")
        )
        self.query_tools = {
            "compiler_plus_standard_query": LeanSearchQueryTool(
                mode="standard",
                retriever_url=retriever_url,
                query_top_k=protocol.query_top_k,
                timeout_s=float(protocol.retrieval.get("timeout_s", 120.0)),
                retrieve_k=int(
                    protocol.retrieval.get("candidate_top_k_before_rerank", 50)
                ),
                operation_retries=int(protocol.retrieval.get("operation_retries", 0)),
            ),
            "compiler_plus_graph_query": LeanSearchQueryTool(
                mode="graph",
                retriever_url=retriever_url,
                query_top_k=protocol.query_top_k,
                timeout_s=float(protocol.retrieval.get("timeout_s", 120.0)),
                retrieve_k=int(
                    protocol.retrieval.get("candidate_top_k_before_rerank", 50)
                ),
                graph_initial_top_n=int(
                    protocol.retrieval.get("candidate_top_k_before_rerank", 50)
                ),
                graph_expand_m=int(protocol.retrieval.get("graph_expand_m", 200)),
                graph_final_top_k=int(
                    protocol.retrieval.get("graph_final_top_k", 100)
                ),
                rank_fusion=str(protocol.retrieval.get("rank_fusion", "none")),
                operation_retries=int(protocol.retrieval.get("operation_retries", 0)),
            ),
        }

    async def __call__(
        self,
        problem: MiniF2FProblem,
        system: str,
        sample_index: int,
        seed: int,
    ):
        runner = AttemptRunner(
            model=self.model,
            compiler=self.compiler,
            query_tool=self.query_tools.get(system),
            protocol=self.protocol,
            stage=self.stage,
        )
        return await runner.run(problem, system, sample_index, seed=seed)


async def _reverify_successful_test_proofs(
    *,
    dataset_root: str | Path,
    artifact_root: str | Path,
    protocol: ProtocolConfig,
    execution_hash: str,
    compiler: SubprocessLeanCompiler,
    concurrency: int,
) -> dict[str, Any]:
    spec = stage_spec("test_pass128")
    path = (
        Path(artifact_root)
        / "stages"
        / spec.name
        / execution_hash
        / "trajectories.jsonl"
    )
    records = TrajectoryStore(path, execution_hash).records
    successful = [record for record in records if record["success"]]
    problems = {
        problem.problem_id: problem for problem in load_minif2f(dataset_root, "test")
    }
    unique: dict[tuple[str, str], list[dict[str, Any]]] = {}
    structural_failures: list[dict[str, Any]] = []
    for record in successful:
        compiler_success = any(
            event.get("type") == "compiler"
            and bool((event.get("result") or {}).get("success"))
            for event in record["events"]
        )
        if not record["final_proof"] or not compiler_success:
            structural_failures.append(
                {
                    "problem_id": record["problem_id"],
                    "system": record["system"],
                    "sample_index": record["sample_index"],
                    "error": "success record lacks a proof or successful compiler event",
                }
            )
            continue
        unique.setdefault(
            (record["problem_id"], record["final_proof"]), []
        ).append(record)

    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def verify(key: tuple[str, str]) -> tuple[tuple[str, str], dict[str, Any]]:
        problem_id, proof = key
        retries_used = 0
        retry_limit = int(protocol.compiler.get("operation_retries", 0))
        async with semaphore:
            for attempt in range(retry_limit + 1):
                result = await compiler.compile(
                    problems[problem_id], proof, timeout_s=protocol.compiler_timeout_s
                )
                if result.failure_kind != "infrastructure" or attempt >= retry_limit:
                    break
                retries_used += 1
        compact = {
            "success": result.success,
            "complete": result.complete,
            "failure_kind": result.failure_kind,
            "source_hash": result.source_hash,
            "elapsed_s": result.elapsed_s,
            "operation_retries": retries_used,
            "error": result.error if not result.success else "",
        }
        return key, compact

    results = dict(await asyncio.gather(*(verify(key) for key in unique))) if unique else {}
    failures = list(structural_failures)
    for key, result in results.items():
        if not result["success"]:
            failures.append(
                {
                    "problem_id": key[0],
                    "affected_records": len(unique[key]),
                    "error": result["error"],
                    "failure_kind": result["failure_kind"],
                }
            )
    payload = {
        "schema_version": 1,
        "status": "PASSED" if not failures else "FAILED",
        "stage": "test_pass128",
        "protocol_hash": protocol_hash(protocol),
        "execution_config_hash": execution_hash,
        "successful_record_count": len(successful),
        "unique_problem_proof_count": len(successful) - len(structural_failures),
        "reverified_record_count": sum(
            len(unique[key]) for key, result in results.items() if result["success"]
        ),
        "failure_count": len(failures),
        "failures": failures,
        "proof_results": sorted(
            (
                {
                    "problem_id": record["problem_id"],
                    "system": record["system"],
                    "sample_index": record["sample_index"],
                    "trajectory_key": [
                        "test_pass128",
                        "test",
                        record["problem_id"],
                        record["system"],
                        record["sample_index"],
                        execution_hash,
                    ],
                    "proof_sha256": hashlib.sha256(
                        record["final_proof"].encode("utf-8")
                    ).hexdigest(),
                    "affected_records": 1,
                    **results[(record["problem_id"], record["final_proof"])],
                }
                for record in successful
                if record["final_proof"]
                and (record["problem_id"], record["final_proof"]) in results
            ),
            key=lambda row: (
                str(row["system"]),
                str(row["problem_id"]),
                int(row["sample_index"]),
            ),
        ),
    }
    AtomicArtifactStore(artifact_root).write_json(
        "successful_proof_reverification.json", payload
    )
    return payload


_COMPILER_FAILURE_KINDS = frozenset(
    {"none", "proof", "rejected", "timeout", "resource", "configuration", "infrastructure"}
)
_OPERATIONAL_FAILURE_RETRYABILITY = {
    "timeout": True,
    "resource": True,
    "configuration": True,
    "infrastructure": True,
}
_TEST_PROBLEM_COUNT = 244
_TEST_SAMPLES_PER_PROBLEM = 128
_PASS_K_STRINGS = ("1", "8", "16", "32", "64", "128")
_BOOTSTRAP_CONFIDENCE = 0.95
_PAIRED_SYSTEMS = {
    "compiler_to_standard": ("compiler_only", "compiler_plus_standard_query"),
    "standard_to_graph": (
        "compiler_plus_standard_query",
        "compiler_plus_graph_query",
    ),
}


def _require_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise FinalizationContractError(f"{label} must be an object")
    return dict(value)


def _require_fields(payload: Mapping[str, Any], fields: set[str], label: str) -> None:
    missing = sorted(fields - set(payload))
    if missing:
        raise FinalizationContractError(
            f"{label} is missing required fields: {', '.join(missing)}"
        )


def _require_nonnegative_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise FinalizationContractError(f"{label} must be a nonnegative integer")
    return value


def _require_finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise FinalizationContractError(f"{label} must be a finite number")
    return float(value)


def _percentile(values: tuple[float, ...], probability: float) -> float:
    position = probability * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return values[lower]
    fraction = position - lower
    return values[lower] * (1.0 - fraction) + values[upper] * fraction


@functools.lru_cache(maxsize=128)
def _expected_paired_bootstrap(
    deltas: tuple[int, ...], n_resamples: int, seed: int
) -> dict[str, Any]:
    if not deltas:
        raise FinalizationContractError("paired bootstrap has no theorem outcomes")
    observed = sum(deltas) / len(deltas)
    if len(set(deltas)) == 1:
        ci_low = ci_high = float(deltas[0])
    else:
        rng = random.Random(seed)
        samples = tuple(
            sorted(
                sum(deltas[rng.randrange(len(deltas))] for _ in deltas)
                / len(deltas)
                for _ in range(n_resamples)
            )
        )
        tail = (1.0 - _BOOTSTRAP_CONFIDENCE) / 2.0
        ci_low = _percentile(samples, tail)
        ci_high = _percentile(samples, 1.0 - tail)
    return {
        "n": len(deltas),
        "n_resamples": n_resamples,
        "seed": seed,
        "confidence": _BOOTSTRAP_CONFIDENCE,
        "observed_delta": observed,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci": [ci_low, ci_high],
    }


def _validate_complete_test_results(
    payload: Mapping[str, Any], *, protocol: ProtocolConfig
) -> None:
    """Validate the complete, frozen 244x128 result contract before publication."""

    _require_fields(
        payload,
        {
            "problem_count",
            "problem_ids",
            "problem_ids_sha256",
            "samples_per_problem",
            "systems",
            "metrics",
            "paired",
        },
        "test stage result",
    )
    problem_ids = payload["problem_ids"]
    if (
        type(payload["problem_count"]) is not int
        or payload["problem_count"] != _TEST_PROBLEM_COUNT
        or not isinstance(problem_ids, list)
        or len(problem_ids) != _TEST_PROBLEM_COUNT
        or any(not isinstance(problem_id, str) or not problem_id for problem_id in problem_ids)
        or len(set(problem_ids)) != _TEST_PROBLEM_COUNT
    ):
        raise FinalizationContractError("test result must contain 244 unique problem IDs")
    if payload["problem_ids_sha256"] != canonical_json_hash(problem_ids):
        raise FinalizationContractError("test problem ID hash mismatch")
    if (
        type(payload["samples_per_problem"]) is not int
        or payload["samples_per_problem"] != _TEST_SAMPLES_PER_PROBLEM
    ):
        raise FinalizationContractError("test result must use 128 samples per problem")
    if payload["systems"] != list(SYSTEMS):
        raise FinalizationContractError("test result systems mismatch")

    completion = _require_mapping(payload["completion"], "summary completion")
    expected = _TEST_PROBLEM_COUNT * len(SYSTEMS) * _TEST_SAMPLES_PER_PROBLEM
    recorded = _require_nonnegative_int(
        completion.get("recorded_trajectories"), "recorded trajectories"
    )
    stopped = _require_nonnegative_int(
        completion.get("early_stopped_trajectory_count"),
        "early-stopped trajectories",
    )
    if (
        type(completion.get("expected_trajectories")) is not int
        or completion.get("expected_trajectories") != expected
        or recorded + stopped != expected
    ):
        raise FinalizationContractError("test completion trajectory count mismatch")
    for field in ("missing_count", "extra_count", "infrastructure_error_count"):
        if completion.get(field) != 0:
            raise FinalizationContractError(f"test completion {field} must be zero")
    if completion.get("invalid_groups") != []:
        raise FinalizationContractError("test completion contains invalid groups")

    metrics = _require_mapping(payload["metrics"], "test metrics")
    if set(metrics) != set(SYSTEMS):
        raise FinalizationContractError("test metric systems mismatch")
    outcomes: dict[str, dict[str, dict[str, bool]]] = {}
    system_sample_counts: dict[str, int] = {}
    early_stopped_group_count = 0
    problem_id_set = set(problem_ids)
    for system in SYSTEMS:
        system_metrics = _require_mapping(metrics[system], f"metrics[{system}]")
        _require_fields(
            system_metrics,
            {
                "pass_at_k",
                "per_problem",
                "total_compiler_calls",
                "total_query_calls",
                "total_model_calls",
                "timeout_count",
            },
            f"metrics[{system}]",
        )
        pass_rows = _require_mapping(
            system_metrics.get("pass_at_k"), f"metrics[{system}].pass_at_k"
        )
        per_problem = _require_mapping(
            system_metrics.get("per_problem"), f"metrics[{system}].per_problem"
        )
        if set(pass_rows) != set(_PASS_K_STRINGS):
            raise FinalizationContractError(f"metrics[{system}] pass@k set mismatch")
        if set(per_problem) != problem_id_set:
            raise FinalizationContractError(f"metrics[{system}] problem IDs mismatch")
        outcomes[system] = {}
        aggregate_counts = {
            "sample_count": 0,
            "compiler_calls": 0,
            "query_calls": 0,
            "model_calls": 0,
            "timed_out_attempts": 0,
        }
        for problem_id in problem_ids:
            row = _require_mapping(
                per_problem[problem_id], f"metrics[{system}].per_problem[{problem_id}]"
            )
            success_by_k = _require_mapping(
                row.get("success_by_k"), f"success_by_k[{system}/{problem_id}]"
            )
            sample_count = _require_nonnegative_int(row.get("sample_count"), "sample count")
            solved = row.get("solved")
            first_success = row.get("first_success_sample_index")
            first_success_proof_sha256 = row.get("first_success_proof_sha256")
            if (
                row.get("problem_id") != problem_id
                or row.get("problem_key") != ["test", problem_id]
                or row.get("split") != "test"
                or not 1 <= sample_count <= 128
                or set(success_by_k) != set(_PASS_K_STRINGS)
                or any(type(success_by_k[k]) is not bool for k in _PASS_K_STRINGS)
                or type(solved) is not bool
            ):
                raise FinalizationContractError(
                    f"invalid per-problem metric identity/schema for {system}/{problem_id}"
                )
            flags = [success_by_k[k] for k in _PASS_K_STRINGS]
            if any(flags[index] and not flags[index + 1] for index in range(5)):
                raise FinalizationContractError("per-problem pass@k outcomes are not monotone")
            if solved:
                if (
                    type(first_success) is not int
                    or not 0 <= first_success < sample_count
                    or flags != [first_success < int(k) for k in _PASS_K_STRINGS]
                    or not isinstance(first_success_proof_sha256, str)
                    or len(first_success_proof_sha256) != 64
                    or any(
                        character not in "0123456789abcdef"
                        for character in first_success_proof_sha256
                    )
                ):
                    raise FinalizationContractError("solved/first-success/pass@k mismatch")
                if sample_count != first_success + 1:
                    raise FinalizationContractError(
                        "solved problem must stop immediately after first success"
                    )
            elif (
                first_success is not None
                or first_success_proof_sha256 is not None
                or any(flags)
                or sample_count != _TEST_SAMPLES_PER_PROBLEM
            ):
                raise FinalizationContractError(
                    "unsolved problem must contain the complete 128-sample prefix"
                )
            for field in (
                "compiler_calls",
                "query_calls",
                "model_calls",
                "timed_out_attempts",
            ):
                aggregate_counts[field] += _require_nonnegative_int(
                    row.get(field), f"{field}[{system}/{problem_id}]"
                )
            aggregate_counts["sample_count"] += sample_count
            early_stopped_group_count += int(sample_count < _TEST_SAMPLES_PER_PROBLEM)
            timed_out = _require_nonnegative_int(
                row.get("timed_out_attempts"), "timed-out attempts"
            )
            if timed_out > sample_count or _require_finite_number(
                row.get("timeout_rate"), "timeout rate"
            ) != timed_out / sample_count:
                raise FinalizationContractError("per-problem timeout invariant mismatch")
            outcomes[system][problem_id] = dict(success_by_k)
        for total_field, row_field in (
            ("total_compiler_calls", "compiler_calls"),
            ("total_query_calls", "query_calls"),
            ("total_model_calls", "model_calls"),
            ("timeout_count", "timed_out_attempts"),
        ):
            if (
                _require_nonnegative_int(system_metrics[total_field], total_field)
                != aggregate_counts[row_field]
            ):
                raise FinalizationContractError(f"metrics[{system}] {total_field} mismatch")
        system_sample_counts[system] = aggregate_counts["sample_count"]
        for k_string in _PASS_K_STRINGS:
            row = _require_mapping(pass_rows[k_string], f"pass@{k_string}[{system}]")
            solved_ids = row.get("solved_problem_ids")
            solved_keys = row.get("solved_problem_keys")
            expected_solved = sorted(
                problem_id
                for problem_id in problem_ids
                if outcomes[system][problem_id][k_string]
            )
            if (
                type(row.get("k")) is not int
                or row.get("k") != int(k_string)
                or type(row.get("n")) is not int
                or row.get("n") != _TEST_PROBLEM_COUNT
                or type(row.get("solved")) is not int
                or row.get("solved") != len(expected_solved)
                or _require_finite_number(row.get("rate"), "pass rate")
                != len(expected_solved) / _TEST_PROBLEM_COUNT
                or solved_ids != expected_solved
                or solved_keys != [["test", problem_id] for problem_id in expected_solved]
            ):
                raise FinalizationContractError(f"pass@{k_string} invariant mismatch for {system}")

    total_samples = sum(system_sample_counts.values())
    if total_samples != recorded or expected - total_samples != stopped:
        raise FinalizationContractError("completion/per-problem sample count mismatch")
    if (
        _require_nonnegative_int(
            completion.get("early_stopped_group_count"), "early-stopped group count"
        )
        != early_stopped_group_count
    ):
        raise FinalizationContractError("completion early-stopped group count mismatch")

    paired = _require_mapping(payload["paired"], "paired metrics")
    if set(paired) != set(_PAIRED_SYSTEMS):
        raise FinalizationContractError("paired comparison set mismatch")
    for label, (reference, candidate) in _PAIRED_SYSTEMS.items():
        rows = _require_mapping(paired[label], f"paired[{label}]")
        if set(rows) != set(_PASS_K_STRINGS):
            raise FinalizationContractError(f"paired[{label}] pass@k set mismatch")
        for k_string in _PASS_K_STRINGS:
            row = _require_mapping(rows[k_string], f"paired[{label}][{k_string}]")
            rescue = _require_mapping(row.get("rescue_loss"), "rescue/loss")
            bootstrap = _require_mapping(row.get("bootstrap"), "paired bootstrap")
            reference_flags = outcomes[reference]
            candidate_flags = outcomes[candidate]
            rescued = sorted(p for p in problem_ids if not reference_flags[p][k_string] and candidate_flags[p][k_string])
            lost = sorted(p for p in problem_ids if reference_flags[p][k_string] and not candidate_flags[p][k_string])
            both = sum(reference_flags[p][k_string] and candidate_flags[p][k_string] for p in problem_ids)
            neither = _TEST_PROBLEM_COUNT - len(rescued) - len(lost) - both
            net = len(rescued) - len(lost)
            if (
                type(rescue.get("k")) is not int
                or rescue.get("k") != int(k_string)
                or type(rescue.get("n")) is not int
                or rescue.get("n") != _TEST_PROBLEM_COUNT
                or _require_nonnegative_int(rescue.get("rescued"), "rescued count") != len(rescued)
                or _require_nonnegative_int(rescue.get("lost"), "lost count") != len(lost)
                or type(rescue.get("net")) is not int
                or rescue.get("net") != net
                or _require_nonnegative_int(rescue.get("both_solved"), "both-solved count") != both
                or _require_nonnegative_int(rescue.get("neither_solved"), "neither-solved count") != neither
                or rescue.get("rescued_problem_ids") != rescued
                or rescue.get("lost_problem_ids") != lost
                or rescue.get("rescued_problem_keys") != [["test", p] for p in rescued]
                or rescue.get("lost_problem_keys") != [["test", p] for p in lost]
            ):
                raise FinalizationContractError(f"paired rescue/loss invariant mismatch for {label}@{k_string}")
            if (
                type(bootstrap.get("k")) is not int
                or bootstrap.get("k") != int(k_string)
                or type(bootstrap.get("n")) is not int
                or bootstrap.get("n") != _TEST_PROBLEM_COUNT
                or _require_finite_number(
                    bootstrap.get("observed_delta"), "bootstrap observed delta"
                )
                != net / _TEST_PROBLEM_COUNT
            ):
                raise FinalizationContractError(f"paired bootstrap invariant mismatch for {label}@{k_string}")
            ci = bootstrap.get("ci")
            ci_low = _require_finite_number(bootstrap.get("ci_low"), "bootstrap ci_low")
            ci_high = _require_finite_number(bootstrap.get("ci_high"), "bootstrap ci_high")
            confidence = _require_finite_number(
                bootstrap.get("confidence"), "bootstrap confidence"
            )
            deltas = tuple(
                int(candidate_flags[problem_id][k_string])
                - int(reference_flags[problem_id][k_string])
                for problem_id in sorted(problem_ids)
            )
            expected_bootstrap = _expected_paired_bootstrap(
                deltas, protocol.bootstrap_resamples, protocol.bootstrap_seed
            )
            if (
                not isinstance(ci, list)
                or len(ci) != 2
                or [_require_finite_number(value, "bootstrap ci") for value in ci]
                != [ci_low, ci_high]
                or not -1.0 <= ci_low <= ci_high <= 1.0
                or confidence != expected_bootstrap["confidence"]
                or bootstrap.get("seed") != expected_bootstrap["seed"]
                or bootstrap.get("n_resamples") != expected_bootstrap["n_resamples"]
                or bootstrap.get("observed_delta")
                != expected_bootstrap["observed_delta"]
                or ci_low != expected_bootstrap["ci_low"]
                or ci_high != expected_bootstrap["ci_high"]
                or ci != expected_bootstrap["ci"]
            ):
                raise FinalizationContractError(f"paired bootstrap schema mismatch for {label}@{k_string}")


def _validate_base_test_summary(
    summary: Any,
    *,
    protocol: ProtocolConfig,
    execution_hash: str,
    allowed_statuses: set[str],
) -> dict[str, Any]:
    payload = _require_mapping(summary, "test stage summary")
    _require_fields(
        payload,
        {
            "schema_version",
            "stage",
            "split",
            "protocol_hash",
            "execution_config_hash",
            "completion",
            "status",
        },
        "test stage summary",
    )
    expected = {
        "schema_version": 1,
        "stage": "test_pass128",
        "split": "test",
        "protocol_hash": protocol_hash(protocol),
        "execution_config_hash": execution_hash,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise FinalizationContractError(
                f"test stage summary {key} mismatch: {payload.get(key)!r} != {value!r}"
            )
    completion = _require_mapping(payload["completion"], "summary completion")
    if completion.get("complete") is not True:
        raise FinalizationContractError("test stage summary is not complete")
    if payload["status"] not in allowed_statuses:
        raise FinalizationContractError(
            f"unexpected test predecessor status: {payload['status']!r}"
        )
    _validate_complete_test_results(payload, protocol=protocol)
    if payload["status"] in {"PENDING_REVERIFICATION", "VERIFIED_PENDING_ANALYSIS"}:
        finalization = _require_mapping(
            payload.get("finalization"), "nonterminal finalization"
        )
        expected_gate_state = {
            "PENDING_REVERIFICATION": ("reverification", "NOT_RUN", "NOT_RUN"),
            "VERIFIED_PENDING_ANALYSIS": ("analysis", "PASSED", "NOT_RUN"),
        }[payload["status"]]
        if (
            finalization.get("state") != payload["status"]
            or finalization.get("terminal") is not False
            or finalization.get("phase") != expected_gate_state[0]
            or finalization.get("reverification_status") != expected_gate_state[1]
            or finalization.get("analysis_status") != expected_gate_state[2]
        ):
            raise FinalizationContractError("invalid nonterminal predecessor state")
    return payload


def _minimal_pending_summary(
    *, protocol: ProtocolConfig, execution_hash: str
) -> dict[str, Any]:
    """Construct a safe identity-bound shell for contract-error reporting."""

    return {
        "schema_version": 1,
        "stage": "test_pass128",
        "split": "test",
        "protocol_hash": protocol_hash(protocol),
        "execution_config_hash": execution_hash,
        "completion": {"complete": True},
        "status": "PENDING_REVERIFICATION",
        "finalization": {
            "state": "PENDING_REVERIFICATION",
            "terminal": False,
            "phase": "reverification",
            "reverification_status": "NOT_RUN",
            "analysis_status": "NOT_RUN",
            "retryable": True,
            "error": None,
        },
    }


def _validate_reverification(
    reverification: Any,
    *,
    protocol: ProtocolConfig,
    execution_hash: str,
) -> dict[str, Any]:
    payload = _require_mapping(reverification, "proof reverification")
    _require_fields(
        payload,
        {
            "schema_version",
            "status",
            "stage",
            "protocol_hash",
            "execution_config_hash",
            "successful_record_count",
            "unique_problem_proof_count",
            "reverified_record_count",
            "failure_count",
            "failures",
            "proof_results",
        },
        "proof reverification",
    )
    if payload["schema_version"] != 1:
        raise FinalizationContractError("unsupported proof reverification schema")
    if payload["stage"] != "test_pass128":
        raise FinalizationContractError("proof reverification stage mismatch")
    if payload["protocol_hash"] != protocol_hash(protocol):
        raise FinalizationContractError("proof reverification protocol hash mismatch")
    if payload["execution_config_hash"] != execution_hash:
        raise FinalizationContractError("proof reverification execution hash mismatch")
    if payload["status"] not in {"PASSED", "FAILED"}:
        raise FinalizationContractError("unknown proof reverification status")
    failures = payload["failures"]
    results = payload["proof_results"]
    if not isinstance(failures, list) or not all(isinstance(row, Mapping) for row in failures):
        raise FinalizationContractError("proof reverification failures must be objects")
    if not isinstance(results, list) or not all(isinstance(row, Mapping) for row in results):
        raise FinalizationContractError("proof reverification results must be objects")
    if type(payload["failure_count"]) is not int or payload["failure_count"] != len(failures):
        raise FinalizationContractError("proof reverification failure count mismatch")
    successful_count = _require_nonnegative_int(
        payload["successful_record_count"], "successful record count"
    )
    unique_count = _require_nonnegative_int(
        payload["unique_problem_proof_count"], "unique proof count"
    )
    reverified_count = _require_nonnegative_int(
        payload["reverified_record_count"], "reverified record count"
    )
    if unique_count != len(results):
        raise FinalizationContractError("unique proof count mismatch")
    for row in [*failures, *results]:
        kind = row.get("failure_kind")
        if kind is not None and kind not in _COMPILER_FAILURE_KINDS:
            raise FinalizationContractError(f"unknown compiler failure kind: {kind!r}")
        if kind == "none" and row.get("success") is not True:
            raise FinalizationContractError("failed proof result cannot use failure_kind=none")
    if any(type(row.get("success")) is not bool for row in results):
        raise FinalizationContractError("proof result success must be boolean")
    unsuccessful_results = [row for row in results if row.get("success") is not True]
    if payload["status"] == "PASSED":
        if failures or unsuccessful_results or reverified_count != successful_count:
            raise FinalizationContractError("PASSED reverification contains failures")
        if any(
            row.get("complete") is not True or row.get("failure_kind") != "none"
            for row in results
        ):
            raise FinalizationContractError("PASSED reverification contains incomplete proof results")
        proof_identities: set[tuple[str, str]] = set()
        affected_total = 0
        for row in results:
            problem_id = row.get("problem_id")
            system = row.get("system")
            sample_index = row.get("sample_index")
            proof_sha256 = row.get("proof_sha256")
            affected = row.get("affected_records")
            if (
                not isinstance(problem_id, str)
                or not problem_id
                or system not in SYSTEMS
                or type(sample_index) is not int
                or sample_index < 0
                or not isinstance(proof_sha256, str)
                or len(proof_sha256) != 64
                or any(character not in "0123456789abcdef" for character in proof_sha256)
                or type(affected) is not int
                or affected <= 0
            ):
                raise FinalizationContractError("invalid PASSED proof result identity/count")
            identity = (str(system), problem_id)
            if identity in proof_identities:
                raise FinalizationContractError("duplicate PASSED proof result identity")
            proof_identities.add(identity)
            affected_total += affected
        if affected_total != successful_count or affected_total != reverified_count:
            raise FinalizationContractError("proof result affected-record coverage mismatch")
    elif not failures:
        raise FinalizationContractError("FAILED reverification must contain failures")
    return payload


def _validate_analysis(
    analysis: Any,
    *,
    protocol: ProtocolConfig,
    execution_hash: str,
) -> dict[str, Any]:
    payload = _require_mapping(analysis, "test analysis")
    _require_fields(
        payload,
        {
            "schema_version",
            "status",
            "stage",
            "protocol_hash",
            "execution_config_hash",
        },
        "test analysis",
    )
    expected = {
        "schema_version": 1,
        "status": "PASSED",
        "stage": "test_pass128",
        "protocol_hash": protocol_hash(protocol),
        "execution_config_hash": execution_hash,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise FinalizationContractError(
                f"test analysis {key} mismatch: {payload.get(key)!r} != {value!r}"
            )
    categories = _require_mapping(
        payload.get("failure_categories"), "test analysis failure categories"
    )
    if set(categories) != set(SYSTEMS):
        raise FinalizationContractError("test analysis system categories mismatch")
    return payload


def _validate_solved_metric_reverification_crosslink(
    summary: Mapping[str, Any], reverification: Mapping[str, Any]
) -> None:
    expected: dict[tuple[str, str], tuple[int, str]] = {}
    metrics = _require_mapping(summary.get("metrics"), "test metrics")
    for system in SYSTEMS:
        per_problem = _require_mapping(
            _require_mapping(metrics.get(system), f"metrics[{system}]").get(
                "per_problem"
            ),
            f"metrics[{system}].per_problem",
        )
        for problem_id, raw_row in per_problem.items():
            row = _require_mapping(raw_row, f"per_problem[{system}/{problem_id}]")
            if row.get("solved") is True:
                expected[(system, problem_id)] = (
                    int(row["first_success_sample_index"]),
                    str(row["first_success_proof_sha256"]),
                )

    actual: dict[tuple[str, str], tuple[int, str]] = {}
    execution_hash = str(summary["execution_config_hash"])
    for raw_row in reverification.get("proof_results", []):
        row = _require_mapping(raw_row, "reverified solved-group proof")
        system = row.get("system")
        problem_id = row.get("problem_id")
        sample_index = row.get("sample_index")
        proof_sha256 = row.get("proof_sha256")
        if (
            system not in SYSTEMS
            or not isinstance(problem_id, str)
            or type(sample_index) is not int
            or row.get("affected_records") != 1
            or row.get("trajectory_key")
            != [
                "test_pass128",
                "test",
                problem_id,
                system,
                sample_index,
                execution_hash,
            ]
        ):
            raise FinalizationContractError("invalid solved-group reverification identity")
        key = (system, problem_id)
        if key in actual:
            raise FinalizationContractError("duplicate solved-group reverification proof")
        actual[key] = (sample_index, str(proof_sha256))
    if actual != expected:
        raise FinalizationContractError(
            "successful-proof reverification does not exactly cover solved metric groups"
        )


def _read_json_artifact(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FinalizationContractError(f"required {label} artifact is missing: {path.name}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise FinalizationContractError(f"cannot read required {label} artifact") from error
    return _require_mapping(payload, label)


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise FinalizationContractError(f"cannot hash supporting artifact: {path.name}") from error


def _safe_bundle_path(root: Path, relative_name: str) -> Path:
    relative = Path(relative_name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise FinalizationContractError(
            f"unsafe frozen source bundle member: {relative_name!r}"
        )
    target = root / relative
    try:
        resolved = target.resolve(strict=True)
    except OSError as error:
        raise FinalizationContractError(
            f"missing frozen source bundle member: {relative_name}"
        ) from error
    if not resolved.is_relative_to(root.resolve()) or target.is_symlink() or not target.is_file():
        raise FinalizationContractError(
            f"invalid frozen source bundle member: {relative_name}"
        )
    return target


def _read_sha256sums(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise FinalizationContractError(f"cannot read checksum file: {path}") from error
    checksums: dict[str, str] = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise FinalizationContractError(
                f"malformed checksum line {line_number}: {path.name}"
            )
        digest, name = parts
        name = name.lstrip("*")
        if (
            len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or not name
            or name in checksums
        ):
            raise FinalizationContractError(
                f"invalid checksum line {line_number}: {path.name}"
            )
        checksums[name] = digest
    if not checksums:
        raise FinalizationContractError(f"checksum file is empty: {path.name}")
    return checksums


def _verify_frozen_archive_payload(
    archive_path: Path,
    *,
    checksums: Mapping[str, str],
    expanded_sha256sums: Path,
) -> None:
    """Verify that the compressed bundle contains the attested expanded bytes."""

    try:
        listing = subprocess.run(
            ["tar", "--zstd", "-tf", str(archive_path)],
            check=True,
            capture_output=True,
            timeout=60,
        ).stdout.decode("utf-8", errors="strict").splitlines()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired, UnicodeError) as error:
        raise FinalizationContractError("cannot inspect frozen runtime source archive") from error
    archive_names: set[str] = set()
    for raw_name in listing:
        name = raw_name.removeprefix("./").rstrip("/")
        if not name:
            continue
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise FinalizationContractError("unsafe member in frozen runtime source archive")
        archive_names.add(name)
    required_names = {"SHA256SUMS", *checksums}
    missing = sorted(required_names - archive_names)
    if missing:
        raise FinalizationContractError(
            "frozen runtime source archive is missing: " + ", ".join(missing)
        )
    expected_sums_bytes = expanded_sha256sums.read_bytes()
    for name in sorted(required_names):
        try:
            payload = subprocess.run(
                ["tar", "--zstd", "-xOf", str(archive_path), "--", name],
                check=True,
                capture_output=True,
                timeout=60,
            ).stdout
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise FinalizationContractError(
                f"cannot read frozen archive member: {name}"
            ) from error
        if name == "SHA256SUMS":
            if payload != expected_sums_bytes:
                raise FinalizationContractError(
                    "archived SHA256SUMS differs from expanded checksum file"
                )
        elif hashlib.sha256(payload).hexdigest() != checksums[name]:
            raise FinalizationContractError(
                f"frozen archive member checksum mismatch: {name}"
            )


def _verify_frozen_runtime_source(
    *,
    source_dir: str | Path,
    frozen_config_path: str | Path,
    frozen_payload: Mapping[str, Any],
    protocol: ProtocolConfig,
) -> dict[str, Any]:
    """Verify generation-time source evidence without executing archived code."""

    root = Path(source_dir)
    if not root.is_dir() or root.is_symlink():
        raise FinalizationContractError(
            f"frozen runtime source directory is missing or invalid: {root}"
        )
    manifest_path = _safe_bundle_path(root, "manifest.json")
    sums_path = _safe_bundle_path(root, "SHA256SUMS")
    manifest = _read_json_artifact(manifest_path, "frozen runtime source manifest")
    if manifest.get("schema_version") != 1 or manifest.get("status") != "RECOVERED_EXACT":
        raise FinalizationContractError("frozen runtime source manifest is not exact")

    generation_fingerprint = _require_mapping(
        protocol.execution_fingerprint, "generation execution fingerprint"
    )
    generation_files = _require_mapping(
        generation_fingerprint.get("source_files"),
        "generation execution fingerprint source files",
    )
    if not generation_files:
        raise FinalizationContractError("generation execution fingerprint has no source files")
    for name, digest in generation_files.items():
        if (
            not isinstance(name, str)
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise FinalizationContractError(
                "generation execution fingerprint contains an invalid source hash"
            )
    manifest_rows = manifest.get("files")
    if not isinstance(manifest_rows, list):
        raise FinalizationContractError("frozen runtime source manifest files must be a list")
    manifest_files: dict[str, str] = {}
    for raw_row in manifest_rows:
        row = _require_mapping(raw_row, "frozen source manifest file")
        name = row.get("path")
        digest = row.get("frozen_sha256")
        if (
            not isinstance(name, str)
            or not isinstance(digest, str)
            or name in manifest_files
            or row.get("archived_matches_frozen") is not True
            or row.get("archived_sha256") != digest
        ):
            raise FinalizationContractError("invalid frozen source manifest file row")
        manifest_files[name] = digest
    if manifest_files != generation_files:
        raise FinalizationContractError(
            "frozen source manifest does not match generation execution fingerprint"
        )

    frozen_identity = _require_mapping(
        manifest.get("frozen_identity"), "frozen source identity"
    )
    if (
        frozen_identity.get("execution_semantic_hash")
        != generation_fingerprint.get("semantic_hash")
        or frozen_identity.get("protocol_hash") != protocol_hash(protocol)
    ):
        raise FinalizationContractError("frozen source semantic/protocol identity mismatch")
    frozen_code = _require_mapping(
        _require_mapping(frozen_payload.get("identity"), "frozen identity").get("code"),
        "frozen code identity",
    )
    if (
        frozen_identity.get("git_head_recorded_at_freeze")
        != frozen_code.get("git_head")
    ):
        raise FinalizationContractError("frozen source git identity mismatch")

    checksums = _read_sha256sums(sums_path)
    required_checksum_names = {"manifest.json", *generation_files}
    missing = sorted(required_checksum_names - set(checksums))
    if missing:
        raise FinalizationContractError(
            "frozen source SHA256SUMS is missing: " + ", ".join(missing)
        )
    for name, expected_digest in checksums.items():
        target = _safe_bundle_path(root, name)
        if _file_sha256(target) != expected_digest:
            raise FinalizationContractError(
                f"frozen source checksum mismatch: {name}"
            )
    if checksums["manifest.json"] != _file_sha256(manifest_path):
        raise FinalizationContractError("frozen source manifest checksum mismatch")
    for name, expected_digest in generation_files.items():
        if checksums[name] != expected_digest:
            raise FinalizationContractError(
                f"frozen source checksum/fingerprint mismatch: {name}"
            )

    archive = _require_mapping(manifest.get("archive"), "frozen source archive")
    archive_name = archive.get("filename")
    if not isinstance(archive_name, str) or not archive_name:
        raise FinalizationContractError("frozen source archive filename is missing")
    archive_path = _safe_bundle_path(root, archive_name)
    archive_sidecar_path = _safe_bundle_path(root, f"{archive_name}.sha256")
    archive_checksums = _read_sha256sums(archive_sidecar_path)
    if set(archive_checksums) != {archive_name}:
        raise FinalizationContractError("frozen source archive sidecar must name one archive")
    archive_sha = _file_sha256(archive_path)
    if archive_checksums[archive_name] != archive_sha:
        raise FinalizationContractError("frozen source archive checksum mismatch")
    _verify_frozen_archive_payload(
        archive_path,
        checksums=checksums,
        expanded_sha256sums=sums_path,
    )

    attestation_sources = _require_mapping(
        manifest.get("attestation_sources"), "frozen source attestation sources"
    )
    frozen_config_attestation = _require_mapping(
        attestation_sources.get("frozen_test_config"),
        "frozen config source attestation",
    )
    frozen_config_sha = _file_sha256(Path(frozen_config_path))
    if frozen_config_attestation.get("sha256") != frozen_config_sha:
        raise FinalizationContractError("frozen config checksum differs from source manifest")

    return {
        "schema_version": 1,
        "status": "VERIFIED",
        "manifest_sha256": _file_sha256(manifest_path),
        "sha256sums_sha256": _file_sha256(sums_path),
        "archive_filename": archive_name,
        "archive_sha256": archive_sha,
        "source_file_count": len(generation_files),
        "generation_semantic_hash": generation_fingerprint.get("semantic_hash"),
        "generation_git_commit": frozen_code.get("git_head"),
        "protocol_hash": protocol_hash(protocol),
        "frozen_config_sha256": frozen_config_sha,
    }


def _raw_trajectory_fingerprint(path: Path) -> dict[str, Any]:
    try:
        before = path.stat()
        if path.is_symlink() or not path.is_file():
            raise FinalizationContractError("trajectory input must be a regular file")
        digest = hashlib.sha256()
        size = 0
        newlines = 0
        last_byte = b""
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
                newlines += chunk.count(b"\n")
                last_byte = chunk[-1:]
        after = path.stat()
    except OSError as error:
        raise FinalizationContractError(f"cannot read trajectory input: {path}") from error
    before_identity = (
        before.st_dev,
        before.st_ino,
        before.st_size,
        before.st_mtime_ns,
    )
    after_identity = (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    )
    if before_identity != after_identity or size != after.st_size:
        raise TrajectoryInputChangedError()
    physical_records = newlines + int(size > 0 and last_byte != b"\n")
    return {
        "sha256": digest.hexdigest(),
        "size_bytes": size,
        "physical_record_count": physical_records,
        "device": after.st_dev,
        "inode": after.st_ino,
        "mtime_ns": after.st_mtime_ns,
    }


class _TrajectoryInputGuard:
    def __init__(self, path: Path, expected: Mapping[str, Any]) -> None:
        self.path = path
        self.expected = dict(expected)

    def assert_unchanged(self) -> None:
        if _raw_trajectory_fingerprint(self.path) != self.expected:
            raise TrajectoryInputChangedError()


def _capture_stable_trajectory_input(
    path: Path, execution_hash: str
) -> tuple[dict[str, Any], list[dict[str, Any]], _TrajectoryInputGuard]:
    first = _raw_trajectory_fingerprint(path)
    records = TrajectoryStore(path, execution_hash).records
    second = _raw_trajectory_fingerprint(path)
    if first != second:
        raise TrajectoryInputChangedError()
    public_snapshot = {
        "sha256": second["sha256"],
        "size_bytes": second["size_bytes"],
        "physical_record_count": second["physical_record_count"],
        "effective_record_count": len(records),
    }
    return public_snapshot, records, _TrajectoryInputGuard(path, second)


def _post_run_finalizer_identity() -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise FinalizationContractError("cannot identify post-run finalizer commit") from error
    if len(commit) != 40 or any(character not in "0123456789abcdef" for character in commit):
        raise FinalizationContractError("invalid post-run finalizer git commit")
    return {
        "execution_fingerprint": current_execution_fingerprint(),
        "code_commit": commit,
        "worktree_dirty": dirty,
    }


def _validate_post_run_finalizer_identity(value: Any) -> dict[str, Any]:
    identity = _require_mapping(value, "post-run finalizer identity")
    if set(identity) != {"execution_fingerprint", "code_commit", "worktree_dirty"}:
        raise FinalizationContractError("invalid post-run finalizer identity fields")
    commit = identity.get("code_commit")
    if (
        not isinstance(commit, str)
        or len(commit) != 40
        or any(character not in "0123456789abcdef" for character in commit)
        or type(identity.get("worktree_dirty")) is not bool
    ):
        raise FinalizationContractError("invalid post-run finalizer git identity")
    fingerprint = _require_mapping(
        identity.get("execution_fingerprint"),
        "post-run finalizer execution fingerprint",
    )
    if fingerprint.get("schema_version") != 1:
        raise FinalizationContractError("invalid post-run finalizer fingerprint schema")
    for field in ("semantic_hash", "prompt_hash", "tool_definitions_hash"):
        digest = fingerprint.get(field)
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise FinalizationContractError(
                f"invalid post-run finalizer fingerprint {field}"
            )
    source_files = _require_mapping(
        fingerprint.get("source_files"),
        "post-run finalizer fingerprint source files",
    )
    if not source_files:
        raise FinalizationContractError(
            "post-run finalizer fingerprint has no source files"
        )
    for name, digest in source_files.items():
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise FinalizationContractError(
                "invalid post-run finalizer fingerprint source file"
            )
    return identity


def _validate_post_run_provenance(
    summary: Mapping[str, Any],
    expected: Mapping[str, Any],
    *,
    require_current_finalizer: bool = True,
) -> None:
    actual = _require_mapping(
        summary.get("post_run_provenance"), "post-run finalization provenance"
    )
    expected_payload = dict(expected)
    if set(actual) != set(expected_payload):
        raise FinalizationContractError("post-run finalization provenance fields mismatch")
    for field in (
        "schema_version",
        "mode",
        "generation",
        "trajectory_input",
        "dataset_identity_sha256",
        "frozen_config_hash",
        "protocol_hash",
    ):
        if actual.get(field) != expected_payload.get(field):
            raise FinalizationContractError(
                f"post-run finalization immutable provenance mismatch: {field}"
            )
    historical_finalizer = _validate_post_run_finalizer_identity(
        actual.get("post_run_finalizer")
    )
    if (
        require_current_finalizer
        and historical_finalizer != expected_payload.get("post_run_finalizer")
    ):
        raise FinalizationContractError("post-run finalization provenance mismatch")


def _quarantine_invalid_canonical(path: Path) -> None:
    """Remove a stale authoritative name while retaining invalid evidence."""

    quarantine = path.with_name("test_summary.invalid.json")
    suffix = 1
    while quarantine.exists():
        quarantine = path.with_name(f"test_summary.invalid.{suffix}.json")
        suffix += 1
    path.replace(quarantine)


def _validate_support_artifact(
    *,
    artifact_root: str | Path,
    filename: str,
    expected_payload: Mapping[str, Any],
    validator: Callable[..., dict[str, Any]],
    protocol: ProtocolConfig,
    execution_hash: str,
) -> tuple[dict[str, Any], str]:
    path = Path(artifact_root) / filename
    actual = validator(
        _read_json_artifact(path, filename),
        protocol=protocol,
        execution_hash=execution_hash,
    )
    if actual != dict(expected_payload):
        raise FinalizationContractError(f"{filename} content does not match terminal summary")
    return actual, _file_sha256(path)


def _terminal_support_path(logical_name: str, digest: str) -> Path:
    stem = Path(logical_name).stem
    return Path("terminal_support") / f"{stem}.{digest}.json"


def _manifest_support_path(entry: Mapping[str, Any], logical_name: str) -> str:
    raw_path = entry.get("path")
    digest = entry.get("sha256")
    if not isinstance(digest, str):
        raise FinalizationContractError(f"{logical_name} manifest hash is missing")
    # Compatibility with the immediately preceding terminal schema.  Those
    # immutable canonical bytes named the fixed working artifact and stored
    # only its digest.  New publications always use the content-addressed path
    # below, but historical valid markers must remain resumable as-is.
    if raw_path is None:
        return logical_name
    if not isinstance(raw_path, str):
        raise FinalizationContractError(f"{logical_name} manifest path is invalid")
    relative = Path(raw_path)
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or len(relative.parts) != 2
        or relative.parts[0] != "terminal_support"
    ):
        raise FinalizationContractError(f"unsafe {logical_name} manifest path")
    if relative != _terminal_support_path(logical_name, digest):
        raise FinalizationContractError(
            f"{logical_name} manifest path is not content-addressed"
        )
    return raw_path


def _publish_immutable_support(
    *,
    artifact_root: str | Path,
    logical_name: str,
    payload: Mapping[str, Any],
    digest: str,
) -> str:
    relative_path = _terminal_support_path(logical_name, digest)
    store = AtomicArtifactStore(artifact_root)
    try:
        store.write_json_exclusive(relative_path, dict(payload))
    except FileExistsError as error:
        if store.read_json(relative_path) != dict(payload):
            raise TerminalPublicationConflict(
                f"immutable support artifact conflict: {logical_name}"
            ) from error
    path = Path(artifact_root) / relative_path
    if _file_sha256(path) != digest:
        raise FinalizationContractError(
            f"immutable support artifact hash mismatch: {logical_name}"
        )
    return str(relative_path)


def _validate_terminal_summary(
    summary: Any,
    *,
    protocol: ProtocolConfig,
    execution_hash: str,
    artifact_root: str | Path,
) -> dict[str, Any]:
    payload = _validate_base_test_summary(
        summary,
        protocol=protocol,
        execution_hash=execution_hash,
        allowed_statuses={"PASSED", "FAILED_REVERIFICATION"},
    )
    finalization = _require_mapping(payload.get("finalization"), "terminal finalization")
    if (
        finalization.get("state") != payload["status"]
        or finalization.get("terminal") is not True
        or finalization.get("phase") != "complete"
        or finalization.get("retryable") is not False
    ):
        raise FinalizationContractError("invalid terminal finalization state")
    reverification = _validate_reverification(
        payload.get("successful_proof_reverification"),
        protocol=protocol,
        execution_hash=execution_hash,
    )
    manifest = _require_mapping(
        payload.get("supporting_artifact_manifest"), "supporting artifact manifest"
    )
    expected_reverify_entry = _require_mapping(
        manifest.get("successful_proof_reverification.json"),
        "reverification manifest entry",
    )
    reverify_path = _manifest_support_path(
        expected_reverify_entry, "successful_proof_reverification.json"
    )
    actual_reverification, reverify_sha = _validate_support_artifact(
        artifact_root=artifact_root,
        filename=reverify_path,
        expected_payload=reverification,
        validator=_validate_reverification,
        protocol=protocol,
        execution_hash=execution_hash,
    )
    if actual_reverification != reverification:
        raise FinalizationContractError("reverification artifact mismatch")
    if expected_reverify_entry.get("sha256") != reverify_sha:
        raise FinalizationContractError("reverification file hash mismatch")
    if payload["status"] == "PASSED":
        if reverification["status"] != "PASSED":
            raise FinalizationContractError("PASSED terminal has failed reverification")
        _validate_solved_metric_reverification_crosslink(payload, reverification)
        analysis = _validate_analysis(
            payload.get("analysis"), protocol=protocol, execution_hash=execution_hash
        )
        expected_analysis_entry = _require_mapping(
            manifest.get("error_analysis.json"), "analysis manifest entry"
        )
        analysis_path = _manifest_support_path(
            expected_analysis_entry, "error_analysis.json"
        )
        actual_analysis, analysis_sha = _validate_support_artifact(
            artifact_root=artifact_root,
            filename=analysis_path,
            expected_payload=analysis,
            validator=_validate_analysis,
            protocol=protocol,
            execution_hash=execution_hash,
        )
        if actual_analysis != analysis:
            raise FinalizationContractError("analysis artifact mismatch")
        if expected_analysis_entry.get("sha256") != analysis_sha:
            raise FinalizationContractError("analysis file hash mismatch")
        if set(manifest) != {
            "successful_proof_reverification.json",
            "error_analysis.json",
        }:
            raise FinalizationContractError("PASSED support manifest file set mismatch")
        if (
            finalization.get("reverification_status") != "PASSED"
            or finalization.get("analysis_status") != "PASSED"
        ):
            raise FinalizationContractError("PASSED terminal gate status mismatch")
    else:
        if reverification["status"] != "FAILED":
            raise FinalizationContractError("FAILED terminal lacks failed reverification")
        if (
            finalization.get("reverification_status") != "FAILED"
            or finalization.get("analysis_status") != "NOT_RUN"
        ):
            raise FinalizationContractError("FAILED terminal gate status mismatch")
        operational, _retryable, kinds = _operational_failure_policy(reverification)
        if operational:
            raise FinalizationContractError(
                "FAILED terminal contains operational failure kinds: "
                + ", ".join(kinds)
            )
        if set(manifest) != {"successful_proof_reverification.json"}:
            raise FinalizationContractError("FAILED support manifest file set mismatch")
    return payload


def _publish_test_summary(
    *,
    artifact_root: str | Path,
    execution_hash: str,
    summary: dict[str, Any],
    reverification: dict[str, Any],
    protocol: ProtocolConfig,
    analysis: dict[str, Any] | None = None,
    input_guard: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Publish a terminal test state, with the canonical marker written last."""

    expected_predecessors = (
        {"PENDING_REVERIFICATION"}
        if reverification.get("status") != "PASSED"
        else {"VERIFIED_PENDING_ANALYSIS"}
    )
    base = _validate_base_test_summary(
        summary,
        protocol=protocol,
        execution_hash=execution_hash,
        allowed_statuses=expected_predecessors,
    )
    verified_reverification = _validate_reverification(
        reverification, protocol=protocol, execution_hash=execution_hash
    )
    published = {
        **base,
        "successful_proof_reverification": verified_reverification,
    }
    if verified_reverification["status"] != "PASSED":
        published["status"] = "FAILED_REVERIFICATION"
        finalization = {
            "state": "FAILED_REVERIFICATION",
            "terminal": True,
            "phase": "complete",
            "reverification_status": "FAILED",
            "analysis_status": "NOT_RUN",
            "retryable": False,
            "error": None,
        }
    else:
        verified_analysis = _validate_analysis(
            analysis, protocol=protocol, execution_hash=execution_hash
        )
        published["status"] = "PASSED"
        published["analysis"] = verified_analysis
        finalization = {
            "state": "PASSED",
            "terminal": True,
            "phase": "complete",
            "reverification_status": "PASSED",
            "analysis_status": "PASSED",
            "retryable": False,
            "error": None,
        }
    published["finalization"] = finalization
    actual_reverification, reverify_sha = _validate_support_artifact(
        artifact_root=artifact_root,
        filename="successful_proof_reverification.json",
        expected_payload=verified_reverification,
        validator=_validate_reverification,
        protocol=protocol,
        execution_hash=execution_hash,
    )
    published["successful_proof_reverification"] = actual_reverification
    reverify_path = _publish_immutable_support(
        artifact_root=artifact_root,
        logical_name="successful_proof_reverification.json",
        payload=actual_reverification,
        digest=reverify_sha,
    )
    published["supporting_artifact_manifest"] = {
        "successful_proof_reverification.json": {
            "path": reverify_path,
            "sha256": reverify_sha,
        }
    }
    if "analysis" in published:
        actual_analysis, analysis_sha = _validate_support_artifact(
            artifact_root=artifact_root,
            filename="error_analysis.json",
            expected_payload=published["analysis"],
            validator=_validate_analysis,
            protocol=protocol,
            execution_hash=execution_hash,
        )
        analysis_path = _publish_immutable_support(
            artifact_root=artifact_root,
            logical_name="error_analysis.json",
            payload=actual_analysis,
            digest=analysis_sha,
        )
        published["analysis"] = actual_analysis
        published["supporting_artifact_manifest"]["error_analysis.json"] = {
            "path": analysis_path,
            "sha256": analysis_sha
        }
    published = _validate_terminal_summary(
        published,
        protocol=protocol,
        execution_hash=execution_hash,
        artifact_root=artifact_root,
    )
    if input_guard is not None:
        input_guard()
    store = AtomicArtifactStore(artifact_root)
    stage_path = Path("stages") / "test_pass128" / execution_hash / "summary.json"
    # The stage-local mirror is supporting evidence.  The top-level file is
    # the canonical commit marker and deliberately becomes visible last.
    store.write_json(stage_path, published)
    try:
        store.write_json_exclusive("test_summary.json", published)
    except FileExistsError as error:
        # A publisher that did not participate in our advisory transaction may
        # still win the no-replace commit.  Never overwrite it.  Validate and
        # restore its stage-local mirror before deciding whether this was an
        # idempotent publication or a divergent terminal outcome.
        existing = _validate_terminal_summary(
            store.read_json("test_summary.json"),
            protocol=protocol,
            execution_hash=execution_hash,
            artifact_root=artifact_root,
        )
        store.write_json(stage_path, existing)
        if existing != published:
            raise TerminalPublicationConflict(
                "a different terminal test summary already exists"
            ) from error
        return existing
    return published


_FINALIZATION_ERROR_MESSAGE_LIMIT = 2048


def _bounded_finalization_error(error: BaseException) -> dict[str, Any]:
    raw_message = str(error)
    return {
        "type": type(error).__name__,
        "message": raw_message[:_FINALIZATION_ERROR_MESSAGE_LIMIT],
        "message_truncated": len(raw_message) > _FINALIZATION_ERROR_MESSAGE_LIMIT,
    }


def _write_test_finalization_state(
    *,
    artifact_root: str | Path,
    execution_hash: str,
    summary: dict[str, Any],
    status: str,
    phase: str,
    reverification_status: str,
    analysis_status: str,
    retryable: bool,
    error: BaseException | None = None,
    reverification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {**summary, "status": status}
    if reverification is not None:
        payload["successful_proof_reverification"] = reverification
    payload["finalization"] = {
        "state": status,
        "terminal": False,
        "phase": phase,
        "reverification_status": reverification_status,
        "analysis_status": analysis_status,
        "retryable": retryable,
        "error": _bounded_finalization_error(error) if error is not None else None,
    }
    AtomicArtifactStore(artifact_root).write_json(
        Path("stages") / "test_pass128" / execution_hash / "summary.json",
        payload,
    )
    return payload


def _restore_terminal_mirror(
    *, artifact_root: str | Path, execution_hash: str, terminal: Mapping[str, Any]
) -> None:
    AtomicArtifactStore(artifact_root).write_json(
        Path("stages") / "test_pass128" / execution_hash / "summary.json",
        dict(terminal),
    )


def _terminal_disposition(terminal: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(terminal)
    if payload.get("status") == "FAILED_REVERIFICATION":
        raise TerminalReverificationFailure(payload)
    return payload


def _recover_publication_failure(
    *,
    artifact_root: str | Path,
    execution_hash: str,
    protocol: ProtocolConfig,
    summary: dict[str, Any],
    error: BaseException,
    reverification_status: str,
    analysis_status: str,
    reverification: dict[str, Any],
) -> dict[str, Any] | None:
    """Restore a winning terminal marker or leave a retryable local error.

    Both PASSED and FAILED_REVERIFICATION publication use this path.  A valid
    marker that won an exclusive-publication race remains authoritative.  A
    malformed marker is quarantined before the nonterminal recovery state is
    written.
    """

    canonical_path = Path(artifact_root) / "test_summary.json"
    if canonical_path.is_file():
        store = AtomicArtifactStore(artifact_root)
        raw_existing: Any = None
        raw_existing_bytes: bytes | None = None
        try:
            raw_existing_bytes = store.read_bytes("test_summary.json")
            raw_existing = json.loads(raw_existing_bytes)
            existing = _validate_terminal_summary(
                raw_existing,
                protocol=protocol,
                execution_hash=execution_hash,
                artifact_root=artifact_root,
            )
        except BaseException as validation_error:
            try:
                _quarantine_invalid_canonical(canonical_path)
            except BaseException as quarantine_error:
                # The authoritative name still exists.  Mirror its exact raw
                # contents rather than publishing a contradictory local state,
                # then fail closed without hiding the quarantine failure.
                if raw_existing_bytes is not None:
                    try:
                        store.write_bytes(
                            Path("stages")
                            / "test_pass128"
                            / execution_hash
                            / "summary.json",
                            raw_existing_bytes,
                        )
                    except BaseException:
                        pass
                elif raw_existing is not None:
                    try:
                        store.write_json(
                            Path("stages")
                            / "test_pass128"
                            / execution_hash
                            / "summary.json",
                            raw_existing,
                        )
                    except BaseException:
                        pass
                contract_error = FinalizationContractError(
                    "invalid canonical marker could not be quarantined during publication recovery"
                )
                contract_error.__cause__ = quarantine_error
                contract_error.add_note(str(validation_error))
                raise contract_error
        else:
            _restore_terminal_mirror(
                artifact_root=artifact_root,
                execution_hash=execution_hash,
                terminal=existing,
            )
            return existing
    _write_test_finalization_state(
        artifact_root=artifact_root,
        execution_hash=execution_hash,
        summary=summary,
        status="FINALIZATION_ERROR",
        phase="publication",
        reverification_status=reverification_status,
        analysis_status=analysis_status,
        retryable=_error_is_retryable(error),
        error=error,
        reverification=reverification,
    )
    return None


def _error_is_retryable(error: BaseException) -> bool:
    if isinstance(error, FinalizationOperationalError):
        return error.retryable
    return isinstance(error, (OSError, TimeoutError, asyncio.TimeoutError))


def _operational_failure_policy(
    reverification: Mapping[str, Any],
) -> tuple[bool, bool, list[str]]:
    kinds = sorted(
        {
            str(row["failure_kind"])
            for key in ("failures", "proof_results")
            for row in reverification.get(key, [])
            if isinstance(row, Mapping)
            and row.get("success") is not True
            and row.get("failure_kind") in _OPERATIONAL_FAILURE_RETRYABILITY
        }
    )
    if not kinds:
        return False, False, []
    retryable = all(_OPERATIONAL_FAILURE_RETRYABILITY[kind] for kind in kinds)
    return True, retryable, kinds


async def _finalize_test_stage(
    *,
    dataset_root: str | Path,
    artifact_root: str | Path,
    protocol: ProtocolConfig,
    execution_hash: str,
    compiler: SubprocessLeanCompiler,
    concurrency: int,
    summary: dict[str, Any],
    reverify: Callable[..., Awaitable[dict[str, Any]]] = _reverify_successful_test_proofs,
    analyze: Callable[..., dict[str, Any]] = analyze_saved_stage,
    input_guard: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Finish a test stage without exposing PASSED before every gate succeeds."""

    async with _finalization_transaction(artifact_root):
        return await _finalize_test_stage_locked(
            dataset_root=dataset_root,
            artifact_root=artifact_root,
            protocol=protocol,
            execution_hash=execution_hash,
            compiler=compiler,
            concurrency=concurrency,
            summary=summary,
            reverify=reverify,
            analyze=analyze,
            input_guard=input_guard,
        )


async def _finalize_test_stage_locked(
    *,
    dataset_root: str | Path,
    artifact_root: str | Path,
    protocol: ProtocolConfig,
    execution_hash: str,
    compiler: SubprocessLeanCompiler,
    concurrency: int,
    summary: dict[str, Any],
    reverify: Callable[..., Awaitable[dict[str, Any]]],
    analyze: Callable[..., dict[str, Any]],
    input_guard: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Finalization body; caller holds the compare-through-commit lock."""

    canonical_path = Path(artifact_root) / "test_summary.json"
    try:
        base = _validate_base_test_summary(
            summary,
            protocol=protocol,
            execution_hash=execution_hash,
            allowed_statuses={"PENDING_REVERIFICATION"},
        )
    except BaseException as error:
        _write_test_finalization_state(
            artifact_root=artifact_root,
            execution_hash=execution_hash,
            summary=_minimal_pending_summary(
                protocol=protocol, execution_hash=execution_hash
            ),
            status="FINALIZATION_ERROR",
            phase="predecessor_validation",
            reverification_status="NOT_RUN",
            analysis_status="NOT_RUN",
            retryable=_error_is_retryable(error),
            error=error,
        )
        raise
    if canonical_path.is_file():
        try:
            existing = _validate_terminal_summary(
                AtomicArtifactStore(artifact_root).read_json("test_summary.json"),
                protocol=protocol,
                execution_hash=execution_hash,
                artifact_root=artifact_root,
            )
        except BaseException as error:
            try:
                _quarantine_invalid_canonical(canonical_path)
            except OSError as quarantine_error:
                error = FinalizationContractError(
                    "invalid canonical marker could not be quarantined"
                )
                error.__cause__ = quarantine_error
            _write_test_finalization_state(
                artifact_root=artifact_root,
                execution_hash=execution_hash,
                summary=base,
                status="FINALIZATION_ERROR",
                phase="canonical_validation",
                reverification_status="NOT_RUN",
                analysis_status="NOT_RUN",
                retryable=_error_is_retryable(error),
                error=error,
            )
            raise error
        _restore_terminal_mirror(
            artifact_root=artifact_root,
            execution_hash=execution_hash,
            terminal=existing,
        )
        return _terminal_disposition(existing)

    # Commit the nonterminal predecessor only after the terminal-marker check,
    # while the same transaction remains held through canonical publication.
    AtomicArtifactStore(artifact_root).write_json(
        Path("stages") / "test_pass128" / execution_hash / "summary.json",
        base,
    )

    try:
        raw_reverification = await reverify(
            dataset_root=dataset_root,
            artifact_root=artifact_root,
            protocol=protocol,
            execution_hash=execution_hash,
            compiler=compiler,
            concurrency=concurrency,
        )
        reverification = _validate_reverification(
            raw_reverification, protocol=protocol, execution_hash=execution_hash
        )
    except BaseException as error:
        _write_test_finalization_state(
            artifact_root=artifact_root,
            execution_hash=execution_hash,
            summary=summary,
            status="FINALIZATION_ERROR",
            phase="reverification",
            reverification_status="ERROR",
            analysis_status="NOT_RUN",
            retryable=_error_is_retryable(error),
            error=error,
        )
        raise

    if reverification["status"] != "PASSED":
        operational, retryable, kinds = _operational_failure_policy(reverification)
        if operational:
            error = FinalizationOperationalError(
                "non-proof reverification failure kinds: " + ", ".join(kinds),
                retryable=retryable,
            )
            _write_test_finalization_state(
                artifact_root=artifact_root,
                execution_hash=execution_hash,
                summary=summary,
                status="FINALIZATION_ERROR",
                phase="reverification",
                reverification_status="ERROR",
                analysis_status="NOT_RUN",
                retryable=retryable,
                error=error,
                reverification=reverification,
            )
            raise error
        try:
            published = _publish_test_summary(
                artifact_root=artifact_root,
                execution_hash=execution_hash,
                summary=base,
                reverification=reverification,
                protocol=protocol,
                input_guard=input_guard,
            )
        except BaseException as error:
            try:
                recovered = _recover_publication_failure(
                    artifact_root=artifact_root,
                    execution_hash=execution_hash,
                    protocol=protocol,
                    summary=base,
                    error=error,
                    reverification_status="FAILED",
                    analysis_status="NOT_RUN",
                    reverification=reverification,
                )
            except BaseException as recovery_error:
                raise recovery_error from error
            if recovered is not None:
                return _terminal_disposition(recovered)
            raise
        raise TerminalReverificationFailure(published)

    verified = _write_test_finalization_state(
        artifact_root=artifact_root,
        execution_hash=execution_hash,
        summary=base,
        status="VERIFIED_PENDING_ANALYSIS",
        phase="analysis",
        reverification_status="PASSED",
        analysis_status="NOT_RUN",
        retryable=True,
        reverification=reverification,
    )
    try:
        raw_analysis = analyze(
            artifact_root=artifact_root,
            protocol=protocol,
            stage_name="test_pass128",
            execution_config_hash=execution_hash,
            dataset_root=dataset_root,
        )
        analysis = _validate_analysis(
            raw_analysis, protocol=protocol, execution_hash=execution_hash
        )
    except BaseException as error:
        _write_test_finalization_state(
            artifact_root=artifact_root,
            execution_hash=execution_hash,
            summary=verified,
            status="FINALIZATION_ERROR",
            phase="analysis",
            reverification_status="PASSED",
            analysis_status="ERROR",
            retryable=_error_is_retryable(error),
            error=error,
            reverification=reverification,
        )
        raise

    try:
        return _publish_test_summary(
            artifact_root=artifact_root,
            execution_hash=execution_hash,
            summary=verified,
            reverification=reverification,
            protocol=protocol,
            analysis=analysis,
            input_guard=input_guard,
        )
    except BaseException as error:
        try:
            recovered = _recover_publication_failure(
                artifact_root=artifact_root,
                execution_hash=execution_hash,
                protocol=protocol,
                summary=verified,
                error=error,
                reverification_status="PASSED",
                analysis_status="PASSED",
                reverification=reverification,
            )
        except BaseException as recovery_error:
            raise recovery_error from error
        if recovered is not None:
            return _terminal_disposition(recovered)
        raise


async def _finalize_existing_test(
    *,
    dataset_root: str | Path,
    artifact_root: str | Path,
    frozen_config_path: str | Path,
    frozen_runtime_source_dir: str | Path,
    compiler_concurrency: int | None = None,
    compiler_factory: Callable[[ProtocolConfig], SubprocessLeanCompiler] = _compiler,
    source_verifier: Callable[..., dict[str, Any]] = _verify_frozen_runtime_source,
    dataset_manifest_fn: Callable[[str | Path], dict[str, Any]] = validation_manifest,
    problem_loader: Callable[[str | Path, str], list[MiniF2FProblem]] = load_minif2f,
    capture_trajectory: Callable[
        [Path, str],
        tuple[dict[str, Any], list[dict[str, Any]], _TrajectoryInputGuard],
    ] = _capture_stable_trajectory_input,
    summary_builder: Callable[..., dict[str, Any]] = summarize_stage,
    finalizer_identity_fn: Callable[[], dict[str, Any]] = _post_run_finalizer_identity,
    reverify: Callable[..., Awaitable[dict[str, Any]]] = _reverify_successful_test_proofs,
    analyze: Callable[..., dict[str, Any]] = analyze_saved_stage,
) -> dict[str, Any]:
    """Finalize a completed frozen test store without generation-time services."""

    protocol, frozen_payload = load_frozen_test_config(frozen_config_path)
    if dataset_manifest_fn(dataset_root) != frozen_payload["dataset"]:
        raise FinalizationContractError(
            "benchmark identity differs from frozen test config"
        )
    frozen_source = source_verifier(
        source_dir=frozen_runtime_source_dir,
        frozen_config_path=frozen_config_path,
        frozen_payload=frozen_payload,
        protocol=protocol,
    )
    execution_hash = str(frozen_payload["frozen_config_hash"])
    spec = stage_spec("test_pass128")
    trajectory_path = (
        Path(artifact_root)
        / "stages"
        / "test_pass128"
        / execution_hash
        / "trajectories.jsonl"
    )
    snapshot, records, guard = capture_trajectory(trajectory_path, execution_hash)
    problems = problem_loader(dataset_root, "test")
    summary = summary_builder(
        spec=spec,
        protocol=protocol,
        problems=problems,
        records=records,
        execution_config_hash=execution_hash,
    )
    completion = _require_mapping(summary.get("completion"), "summary completion")
    if completion.get("complete") is not True:
        raise FinalizationContractError(
            f"completed trajectory store required for finalization: {completion}"
        )
    if completion.get("recorded_trajectories") != snapshot.get(
        "effective_record_count"
    ):
        raise FinalizationContractError(
            "trajectory snapshot record count differs from strict summary"
        )
    finalizer_identity = finalizer_identity_fn()
    provenance = {
        "schema_version": 1,
        "mode": "finalize-existing-test",
        "generation": {
            "execution_fingerprint": protocol.execution_fingerprint,
            "code_commit": frozen_source["generation_git_commit"],
            "frozen_runtime_source": frozen_source,
        },
        "post_run_finalizer": finalizer_identity,
        "trajectory_input": snapshot,
        "dataset_identity_sha256": canonical_json_hash(frozen_payload["dataset"]),
        "frozen_config_hash": execution_hash,
        "protocol_hash": protocol_hash(protocol),
    }
    summary["post_run_provenance"] = provenance
    base = _validate_base_test_summary(
        summary,
        protocol=protocol,
        execution_hash=execution_hash,
        allowed_statuses={"PENDING_REVERIFICATION"},
    )
    _validate_post_run_provenance(base, provenance)
    guard.assert_unchanged()

    concurrency = (
        int(protocol.model.get("max_concurrency", 1))
        if compiler_concurrency is None
        else compiler_concurrency
    )
    if type(concurrency) is not int or concurrency < 1:
        raise FinalizationContractError("compiler concurrency must be a positive integer")

    async with _finalization_transaction(artifact_root):
        guard.assert_unchanged()
        canonical_path = Path(artifact_root) / "test_summary.json"
        if canonical_path.is_file():
            try:
                existing = _validate_terminal_summary(
                    AtomicArtifactStore(artifact_root).read_json("test_summary.json"),
                    protocol=protocol,
                    execution_hash=execution_hash,
                    artifact_root=artifact_root,
                )
                _validate_post_run_provenance(
                    existing,
                    provenance,
                    require_current_finalizer=False,
                )
                guard.assert_unchanged()
            except TrajectoryInputChangedError:
                raise
            except BaseException:
                _quarantine_invalid_canonical(canonical_path)
            else:
                _restore_terminal_mirror(
                    artifact_root=artifact_root,
                    execution_hash=execution_hash,
                    terminal=existing,
                )
                return _terminal_disposition(existing)

        # Exact completion, frozen source, dataset identity, and stable input all
        # precede the only heavyweight object constructed in this command.
        try:
            compiler = compiler_factory(protocol)
        except BaseException as error:
            _write_test_finalization_state(
                artifact_root=artifact_root,
                execution_hash=execution_hash,
                summary=base,
                status="FINALIZATION_ERROR",
                phase="compiler_initialization",
                reverification_status="NOT_RUN",
                analysis_status="NOT_RUN",
                retryable=_error_is_retryable(error),
                error=error,
            )
            raise

        async def checked_reverify(**kwargs: Any) -> dict[str, Any]:
            guard.assert_unchanged()
            payload = await reverify(**kwargs)
            guard.assert_unchanged()
            return payload

        def checked_analyze(**kwargs: Any) -> dict[str, Any]:
            guard.assert_unchanged()
            payload = analyze(**kwargs)
            guard.assert_unchanged()
            return payload

        try:
            terminal = await _finalize_test_stage_locked(
                dataset_root=dataset_root,
                artifact_root=artifact_root,
                protocol=protocol,
                execution_hash=execution_hash,
                compiler=compiler,
                concurrency=concurrency,
                summary=base,
                reverify=checked_reverify,
                analyze=checked_analyze,
                input_guard=guard.assert_unchanged,
            )
            guard.assert_unchanged()
            _validate_post_run_provenance(terminal, provenance)
            return terminal
        except BaseException as error:
            try:
                guard.assert_unchanged()
            except TrajectoryInputChangedError as changed:
                if canonical_path.is_file():
                    _quarantine_invalid_canonical(canonical_path)
                _write_test_finalization_state(
                    artifact_root=artifact_root,
                    execution_hash=execution_hash,
                    summary=base,
                    status="FINALIZATION_ERROR",
                    phase="trajectory_input_stability",
                    reverification_status="ERROR",
                    analysis_status="NOT_RUN",
                    retryable=True,
                    error=changed,
                )
                raise changed from error
            raise


def cmd_finalize_existing_test(args: argparse.Namespace) -> int:
    payload = asyncio.run(
        _finalize_existing_test(
            dataset_root=args.dataset_root,
            artifact_root=args.artifact_root,
            frozen_config_path=args.frozen_config,
            frozen_runtime_source_dir=args.frozen_runtime_source_dir,
            compiler_concurrency=args.compiler_concurrency,
        )
    )
    print(payload["status"])
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    extra = _read_mapping(args.identity_json) if args.identity_json else {}
    payload = build_prefreeze_audit(
        dataset_root=args.dataset_root,
        artifact_root=args.artifact_root,
        model_path=args.model_path,
        extra_identity=extra,
    )
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


def cmd_write_protocol(args: argparse.Namespace) -> int:
    protocol = _load_protocol(args.protocol)
    payload = write_protocol_artifact(protocol, args.artifact_root)
    print(payload["protocol_hash"])
    return 0


async def _tool_smoke(args: argparse.Namespace) -> dict[str, Any]:
    protocol = _load_protocol(args.protocol)
    compiler = _compiler(protocol)
    # Exercise the compiler with the exact shared validation header used by
    # this pinned benchmark. ``import Mathlib`` is both unrepresentative and
    # substantially slower in this checkout; on a cold cache it can finish
    # elaboration but keep the smoke process alive until the per-call timeout.
    # Loading only ``valid`` also preserves the test-split access boundary.
    validation_header_problem = load_minif2f(args.dataset_root, "valid")[0]
    problem = MiniF2FProblem(
        problem_id="tool_smoke_true",
        split="valid",
        formal_statement="theorem tool_smoke_true : True := sorry",
        header=validation_header_problem.header,
        informal_statement="Prove True.",
        source_index=0,
    )
    success = await compiler.compile(
        problem, "by trivial", timeout_s=protocol.compiler_timeout_s
    )
    failure = await compiler.compile(
        problem, "by exact False.elim (by contradiction)", timeout_s=protocol.compiler_timeout_s
    )
    bypasses = {}
    for word, proof in {
        "sorry": "by sorry",
        "admit": "by admit",
        "axiom": "by\n  axiom hidden : True\n  exact hidden",
        "unsafe": "by\n  unsafe def hidden : True := True.intro\n  exact hidden",
    }.items():
        bypasses[word] = (
            await compiler.compile(problem, proof, timeout_s=protocol.compiler_timeout_s)
        ).to_dict()
    retriever_url = str(
        protocol.retrieval.get("base_url", "http://127.0.0.1:8000")
    )
    standard = await LeanSearchQueryTool(
        mode="standard", retriever_url=retriever_url, query_top_k=protocol.query_top_k
    ).search("a proof that True holds")
    graph = await LeanSearchQueryTool(
        mode="graph", retriever_url=retriever_url, query_top_k=protocol.query_top_k
    ).search("a proof that True holds")
    status = (
        success.success
        and not failure.success
        and all(result["rejected"] for result in bypasses.values())
        and standard.error is None
        and graph.error is None
        and len(standard.results) <= protocol.query_top_k
        and len(graph.results) <= protocol.query_top_k
    )
    payload = {
        "schema_version": 1,
        "status": "PASSED" if status else "FAILED",
        "validation_header_source_problem_id": validation_header_problem.problem_id,
        "successful_compile": success.to_dict(),
        "failed_compile": failure.to_dict(),
        "bypass_checks": bypasses,
        "standard_query": standard.to_dict(),
        "graph_query": graph.to_dict(),
        "common_query_result_keys": (
            sorted(set(standard.results[0]) & set(graph.results[0]))
            if standard.results and graph.results
            else []
        ),
    }
    AtomicArtifactStore(args.artifact_root).write_json("tool_smoke.json", payload)
    if not status:
        raise RuntimeError("MiniF2F tool smoke failed; inspect tool_smoke.json")
    return payload


def cmd_tool_smoke(args: argparse.Namespace) -> int:
    payload = asyncio.run(_tool_smoke(args))
    print(payload["status"])
    return 0


async def _execute_run_stage_with_cleanup(
    *,
    args: argparse.Namespace,
    spec: Any,
    protocol: ProtocolConfig,
    frozen_payload: Mapping[str, Any] | None,
    configured_concurrency: int,
    adapter: Any,
    run_stage_fn: Callable[..., Awaitable[dict[str, Any]]] = run_stage,
    finalize_fn: Callable[..., Awaitable[dict[str, Any]]] = _finalize_test_stage,
) -> dict[str, Any]:
    """Run/finalize one stage and close the model on every exit path."""

    try:
        summary = await run_stage_fn(
            dataset_root=args.dataset_root,
            artifact_root=args.artifact_root,
            protocol=protocol,
            stage_name=spec.name,
            attempt=adapter,
            max_concurrency=configured_concurrency,
            frozen_config_path=args.frozen_config,
        )
        if spec.name == "test_pass128":
            if frozen_payload is None:
                raise FinalizationContractError("test finalization lacks frozen identity")
            summary = await finalize_fn(
                dataset_root=args.dataset_root,
                artifact_root=args.artifact_root,
                protocol=protocol,
                execution_hash=str(frozen_payload["frozen_config_hash"]),
                compiler=adapter.compiler,
                concurrency=configured_concurrency,
                summary=summary,
            )
        return summary
    finally:
        await adapter.model.aclose()


def cmd_run_stage(args: argparse.Namespace) -> int:
    spec = stage_spec(args.stage)
    frozen_payload: dict[str, Any] | None = None
    if spec.requires_frozen_config:
        if not args.frozen_config:
            raise ValueError("test_pass128 requires --frozen-config")
        protocol, frozen_payload = load_frozen_test_config(args.frozen_config)
        if protocol.execution_fingerprint != current_execution_fingerprint():
            raise ValueError(
                "frozen evaluator fingerprint differs from current source; refusing test"
            )
        if args.protocol:
            supplied = _load_protocol(args.protocol)
            if supplied != protocol:
                raise ValueError("--protocol differs from frozen test protocol")
    else:
        if not args.protocol:
            raise ValueError("validation stages require --protocol")
        protocol = _load_protocol(args.protocol)
    configured_concurrency = int(protocol.model.get("max_concurrency", 1))
    if args.max_concurrency is not None and args.max_concurrency != configured_concurrency:
        raise ValueError(
            "--max-concurrency must equal protocol.model.max_concurrency so run "
            "scheduling remains content-addressed"
        )
    live_attestation = attest_runtime(protocol)
    if spec.requires_frozen_config:
        expected_attestation = frozen_payload["identity"].get("runtime_attestation")
        if expected_attestation != live_attestation:
            AtomicArtifactStore(args.artifact_root).write_json(
                "runtime_attestation_rejected.json", live_attestation
            )
            raise ValueError(
                "live model/retrieval runtime differs from frozen attestation; refusing test"
            )
    AtomicArtifactStore(args.artifact_root).write_json(
        "runtime_attestation.json", live_attestation
    )
    adapter = _LocalAttemptAdapter(protocol, spec.name)
    summary = asyncio.run(
        _execute_run_stage_with_cleanup(
            args=args,
            spec=spec,
            protocol=protocol,
            frozen_payload=frozen_payload,
            configured_concurrency=configured_concurrency,
            adapter=adapter,
        )
    )
    print(json.dumps(summary["completion"], sort_keys=True))
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    protocol = _load_protocol(args.protocol)
    identity = _read_mapping(args.identity_json)
    live_attestation = attest_runtime(protocol)
    existing_attestation = identity.get("runtime_attestation")
    if existing_attestation is not None and existing_attestation != live_attestation:
        raise ValueError("identity runtime_attestation differs from live services")
    identity["runtime_attestation"] = live_attestation
    AtomicArtifactStore(args.artifact_root).write_json(
        "runtime_attestation.json", live_attestation
    )
    payload = freeze_test_config(
        dataset_root=args.dataset_root,
        artifact_root=args.artifact_root,
        protocol=protocol,
        identity=identity,
    )
    print(payload["frozen_config_hash"])
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    execution_config_hash = None
    if args.frozen_config:
        protocol, payload = load_frozen_test_config(args.frozen_config)
        if protocol.execution_fingerprint != current_execution_fingerprint():
            raise ValueError("frozen evaluator fingerprint differs from current source")
        if validation_manifest(args.dataset_root) != payload["dataset"]:
            raise ValueError("benchmark identity differs from frozen test config")
        execution_config_hash = payload["frozen_config_hash"]
    elif args.protocol:
        protocol = _load_protocol(args.protocol)
    else:
        raise ValueError("analyze requires --protocol or --frozen-config")
    payload = analyze_saved_stage(
        artifact_root=args.artifact_root,
        protocol=protocol,
        stage_name=args.stage,
        execution_config_hash=execution_config_hash,
        dataset_root=args.dataset_root,
    )
    print(payload["status"])
    return 0


def _common_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET))
    parser.add_argument("--artifact-root", default=str(DEFAULT_ARTIFACTS))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    command = sub.add_parser("audit")
    _common_paths(command)
    command.add_argument("--model-path")
    command.add_argument("--identity-json")
    command.set_defaults(func=cmd_audit)

    command = sub.add_parser("write-protocol")
    _common_paths(command)
    command.add_argument("--protocol", required=True)
    command.set_defaults(func=cmd_write_protocol)

    command = sub.add_parser("tool-smoke")
    _common_paths(command)
    command.add_argument("--protocol", required=True)
    command.set_defaults(func=cmd_tool_smoke)

    command = sub.add_parser("run-stage")
    _common_paths(command)
    command.add_argument("--stage", choices=tuple(STAGES), required=True)
    command.add_argument("--protocol")
    command.add_argument("--frozen-config")
    command.add_argument("--max-concurrency", type=int)
    command.set_defaults(func=cmd_run_stage)

    command = sub.add_parser("freeze")
    _common_paths(command)
    command.add_argument("--protocol", required=True)
    command.add_argument("--identity-json", required=True)
    command.set_defaults(func=cmd_freeze)

    command = sub.add_parser("analyze")
    _common_paths(command)
    command.add_argument("--stage", choices=tuple(STAGES), default="test_pass128")
    command.add_argument("--protocol")
    command.add_argument("--frozen-config")
    command.set_defaults(func=cmd_analyze)

    command = sub.add_parser(
        "finalize-existing-test",
        help="finalize a completed frozen test store without model/retrieval calls",
    )
    _common_paths(command)
    command.add_argument("--frozen-config", required=True)
    command.add_argument("--frozen-runtime-source-dir", required=True)
    command.add_argument("--compiler-concurrency", type=int)
    command.set_defaults(func=cmd_finalize_existing_test)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

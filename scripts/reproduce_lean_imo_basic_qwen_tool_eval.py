#!/usr/bin/env python3
"""Run Qwen3.6-27B pass@32 on the first 10 pinned LEAN-IMO Basic problems."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import leansearchv2.minif2f_eval.runner as common_runner
from leansearchv2.lean_imo_eval.benchmark import (
    PILOT_PROBLEM_IDS,
    dataset_manifest,
    load_lean_imo_basic,
)
from leansearchv2.lean_imo_eval.fingerprint import current_execution_fingerprint
from leansearchv2.minif2f_eval.artifacts import (
    AtomicArtifactStore,
    TrajectoryStore,
    canonical_json_hash,
)
from leansearchv2.minif2f_eval.runner import StageSpec
from leansearchv2.minif2f_eval.runtime import attest_runtime
from leansearchv2.minif2f_eval.schema import ProtocolConfig
from reproduce_minif2f_qwen_tool_eval import _LocalAttemptAdapter, _compiler


DEFAULT_DATASET = REPO_ROOT / "data/lean_imo_bench/superhuman-96fa-basic-solutions-25"
DEFAULT_ARTIFACTS = (
    REPO_ROOT
    / "artifacts/lean_imo_basic_qwen_tool_eval_pass128_fusionz005_bt32768_20260725"
)
PILOT_STAGE = StageSpec(
    "timeout_pilot", "timeout_pilot", len(PILOT_PROBLEM_IDS), 2
)
FULL_STAGE = StageSpec(
    "basic10_pass32", "test", 10, 32, requires_frozen_config=True
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _install_dataset_adapter() -> None:
    common_runner.STAGES[PILOT_STAGE.name] = PILOT_STAGE
    common_runner.STAGES[FULL_STAGE.name] = FULL_STAGE
    common_runner.load_minif2f = load_lean_imo_basic
    common_runner.validation_manifest = dataset_manifest
    common_runner.current_execution_fingerprint = current_execution_fingerprint


def _read_mapping(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    with target.open(encoding="utf-8") as handle:
        value = yaml.safe_load(handle) if target.suffix in {".yaml", ".yml"} else json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must be an object: {target}")
    return value


def _load_protocol(path: str | Path) -> ProtocolConfig:
    payload = _read_mapping(path)
    if "protocol" in payload:
        payload = payload["protocol"]
    protocol = ProtocolConfig.from_dict(payload)
    current = current_execution_fingerprint()
    if protocol.execution_fingerprint and protocol.execution_fingerprint != current:
        raise ValueError("protocol execution fingerprint differs from current LEAN-IMO evaluator")
    return protocol if protocol.execution_fingerprint else replace(protocol, execution_fingerprint=current)


def _trajectory_path(root: Path, stage: StageSpec, execution_hash: str) -> Path:
    return root / "stages" / stage.name / execution_hash / "trajectories.jsonl"


def _summary_path(root: Path, stage: StageSpec, execution_hash: str) -> Path:
    return root / "stages" / stage.name / execution_hash / "summary.json"


def _protocol_hash(protocol: ProtocolConfig) -> str:
    return common_runner.protocol_hash(protocol)


def _test_stage_identity() -> dict[str, Any]:
    return {
        "name": FULL_STAGE.name,
        "split": FULL_STAGE.split,
        "problem_count": FULL_STAGE.problem_count,
        "samples_per_problem": FULL_STAGE.samples_per_problem,
        "requires_frozen_config": FULL_STAGE.requires_frozen_config,
    }


def _require_frozen_test_stage(frozen: Mapping[str, Any]) -> None:
    if frozen.get("test_stage") != _test_stage_identity():
        raise ValueError("frozen test stage differs from the current evaluator")


async def _run(
    *,
    dataset_root: Path,
    artifact_root: Path,
    protocol: ProtocolConfig,
    stage: StageSpec,
    frozen_config: Path | None = None,
) -> dict[str, Any]:
    attestation = attest_runtime(protocol)
    if frozen_config is not None:
        _, frozen = common_runner.load_frozen_test_config(frozen_config)
        if frozen["identity"]["runtime_attestation"] != attestation:
            raise ValueError("live services differ from the frozen runtime attestation")
    AtomicArtifactStore(artifact_root).write_json("runtime_attestation.json", attestation)
    adapter = _LocalAttemptAdapter(protocol, stage.name)
    try:
        return await common_runner.run_stage(
            dataset_root=dataset_root,
            artifact_root=artifact_root,
            protocol=protocol,
            stage_name=stage.name,
            attempt=adapter,
            max_concurrency=int(protocol.model["max_concurrency"]),
            frozen_config_path=frozen_config,
        )
    finally:
        await adapter.model.aclose()


def cmd_write_protocol(args: argparse.Namespace) -> int:
    protocol = _load_protocol(args.protocol)
    payload = common_runner.write_protocol_artifact(protocol, args.artifact_root)
    print(payload["protocol_hash"])
    return 0


def cmd_run_pilot(args: argparse.Namespace) -> int:
    protocol = _load_protocol(args.protocol)
    summary = asyncio.run(
        _run(
            dataset_root=args.dataset_root,
            artifact_root=args.artifact_root,
            protocol=protocol,
            stage=PILOT_STAGE,
        )
    )
    print(json.dumps(summary["completion"], sort_keys=True))
    return 0


def _percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def cmd_decide_timeout(args: argparse.Namespace) -> int:
    pilot = _load_protocol(args.pilot_protocol)
    pilot_hash = _protocol_hash(pilot)
    summary = _read_mapping(_summary_path(args.artifact_root, PILOT_STAGE, pilot_hash))
    if not summary.get("completion", {}).get("complete"):
        raise ValueError("timeout pilot is not complete")
    records = TrajectoryStore(
        _trajectory_path(args.artifact_root, PILOT_STAGE, pilot_hash), pilot_hash
    ).records
    if any(record["status"] != "complete" for record in records):
        raise ValueError("timeout pilot contains infrastructure errors")
    compiler_elapsed: list[float] = []
    compiler_timeouts = 0
    for record in records:
        for event in record.get("events", []):
            if event.get("type") != "compiler":
                continue
            result = event.get("result") or {}
            elapsed = result.get("elapsed_s")
            if isinstance(elapsed, (int, float)) and math.isfinite(float(elapsed)):
                compiler_elapsed.append(float(elapsed))
            compiler_timeouts += int(result.get("failure_kind") == "timeout")
    attempt_timeouts = sum(bool(record.get("timed_out")) for record in records)
    compiler_timeout = float(pilot.compiler_timeout_s)
    attempt_timeout = float(pilot.attempt_timeout_s)
    reasons: list[str] = []
    if compiler_timeouts:
        compiler_timeout = max(120.0, compiler_timeout * 2.0)
        reasons.append(f"observed {compiler_timeouts} compiler-call timeout(s)")
    if attempt_timeouts:
        attempt_timeout = max(1800.0, attempt_timeout * 1.5)
        reasons.append(f"observed {attempt_timeouts} whole-attempt timeout(s)")
    if not reasons:
        reasons.append("no compiler-call or whole-attempt timeout was observed")
    selected = replace(
        pilot,
        compiler_timeout_s=compiler_timeout,
        attempt_timeout_s=attempt_timeout,
        model={**pilot.model, "timeout_s": attempt_timeout},
    )
    selected_hash = _protocol_hash(selected)
    decision = {
        "schema_version": 1,
        "status": "PASSED_TIMEOUT_SELECTION",
        "created_at": _utc_now(),
        "pilot_stage": PILOT_STAGE.name,
        "pilot_problem_ids": list(PILOT_PROBLEM_IDS),
        "pilot_samples_per_problem": PILOT_STAGE.samples_per_problem,
        "record_count": len(records),
        "pilot_protocol_hash": pilot_hash,
        "selected_protocol_hash": selected_hash,
        "observations": {
            "compiler_call_count": len(compiler_elapsed),
            "compiler_timeout_count": compiler_timeouts,
            "compiler_elapsed_p50_s": _percentile(compiler_elapsed, 0.50),
            "compiler_elapsed_p95_s": _percentile(compiler_elapsed, 0.95),
            "compiler_elapsed_max_s": max(compiler_elapsed) if compiler_elapsed else None,
            "attempt_timeout_count": attempt_timeouts,
            "attempt_elapsed_p95_s": _percentile(
                [float(record.get("elapsed_s", 0.0)) for record in records], 0.95
            ),
            "attempt_elapsed_max_s": max(float(record.get("elapsed_s", 0.0)) for record in records),
        },
        "selection": {
            "compiler_timeout_s": compiler_timeout,
            "attempt_timeout_s": attempt_timeout,
            "changed": selected_hash != pilot_hash,
            "reasons": reasons,
        },
    }
    store = AtomicArtifactStore(args.artifact_root)
    store.write_json("timeout_decision.json", decision)
    store.write_json("selected_protocol.json", {"protocol": selected.to_dict()})
    print(json.dumps(decision["selection"], sort_keys=True))
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    protocol = _load_protocol(args.protocol)
    decision = _read_mapping(args.artifact_root / "timeout_decision.json")
    if decision.get("status") != "PASSED_TIMEOUT_SELECTION":
        raise ValueError("timeout decision has not passed")
    if decision.get("selected_protocol_hash") != _protocol_hash(protocol):
        raise ValueError("selected protocol does not match timeout decision")
    identity = {
        "benchmark": dataset_manifest(args.dataset_root),
        "runtime_attestation": attest_runtime(protocol),
        "timeout_decision_sha256": hashlib.sha256(
            json.dumps(decision, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "code": current_execution_fingerprint(),
    }
    material = {
        "schema_version": 2,
        "status": "FROZEN_FOR_TEST",
        "protocol_hash": _protocol_hash(protocol),
        "protocol": protocol.to_dict(),
        "identity": identity,
        "dataset": dataset_manifest(args.dataset_root),
        "test_stage": _test_stage_identity(),
        "timeout_decision": decision,
        "test_rows_materialized_during_freeze": True,
    }
    payload = {**material, "created_at": _utc_now()}
    payload["frozen_config_hash"] = canonical_json_hash(material)
    target = args.artifact_root / "frozen_test_config.json"
    if target.is_file():
        existing = _read_mapping(target)
        if existing.get("frozen_config_hash") != payload["frozen_config_hash"]:
            raise ValueError("a different frozen config already exists")
    else:
        AtomicArtifactStore(args.artifact_root).write_json("frozen_test_config.json", payload)
    print(payload["frozen_config_hash"])
    return 0


def cmd_run_full(args: argparse.Namespace) -> int:
    protocol, frozen = common_runner.load_frozen_test_config(args.frozen_config)
    _require_frozen_test_stage(frozen)
    if protocol.execution_fingerprint != current_execution_fingerprint():
        raise ValueError("frozen evaluator fingerprint differs from current source")
    summary = asyncio.run(
        _run(
            dataset_root=args.dataset_root,
            artifact_root=args.artifact_root,
            protocol=protocol,
            stage=FULL_STAGE,
            frozen_config=args.frozen_config,
        )
    )
    print(json.dumps(summary["completion"], sort_keys=True))
    print(frozen["frozen_config_hash"])
    return 0


async def _reverify(
    *, dataset_root: Path, artifact_root: Path, protocol: ProtocolConfig, execution_hash: str
) -> dict[str, Any]:
    records = TrajectoryStore(
        _trajectory_path(artifact_root, FULL_STAGE, execution_hash), execution_hash
    ).records
    problems = {problem.problem_id: problem for problem in load_lean_imo_basic(dataset_root, "test")}
    successful = [record for record in records if record["success"]]
    unique = {(record["problem_id"], record["final_proof"]) for record in successful}
    compiler = _compiler(protocol)
    semaphore = asyncio.Semaphore(min(8, int(protocol.model["max_concurrency"])))

    async def verify(key: tuple[str, str]) -> tuple[tuple[str, str], dict[str, Any]]:
        problem_id, proof = key
        async with semaphore:
            result = await compiler.compile(
                problems[problem_id], proof, timeout_s=protocol.compiler_timeout_s
            )
        return key, {
            "success": result.success,
            "failure_kind": result.failure_kind,
            "elapsed_s": result.elapsed_s,
            "source_hash": result.source_hash,
            "error": "" if result.success else result.error,
        }

    results = dict(await asyncio.gather(*(verify(key) for key in unique))) if unique else {}
    failures = [
        {"problem_id": key[0], "proof_sha256": hashlib.sha256(key[1].encode()).hexdigest(), **result}
        for key, result in results.items()
        if not result["success"]
    ]
    payload = {
        "schema_version": 1,
        "status": "PASSED" if not failures else "FAILED",
        "stage": FULL_STAGE.name,
        "execution_config_hash": execution_hash,
        "successful_record_count": len(successful),
        "unique_problem_proof_count": len(unique),
        "reverified_record_count": sum(
            1 for record in successful if results[(record["problem_id"], record["final_proof"])]["success"]
        ),
        "failure_count": len(failures),
        "failures": failures,
    }
    AtomicArtifactStore(artifact_root).write_json("successful_proof_reverification.json", payload)
    return payload


def cmd_finalize(args: argparse.Namespace) -> int:
    protocol, frozen = common_runner.load_frozen_test_config(args.frozen_config)
    _require_frozen_test_stage(frozen)
    execution_hash = str(frozen["frozen_config_hash"])
    records = TrajectoryStore(
        _trajectory_path(args.artifact_root, FULL_STAGE, execution_hash), execution_hash
    ).records
    problems = load_lean_imo_basic(args.dataset_root, "test")
    summary = common_runner.summarize_stage(
        spec=FULL_STAGE,
        protocol=protocol,
        problems=problems,
        records=records,
        execution_config_hash=execution_hash,
    )
    if not summary["completion"]["complete"]:
        raise ValueError(f"full {FULL_STAGE.name} stage is incomplete")
    reverification = asyncio.run(
        _reverify(
            dataset_root=args.dataset_root,
            artifact_root=args.artifact_root,
            protocol=protocol,
            execution_hash=execution_hash,
        )
    )
    if reverification["status"] != "PASSED":
        raise ValueError("successful proof reverification failed")
    analysis = common_runner.analyze_saved_stage(
        artifact_root=args.artifact_root,
        protocol=protocol,
        stage_name=FULL_STAGE.name,
        execution_config_hash=execution_hash,
        dataset_root=args.dataset_root,
    )
    summary["status"] = "PASSED"
    summary["finalization"] = {
        "state": "TERMINAL",
        "terminal": True,
        "reverification_status": reverification["status"],
        "analysis_status": analysis["status"],
    }
    AtomicArtifactStore(args.artifact_root).write_json("test_summary.json", summary)
    print("PASSED")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    rows: dict[str, Any] = {"dataset": dataset_manifest(args.dataset_root)}
    for stage in (PILOT_STAGE, FULL_STAGE):
        stage_root = args.artifact_root / "stages" / stage.name
        candidates = sorted(stage_root.glob("*/summary.json")) if stage_root.is_dir() else []
        if candidates:
            rows[stage.name] = _read_mapping(candidates[-1])
    print(json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACTS)


def main(argv: list[str] | None = None) -> int:
    _install_dataset_adapter()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("write-protocol")
    _common(command)
    command.add_argument("--protocol", required=True)
    command.set_defaults(func=cmd_write_protocol)
    command = commands.add_parser("run-pilot")
    _common(command)
    command.add_argument("--protocol", required=True)
    command.set_defaults(func=cmd_run_pilot)
    command = commands.add_parser("decide-timeout")
    _common(command)
    command.add_argument("--pilot-protocol", required=True)
    command.set_defaults(func=cmd_decide_timeout)
    command = commands.add_parser("freeze")
    _common(command)
    command.add_argument("--protocol", required=True)
    command.set_defaults(func=cmd_freeze)
    command = commands.add_parser("run-full")
    _common(command)
    command.add_argument("--frozen-config", type=Path, required=True)
    command.set_defaults(func=cmd_run_full)
    command = commands.add_parser("finalize")
    _common(command)
    command.add_argument("--frozen-config", type=Path, required=True)
    command.set_defaults(func=cmd_finalize)
    command = commands.add_parser("status")
    _common(command)
    command.set_defaults(func=cmd_status)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

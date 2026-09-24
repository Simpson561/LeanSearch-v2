from __future__ import annotations

import asyncio
import copy
import concurrent.futures
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from leansearchv2.minif2f_eval.artifacts import AtomicArtifactStore
from leansearchv2.minif2f_eval import runner as runner_module
from leansearchv2.minif2f_eval.runner import StageSpec, protocol_hash
from leansearchv2.minif2f_eval.schema import (
    MiniF2FProblem,
    ProtocolConfig,
    TrajectoryRecord,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "minif2f_eval_cli_for_test",
    REPO_ROOT / "scripts" / "reproduce_minif2f_qwen_tool_eval.py",
)
assert _SPEC is not None and _SPEC.loader is not None
CLI = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(CLI)


TEST_PROTOCOL = ProtocolConfig()


def _summary(execution_hash: str = "frozen-hash") -> dict[str, object]:
    problem_ids = [f"synthetic-{index:03d}" for index in range(244)]
    pass_rows = {
        str(k): {
            "k": k,
            "n": 244,
            "solved": 0,
            "rate": 0.0,
            "solved_problem_ids": [],
            "solved_problem_keys": [],
        }
        for k in (1, 8, 16, 32, 64, 128)
    }
    per_problem = {
        problem_id: {
            "problem_id": problem_id,
            "problem_key": ["test", problem_id],
            "split": "test",
            "solved": False,
            "first_success_sample_index": None,
            "first_success_proof_sha256": None,
            "sample_count": 128,
            "success_by_k": {str(k): False for k in (1, 8, 16, 32, 64, 128)},
            "compiler_calls": 128,
            "query_calls": 0,
            "model_calls": 128,
            "timed_out_attempts": 0,
            "timeout_rate": 0.0,
            "usage_heuristic": "textual_identifier_match",
            "usage_attempts": 0,
            "usage_matches": 0,
        }
        for problem_id in problem_ids
    }
    paired_row = {
        str(k): {
            "rescue_loss": {
                "k": k,
                "n": 244,
                "rescued": 0,
                "lost": 0,
                "net": 0,
                "both_solved": 0,
                "neither_solved": 244,
                "rescued_problem_ids": [],
                "lost_problem_ids": [],
                "rescued_problem_keys": [],
                "lost_problem_keys": [],
            },
            "bootstrap": {
                "k": k,
                "n": 244,
                "n_resamples": TEST_PROTOCOL.bootstrap_resamples,
                "seed": TEST_PROTOCOL.bootstrap_seed,
                "confidence": 0.95,
                "observed_delta": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "ci": [0.0, 0.0],
            },
        }
        for k in (1, 8, 16, 32, 64, 128)
    }
    return {
        "schema_version": 1,
        "stage": "test_pass128",
        "split": "test",
        "protocol_hash": protocol_hash(TEST_PROTOCOL),
        "execution_config_hash": execution_hash,
        "problem_count": 244,
        "problem_ids": problem_ids,
        "problem_ids_sha256": CLI.canonical_json_hash(problem_ids),
        "samples_per_problem": 128,
        "systems": list(CLI.SYSTEMS),
        "completion": {
            "expected_trajectories": 244 * 3 * 128,
            "recorded_trajectories": 244 * 3 * 128,
            "missing_count": 0,
            "early_stopped_trajectory_count": 0,
            "early_stopped_group_count": 0,
            "extra_count": 0,
            "infrastructure_error_count": 0,
            "missing_keys": [],
            "early_stopped_keys": [],
            "extra_keys": [],
            "infrastructure_error_keys": [],
            "invalid_groups": [],
            "complete": True,
        },
        "metrics": {
            system: {
                "pass_at_k": copy.deepcopy(pass_rows),
                "per_problem": copy.deepcopy(per_problem),
                "total_compiler_calls": 244 * 128,
                "total_query_calls": 0,
                "total_model_calls": 244 * 128,
                "timeout_count": 0,
            }
            for system in CLI.SYSTEMS
        },
        "paired": {
            label: copy.deepcopy(paired_row)
            for label in ("compiler_to_standard", "standard_to_graph")
        },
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


def _reverification(
    status: str = "PASSED", *, failure_kind: str | None = None
) -> dict[str, object]:
    failures: list[dict[str, object]] = []
    if status != "PASSED":
        failure: dict[str, object] = {"error": "synthetic failure"}
        if failure_kind is not None:
            failure["failure_kind"] = failure_kind
        failures.append(failure)
    return {
        "schema_version": 1,
        "status": status,
        "stage": "test_pass128",
        "protocol_hash": protocol_hash(TEST_PROTOCOL),
        "execution_config_hash": "frozen-hash",
        "successful_record_count": 0,
        "unique_problem_proof_count": 0,
        "reverified_record_count": 0,
        "failure_count": len(failures),
        "failures": failures,
        "proof_results": [],
    }


async def _passing_reverify(**kwargs: object) -> dict[str, object]:
    payload = _reverification()
    artifact_root = kwargs.get("artifact_root")
    if artifact_root is not None:
        AtomicArtifactStore(artifact_root).write_json(
            "successful_proof_reverification.json", payload
        )
    return payload


def _passing_analysis(**kwargs: object) -> dict[str, object]:
    payload = {
        "schema_version": 1,
        "status": "PASSED",
        "stage": "test_pass128",
        "protocol_hash": protocol_hash(TEST_PROTOCOL),
        "execution_config_hash": "frozen-hash",
        "failure_categories": {system: {} for system in CLI.SYSTEMS},
    }
    artifact_root = kwargs.get("artifact_root")
    if artifact_root is not None:
        AtomicArtifactStore(artifact_root).write_json("error_analysis.json", payload)
    return payload


class FinalizationCliTests(unittest.TestCase):
    def _finalize(
        self,
        root: Path,
        *,
        reverify=_passing_reverify,
        analyze=_passing_analysis,
        summary: dict[str, object] | None = None,
        write_supports: bool = True,
    ) -> dict[str, object]:
        async def wrapped_reverify(**kwargs: object) -> dict[str, object]:
            payload = await reverify(**kwargs)
            if write_supports:
                AtomicArtifactStore(root).write_json(
                    "successful_proof_reverification.json", payload
                )
            return payload

        def wrapped_analysis(**kwargs: object) -> dict[str, object]:
            payload = analyze(**kwargs)
            if write_supports:
                AtomicArtifactStore(root).write_json("error_analysis.json", payload)
            return payload

        return asyncio.run(
            CLI._finalize_test_stage(
                dataset_root=root / "synthetic-dataset",
                artifact_root=root,
                protocol=TEST_PROTOCOL,
                execution_hash="frozen-hash",
                compiler=object(),
                concurrency=1,
                summary=summary or _summary(),
                reverify=wrapped_reverify,
                analyze=wrapped_analysis,
            )
        )

    def _read_stage(self, root: Path) -> dict[str, object]:
        path = root / "stages" / "test_pass128" / "frozen-hash" / "summary.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_success_reaches_terminal_passed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = self._finalize(root)
            self.assertEqual(result["status"], "PASSED")
            self.assertTrue(result["finalization"]["terminal"])
            self.assertEqual(
                json.loads((root / "test_summary.json").read_text())["status"],
                "PASSED",
            )

    def test_passed_publication_requires_complete_metric_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            summary = _summary()
            del summary["paired"]
            with self.assertRaises(CLI.FinalizationContractError):
                self._finalize(Path(directory), summary=summary)

    def test_result_contract_rejects_missing_top_level_fields(self) -> None:
        for field in (
            "problem_count",
            "problem_ids",
            "problem_ids_sha256",
            "samples_per_problem",
            "systems",
            "metrics",
            "paired",
        ):
            with self.subTest(field=field):
                summary = _summary()
                del summary[field]
                with self.assertRaises(CLI.FinalizationContractError):
                    CLI._validate_base_test_summary(
                        summary,
                        protocol=TEST_PROTOCOL,
                        execution_hash="frozen-hash",
                        allowed_statuses={"PENDING_REVERIFICATION"},
                    )

    def test_result_contract_rejects_problem_metric_and_pair_corruption(self) -> None:
        mutations = (
            lambda row: row["problem_ids"].__setitem__(1, row["problem_ids"][0]),
            lambda row: row.__setitem__("problem_ids_sha256", "tampered"),
            lambda row: row["metrics"].pop("compiler_only"),
            lambda row: row["metrics"]["compiler_only"]["pass_at_k"].pop("128"),
            lambda row: row["metrics"]["compiler_only"]["per_problem"].pop("synthetic-000"),
            lambda row: row["paired"]["standard_to_graph"]["128"]["rescue_loss"].__setitem__("n", 243),
            lambda row: row["paired"]["standard_to_graph"]["128"]["bootstrap"].__setitem__("observed_delta", 1.0),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                summary = _summary()
                mutate(summary)
                with self.assertRaises(CLI.FinalizationContractError):
                    CLI._validate_base_test_summary(
                        summary,
                        protocol=TEST_PROTOCOL,
                        execution_hash="frozen-hash",
                        allowed_statuses={"PENDING_REVERIFICATION"},
                    )

    def test_result_contract_rejects_internal_metric_schema_contradictions(self) -> None:
        mutations = (
            lambda row: row.__setitem__("problem_count", 244.0),
            lambda row: row.__setitem__("samples_per_problem", 128.0),
            lambda row: (
                row["completion"].__setitem__("recorded_trajectories", 0),
                row["completion"].__setitem__("early_stopped_trajectory_count", 244 * 3 * 128),
            ),
            lambda row: row["metrics"]["compiler_only"].pop("total_compiler_calls"),
            lambda row: row["metrics"]["compiler_only"]["pass_at_k"]["128"].__setitem__("n", 244.0),
            lambda row: row["metrics"]["compiler_only"]["pass_at_k"]["128"].__setitem__("solved", False),
            lambda row: row["metrics"]["compiler_only"]["per_problem"]["synthetic-000"].__setitem__("solved", True),
            lambda row: row["metrics"]["compiler_only"]["per_problem"]["synthetic-000"].__setitem__("first_success_sample_index", 0),
            lambda row: row["paired"]["standard_to_graph"]["128"]["bootstrap"].__setitem__("ci", ["garbage"]),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                summary = _summary()
                mutate(summary)
                with self.assertRaises(CLI.FinalizationContractError):
                    CLI._validate_base_test_summary(
                        summary,
                        protocol=TEST_PROTOCOL,
                        execution_hash="frozen-hash",
                        allowed_statuses={"PENDING_REVERIFICATION"},
                    )

    def test_unsolved_problem_cannot_claim_early_stopping(self) -> None:
        summary = _summary()
        metrics = summary["metrics"]["compiler_only"]
        row = metrics["per_problem"]["synthetic-000"]
        row["sample_count"] = 1
        row["compiler_calls"] = 1
        row["model_calls"] = 1
        metrics["total_compiler_calls"] -= 127
        metrics["total_model_calls"] -= 127
        summary["completion"]["recorded_trajectories"] -= 127
        summary["completion"]["early_stopped_trajectory_count"] += 127
        summary["completion"]["early_stopped_group_count"] += 1
        with self.assertRaises(CLI.FinalizationContractError):
            CLI._validate_base_test_summary(
                summary,
                protocol=TEST_PROTOCOL,
                execution_hash="frozen-hash",
                allowed_statuses={"PENDING_REVERIFICATION"},
            )

    def test_bootstrap_ci_must_match_frozen_protocol_and_outcomes(self) -> None:
        mutations = (
            lambda row: row.__setitem__("seed", TEST_PROTOCOL.bootstrap_seed + 1),
            lambda row: row.__setitem__(
                "n_resamples", TEST_PROTOCOL.bootstrap_resamples + 1
            ),
            lambda row: row.update(
                {"ci_low": 0.125, "ci_high": 0.125, "ci": [0.125, 0.125]}
            ),
        )
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                summary = _summary()
                mutate(summary["paired"]["standard_to_graph"]["128"]["bootstrap"])
                with self.assertRaises(CLI.FinalizationContractError):
                    CLI._validate_base_test_summary(
                        summary,
                        protocol=TEST_PROTOCOL,
                        execution_hash="frozen-hash",
                        allowed_statuses={"PENDING_REVERIFICATION"},
                    )

    def test_passed_publication_requires_external_support_artifacts(self) -> None:
        async def embedded_only(**_kwargs: object) -> dict[str, object]:
            return _reverification()

        def embedded_analysis_only(**_kwargs: object) -> dict[str, object]:
            return _passing_analysis()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(CLI.FinalizationContractError):
                self._finalize(
                    root,
                    reverify=embedded_only,
                    analyze=embedded_analysis_only,
                    write_supports=False,
                )
            self.assertFalse((root / "test_summary.json").exists())

    def test_logical_reverification_failure_is_terminal(self) -> None:
        async def fail(**_kwargs: object) -> dict[str, object]:
            return _reverification("FAILED", failure_kind="proof")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "FAILED_REVERIFICATION"):
                self._finalize(root, reverify=fail)
            canonical = json.loads((root / "test_summary.json").read_text())
            self.assertEqual(canonical["status"], "FAILED_REVERIFICATION")
            self.assertTrue(canonical["finalization"]["terminal"])

    def test_structural_reverification_failure_is_terminal(self) -> None:
        async def fail(**_kwargs: object) -> dict[str, object]:
            return _reverification("FAILED")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(RuntimeError):
                self._finalize(root, reverify=fail)
            self.assertEqual(
                json.loads((root / "test_summary.json").read_text())["status"],
                "FAILED_REVERIFICATION",
            )

    def test_infrastructure_reverification_failure_is_retryable_error(self) -> None:
        async def fail(**_kwargs: object) -> dict[str, object]:
            return _reverification("FAILED", failure_kind="infrastructure")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "infrastructure"):
                self._finalize(root, reverify=fail)
            self.assertFalse((root / "test_summary.json").exists())
            stage = self._read_stage(root)
            self.assertEqual(stage["status"], "FINALIZATION_ERROR")
            self.assertTrue(stage["finalization"]["retryable"])

    def test_reverification_exception_records_finalization_error(self) -> None:
        async def fail(**_kwargs: object) -> dict[str, object]:
            raise OSError("synthetic reverify outage")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(OSError):
                self._finalize(root, reverify=fail)
            self.assertFalse((root / "test_summary.json").exists())
            stage = self._read_stage(root)
            self.assertEqual(stage["status"], "FINALIZATION_ERROR")
            self.assertEqual(stage["finalization"]["phase"], "reverification")

    def test_analysis_exception_records_finalization_error(self) -> None:
        def fail(**_kwargs: object) -> dict[str, object]:
            raise ValueError("synthetic analysis failure")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                self._finalize(root, analyze=fail)
            self.assertFalse((root / "test_summary.json").exists())
            stage = self._read_stage(root)
            self.assertEqual(stage["status"], "FINALIZATION_ERROR")
            self.assertEqual(stage["finalization"]["analysis_status"], "ERROR")

    def test_canonical_publication_failure_removes_stage_passed_state(self) -> None:
        original = AtomicArtifactStore.write_json_exclusive

        def fail_canonical(store, relative_path, payload):
            if str(relative_path) == "test_summary.json":
                raise OSError("synthetic canonical write failure")
            return original(store, relative_path, payload)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(
                AtomicArtifactStore, "write_json_exclusive", fail_canonical
            ):
                with self.assertRaises(OSError):
                    self._finalize(root)
            self.assertFalse((root / "test_summary.json").exists())
            self.assertEqual(self._read_stage(root)["status"], "FINALIZATION_ERROR")

    def test_existing_terminal_marker_makes_resume_idempotent(self) -> None:
        calls = 0

        async def should_not_run(**_kwargs: object) -> dict[str, object]:
            nonlocal calls
            calls += 1
            raise AssertionError("reverification should not rerun")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self._finalize(root)
            stage_path = (
                root / "stages" / "test_pass128" / "frozen-hash" / "summary.json"
            )
            stage_path.write_text(
                json.dumps(_summary(), sort_keys=True), encoding="utf-8"
            )
            second = self._finalize(root, reverify=should_not_run)
            self.assertEqual(second, first)
            self.assertEqual(calls, 0)
            self.assertEqual(json.loads(stage_path.read_text()), first)

    def test_existing_failed_terminal_restores_mirror_and_remains_nonzero(self) -> None:
        async def fail(**_kwargs: object) -> dict[str, object]:
            return _reverification("FAILED", failure_kind="proof")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(CLI.TerminalReverificationFailure):
                self._finalize(root, reverify=fail)
            stage_path = (
                root / "stages" / "test_pass128" / "frozen-hash" / "summary.json"
            )
            stage_path.write_text(
                json.dumps(_summary(), sort_keys=True), encoding="utf-8"
            )
            with self.assertRaises(CLI.TerminalReverificationFailure):
                self._finalize(root, reverify=_passing_reverify)
            canonical = json.loads((root / "test_summary.json").read_text())
            mirror = json.loads(stage_path.read_text())
            self.assertEqual(mirror, canonical)
            self.assertEqual(mirror["status"], "FAILED_REVERIFICATION")

    def test_every_operational_failure_kind_is_nonterminal(self) -> None:
        for failure_kind, retryable in (
            ("timeout", True),
            ("resource", True),
            ("configuration", True),
            ("infrastructure", True),
        ):
            with self.subTest(failure_kind=failure_kind):
                async def fail(**_kwargs: object) -> dict[str, object]:
                    return _reverification("FAILED", failure_kind=failure_kind)

                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    with self.assertRaises(CLI.FinalizationOperationalError):
                        self._finalize(root, reverify=fail)
                    self.assertFalse((root / "test_summary.json").exists())
                    finalization = self._read_stage(root)["finalization"]
                    self.assertEqual(finalization["retryable"], retryable)

    def test_proof_and_rejected_failure_kinds_are_terminal(self) -> None:
        for failure_kind in ("proof", "rejected"):
            with self.subTest(failure_kind=failure_kind):
                async def fail(**_kwargs: object) -> dict[str, object]:
                    return _reverification("FAILED", failure_kind=failure_kind)

                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    with self.assertRaises(CLI.TerminalReverificationFailure):
                        self._finalize(root, reverify=fail)
                    self.assertEqual(
                        json.loads((root / "test_summary.json").read_text())["status"],
                        "FAILED_REVERIFICATION",
                    )

    def test_malformed_reverification_is_deterministic_finalization_error(self) -> None:
        async def malformed(**_kwargs: object) -> dict[str, object]:
            return {"schema_version": 1, "status": "FAILED"}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(CLI.FinalizationContractError):
                self._finalize(root, reverify=malformed)
            self.assertFalse((root / "test_summary.json").exists())
            finalization = self._read_stage(root)["finalization"]
            self.assertEqual(finalization["state"], "FINALIZATION_ERROR")
            self.assertFalse(finalization["retryable"])

    def test_none_and_unknown_failure_kinds_are_contract_errors(self) -> None:
        for failure_kind in ("none", "unknown-kind"):
            with self.subTest(failure_kind=failure_kind):
                async def malformed(**_kwargs: object) -> dict[str, object]:
                    return _reverification("FAILED", failure_kind=failure_kind)

                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    with self.assertRaises(CLI.FinalizationContractError):
                        self._finalize(root, reverify=malformed)
                    self.assertFalse((root / "test_summary.json").exists())
                    self.assertFalse(
                        self._read_stage(root)["finalization"]["retryable"]
                    )

    def test_mismatched_reverification_identity_cannot_publish(self) -> None:
        async def mismatched(**_kwargs: object) -> dict[str, object]:
            payload = _reverification()
            payload["protocol_hash"] = "other-protocol"
            return payload

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(CLI.FinalizationContractError):
                self._finalize(root, reverify=mismatched)
            self.assertFalse((root / "test_summary.json").exists())
            self.assertFalse(self._read_stage(root)["finalization"]["retryable"])

    def test_mismatched_base_summary_identity_is_rejected_before_reverification(self) -> None:
        calls = 0

        async def should_not_run(**_kwargs: object) -> dict[str, object]:
            nonlocal calls
            calls += 1
            return _reverification()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad_summary = _summary()
            bad_summary["stage"] = "valid_full_pass128"
            with self.assertRaises(CLI.FinalizationContractError):
                asyncio.run(
                    CLI._finalize_test_stage(
                        dataset_root=root / "synthetic-dataset",
                        artifact_root=root,
                        protocol=TEST_PROTOCOL,
                        execution_hash="frozen-hash",
                        compiler=object(),
                        concurrency=1,
                        summary=bad_summary,
                        reverify=should_not_run,
                        analyze=_passing_analysis,
                    )
                )
            self.assertEqual(calls, 0)
            stage = self._read_stage(root)
            self.assertEqual(stage["status"], "FINALIZATION_ERROR")
            self.assertEqual(stage["finalization"]["phase"], "predecessor_validation")
            self.assertFalse(stage["finalization"]["retryable"])

    def test_mismatched_analysis_identity_cannot_publish(self) -> None:
        def mismatched(**_kwargs: object) -> dict[str, object]:
            payload = _passing_analysis()
            payload["execution_config_hash"] = "other-hash"
            return payload

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(CLI.FinalizationContractError):
                self._finalize(root, analyze=mismatched)
            self.assertFalse((root / "test_summary.json").exists())
            self.assertFalse(self._read_stage(root)["finalization"]["retryable"])

    def test_malformed_existing_terminal_marker_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            AtomicArtifactStore(root).write_json(
                "test_summary.json",
                {"status": "PASSED", "execution_config_hash": "frozen-hash"},
            )
            with self.assertRaises(CLI.FinalizationContractError):
                self._finalize(root)

    def test_tampered_supporting_artifact_hash_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            canonical = self._finalize(root)
            canonical["analysis"]["tampered"] = True
            AtomicArtifactStore(root).write_json("test_summary.json", canonical)
            with self.assertRaises(CLI.FinalizationContractError):
                self._finalize(root)
            stage = self._read_stage(root)
            self.assertEqual(stage["status"], "FINALIZATION_ERROR")
            self.assertEqual(stage["finalization"]["phase"], "canonical_validation")

    def test_mutable_working_support_file_does_not_invalidate_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            canonical = self._finalize(root)
            analysis = json.loads((root / "error_analysis.json").read_text())
            analysis["tampered"] = True
            AtomicArtifactStore(root).write_json("error_analysis.json", analysis)
            resumed = self._finalize(root)
            self.assertEqual(resumed, canonical)
            self.assertEqual(self._read_stage(root), canonical)

    def test_tampered_content_addressed_support_is_rejected_on_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            canonical = self._finalize(root)
            relative_path = canonical["supporting_artifact_manifest"][
                "error_analysis.json"
            ]["path"]
            immutable = root / relative_path
            payload = json.loads(immutable.read_text())
            payload["tampered"] = True
            AtomicArtifactStore(root).write_json(relative_path, payload)
            with self.assertRaises(CLI.FinalizationContractError):
                self._finalize(root)
            self.assertFalse((root / "test_summary.json").exists())
            self.assertTrue((root / "test_summary.invalid.json").exists())
            self.assertEqual(
                self._read_stage(root)["finalization"]["phase"],
                "canonical_validation",
            )

    def test_passed_reverification_requires_defensive_complete_results(self) -> None:
        payload = _reverification()
        payload["successful_record_count"] = 1
        payload["unique_problem_proof_count"] = 1
        payload["reverified_record_count"] = 1
        payload["proof_results"] = [
            {"success": True, "complete": False, "failure_kind": "none"}
        ]
        with self.assertRaises(CLI.FinalizationContractError):
            CLI._validate_reverification(
                payload,
                protocol=TEST_PROTOCOL,
                execution_hash="frozen-hash",
            )

    def test_passed_reverification_requires_affected_record_coverage(self) -> None:
        payload = _reverification()
        payload["successful_record_count"] = 2
        payload["unique_problem_proof_count"] = 1
        payload["reverified_record_count"] = 2
        payload["proof_results"] = [
            {
                "problem_id": "synthetic-000",
                "proof_sha256": "a" * 64,
                "affected_records": 999,
                "success": True,
                "complete": True,
                "failure_kind": "none",
            }
        ]
        with self.assertRaises(CLI.FinalizationContractError):
            CLI._validate_reverification(
                payload,
                protocol=TEST_PROTOCOL,
                execution_hash="frozen-hash",
            )

    def test_passed_reverification_must_cover_every_solved_metric_group(self) -> None:
        summary = _summary()
        problem_id = "synthetic-000"
        for system in CLI.SYSTEMS:
            metrics = summary["metrics"][system]
            problem = metrics["per_problem"][problem_id]
            problem["solved"] = True
            problem["first_success_sample_index"] = 0
            problem["first_success_proof_sha256"] = "a" * 64
            problem["sample_count"] = 1
            problem["success_by_k"] = {
                str(k): True for k in (1, 8, 16, 32, 64, 128)
            }
            problem["compiler_calls"] = 1
            problem["model_calls"] = 1
            metrics["total_compiler_calls"] -= 127
            metrics["total_model_calls"] -= 127
            for k in (1, 8, 16, 32, 64, 128):
                pass_row = metrics["pass_at_k"][str(k)]
                pass_row.update(
                    {
                        "solved": 1,
                        "rate": 1 / 244,
                        "solved_problem_ids": [problem_id],
                        "solved_problem_keys": [["test", problem_id]],
                    }
                )
        summary["completion"]["recorded_trajectories"] -= 3 * 127
        summary["completion"]["early_stopped_trajectory_count"] += 3 * 127
        summary["completion"]["early_stopped_group_count"] += 3
        for pair in summary["paired"].values():
            for row in pair.values():
                row["rescue_loss"]["both_solved"] = 1
                row["rescue_loss"]["neither_solved"] = 243
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(CLI.FinalizationContractError):
                self._finalize(Path(directory), summary=summary)

        def solved_reverification(*, tamper_hash: bool = False):
            async def reverify(**_kwargs: object) -> dict[str, object]:
                payload = _reverification()
                payload["successful_record_count"] = 3
                payload["unique_problem_proof_count"] = 3
                payload["reverified_record_count"] = 3
                payload["proof_results"] = [
                    {
                        "problem_id": problem_id,
                        "system": system,
                        "sample_index": 0,
                        "trajectory_key": [
                            "test_pass128",
                            "test",
                            problem_id,
                            system,
                            0,
                            "frozen-hash",
                        ],
                        "proof_sha256": (
                            "b" * 64
                            if tamper_hash and system == CLI.SYSTEMS[0]
                            else "a" * 64
                        ),
                        "affected_records": 1,
                        "success": True,
                        "complete": True,
                        "failure_kind": "none",
                    }
                    for system in CLI.SYSTEMS
                ]
                return payload

            return reverify

        with tempfile.TemporaryDirectory() as directory:
            result = self._finalize(
                Path(directory),
                summary=copy.deepcopy(summary),
                reverify=solved_reverification(),
            )
            self.assertEqual(result["status"], "PASSED")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(CLI.FinalizationContractError):
                self._finalize(
                    Path(directory),
                    summary=copy.deepcopy(summary),
                    reverify=solved_reverification(tamper_hash=True),
                )

    def test_concurrent_finalizers_cannot_replace_terminal_marker(self) -> None:
        calls: list[str] = []

        async def slow_pass(**_kwargs: object) -> dict[str, object]:
            calls.append("pass")
            await asyncio.sleep(0.02)
            return _reverification()

        async def conflicting_failure(**_kwargs: object) -> dict[str, object]:
            calls.append("failure")
            return _reverification("FAILED", failure_kind="proof")

        async def run(root: Path) -> list[object]:
            async def supported_slow_pass(**kwargs: object) -> dict[str, object]:
                payload = await slow_pass(**kwargs)
                AtomicArtifactStore(root).write_json(
                    "successful_proof_reverification.json", payload
                )
                return payload

            async def supported_conflicting_failure(**kwargs: object) -> dict[str, object]:
                payload = await conflicting_failure(**kwargs)
                AtomicArtifactStore(root).write_json(
                    "successful_proof_reverification.json", payload
                )
                return payload

            common = {
                "dataset_root": root / "synthetic-dataset",
                "artifact_root": root,
                "protocol": TEST_PROTOCOL,
                "execution_hash": "frozen-hash",
                "compiler": object(),
                "concurrency": 1,
                "summary": _summary(),
                "analyze": _passing_analysis,
            }
            return await asyncio.gather(
                CLI._finalize_test_stage(**common, reverify=supported_slow_pass),
                CLI._finalize_test_stage(**common, reverify=supported_conflicting_failure),
                return_exceptions=True,
            )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = asyncio.run(run(root))
            self.assertEqual([item["status"] for item in results], ["PASSED", "PASSED"])
            self.assertEqual(calls, ["pass"])
            canonical = json.loads((root / "test_summary.json").read_text())
            self.assertEqual(self._read_stage(root), canonical)

    def test_exclusive_terminal_publish_restores_winner_on_divergent_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            winner = self._finalize(root)
            canonical_path = root / "test_summary.json"
            winner_bytes = canonical_path.read_bytes()
            predecessor = copy.deepcopy(winner)
            predecessor["publisher_fixture"] = "divergent"
            predecessor.pop("analysis")
            predecessor.pop("supporting_artifact_manifest")
            predecessor["status"] = "VERIFIED_PENDING_ANALYSIS"
            predecessor["finalization"] = {
                "state": "VERIFIED_PENDING_ANALYSIS",
                "terminal": False,
                "phase": "analysis",
                "reverification_status": "PASSED",
                "analysis_status": "NOT_RUN",
                "retryable": True,
                "error": None,
            }

            with self.assertRaises(CLI.TerminalPublicationConflict):
                CLI._publish_test_summary(
                    artifact_root=root,
                    execution_hash="frozen-hash",
                    summary=predecessor,
                    reverification=winner["successful_proof_reverification"],
                    protocol=TEST_PROTOCOL,
                    analysis=winner["analysis"],
                )

            self.assertEqual(canonical_path.read_bytes(), winner_bytes)
            self.assertEqual(self._read_stage(root), winner)

    def test_ordered_state_sequence_is_pending_verified_passed(self) -> None:
        statuses: list[str] = []
        original_write = AtomicArtifactStore.write_json
        original_exclusive = AtomicArtifactStore.write_json_exclusive

        def record_status(store, relative_path, payload):
            if str(relative_path).endswith("summary.json"):
                statuses.append(payload["status"])
            return original_write(store, relative_path, payload)

        def record_exclusive_status(store, relative_path, payload):
            if str(relative_path).endswith("summary.json"):
                statuses.append(payload["status"])
            return original_exclusive(store, relative_path, payload)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            AtomicArtifactStore(root).write_json(
                Path("stages") / "test_pass128" / "frozen-hash" / "summary.json",
                _summary(),
            )
            with mock.patch.object(
                AtomicArtifactStore, "write_json", record_status
            ), mock.patch.object(
                AtomicArtifactStore,
                "write_json_exclusive",
                record_exclusive_status,
            ):
                self._finalize(root)
        self.assertEqual(
            statuses,
            ["PENDING_REVERIFICATION", "VERIFIED_PENDING_ANALYSIS", "PASSED", "PASSED"],
        )

    def test_model_is_closed_on_run_and_finalization_exceptions(self) -> None:
        class Model:
            def __init__(self) -> None:
                self.close_count = 0

            async def aclose(self) -> None:
                self.close_count += 1

        async def run_failure(**_kwargs: object) -> dict[str, object]:
            raise OSError("synthetic run failure")

        async def run_success(**_kwargs: object) -> dict[str, object]:
            return _summary()

        async def finalization_failure(**_kwargs: object) -> dict[str, object]:
            raise CLI.FinalizationContractError("synthetic finalization failure")

        args = SimpleNamespace(
            dataset_root="synthetic-dataset",
            artifact_root="synthetic-artifacts",
            frozen_config="synthetic-frozen.json",
        )
        spec = SimpleNamespace(name="test_pass128")
        for run_stage_fn, finalize_fn, error_type in (
            (run_failure, finalization_failure, OSError),
            (run_success, finalization_failure, CLI.FinalizationContractError),
        ):
            with self.subTest(error_type=error_type.__name__):
                model = Model()
                adapter = SimpleNamespace(model=model, compiler=object())
                with self.assertRaises(error_type):
                    asyncio.run(
                        CLI._execute_run_stage_with_cleanup(
                            args=args,
                            spec=spec,
                            protocol=TEST_PROTOCOL,
                            frozen_payload={"frozen_config_hash": "frozen-hash"},
                            configured_concurrency=1,
                            adapter=adapter,
                            run_stage_fn=run_stage_fn,
                            finalize_fn=finalize_fn,
                        )
                    )
                self.assertEqual(model.close_count, 1)

    def test_cancellation_while_waiting_does_not_leak_lock(self) -> None:
        async def run(root: Path) -> None:
            entered = asyncio.Event()

            async def waiter() -> None:
                async with CLI._finalization_transaction(root):
                    entered.set()

            async with CLI._finalization_transaction(root):
                task = asyncio.create_task(waiter())
                await asyncio.sleep(0.02)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            async with asyncio.timeout(0.25):
                async with CLI._finalization_transaction(root):
                    pass
            self.assertFalse(entered.is_set())

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(run(Path(directory)))

    def test_lock_acquire_does_not_depend_on_default_executor_capacity(self) -> None:
        async def run(root: Path) -> None:
            loop = asyncio.get_running_loop()
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            loop.set_default_executor(executor)
            blocker = threading.Event()
            started = threading.Event()

            def occupy() -> None:
                started.set()
                blocker.wait()

            blocked = loop.run_in_executor(None, occupy)
            while not started.is_set():
                await asyncio.sleep(0)
            try:
                async with asyncio.timeout(0.1):
                    async with CLI._finalization_transaction(root):
                        pass
            finally:
                blocker.set()
                await blocked
                executor.shutdown(wait=True)

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(run(Path(directory)))

    def test_same_task_same_root_transaction_fails_fast(self) -> None:
        async def run(root: Path) -> None:
            async with CLI._finalization_transaction(root):
                with self.assertRaisesRegex(RuntimeError, "non-reentrant"):
                    async with asyncio.timeout(0.1):
                        async with CLI._finalization_transaction(root):
                            pass

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(run(Path(directory)))

    def test_lock_open_failure_does_not_leave_false_reentrancy_marker(self) -> None:
        async def run(root: Path) -> None:
            with mock.patch.object(
                CLI, "_open_finalization_lock", side_effect=OSError("open failed")
            ):
                with self.assertRaises(OSError):
                    async with CLI._finalization_transaction(root):
                        pass
            async with asyncio.timeout(0.1):
                async with CLI._finalization_transaction(root):
                    pass

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(run(Path(directory)))

    def test_contended_lock_uses_bounded_exponential_polling(self) -> None:
        attempts = 0
        sleeps: list[float] = []

        def acquire(_handle) -> bool:
            nonlocal attempts
            attempts += 1
            return attempts >= 5

        async def sleep(delay: float) -> None:
            sleeps.append(delay)

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(CLI, "_try_finalization_lock", side_effect=acquire), mock.patch.object(
                CLI.asyncio, "sleep", side_effect=sleep
            ):
                asyncio.run(self._hold_transaction(Path(directory)))
        self.assertEqual(len(sleeps), 4)
        self.assertEqual(sleeps, sorted(sleeps))
        self.assertLessEqual(max(sleeps), CLI._FINALIZATION_LOCK_MAX_POLL_S)

    def test_unlock_exception_still_closes_lock_handle(self) -> None:
        close_calls = 0
        original_close = CLI._close_finalization_lock

        def close(handle) -> None:
            nonlocal close_calls
            close_calls += 1
            original_close(handle)

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(
                CLI, "_unlock_finalization_lock", side_effect=OSError("unlock")
            ), mock.patch.object(CLI, "_close_finalization_lock", side_effect=close):
                with self.assertRaises(OSError):
                    asyncio.run(self._hold_transaction(Path(directory)))
        self.assertEqual(close_calls, 1)

    def test_close_exception_does_not_leave_kernel_lock_held(self) -> None:
        original_close = CLI._close_finalization_lock
        calls = 0

        def close_then_fail(handle) -> None:
            nonlocal calls
            calls += 1
            original_close(handle)
            if calls == 1:
                raise OSError("close")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(
                CLI, "_close_finalization_lock", side_effect=close_then_fail
            ):
                with self.assertRaises(OSError):
                    asyncio.run(self._hold_transaction(root))
                asyncio.run(self._hold_transaction(root))

    @staticmethod
    async def _hold_transaction(root: Path) -> None:
        async with CLI._finalization_transaction(root):
            pass

    def test_two_real_processes_obey_finalization_flock(self) -> None:
        child_code = r'''
import asyncio, importlib.util, sys, time
from pathlib import Path
script, root, acquired, released, hold = sys.argv[1:]
spec = importlib.util.spec_from_file_location("locking_child", script)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
async def main():
    async with module._finalization_transaction(root):
        Path(acquired).write_text(str(time.monotonic()), encoding="utf-8")
        await asyncio.sleep(float(hold))
    Path(released).write_text(str(time.monotonic()), encoding="utf-8")
asyncio.run(main())
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_acquired = root / "first-acquired"
            first_released = root / "first-released"
            second_acquired = root / "second-acquired"
            second_released = root / "second-released"
            env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
            command = [
                sys.executable,
                "-c",
                child_code,
                str(REPO_ROOT / "scripts" / "reproduce_minif2f_qwen_tool_eval.py"),
                str(root),
            ]
            processes: list[subprocess.Popen] = []
            try:
                first = subprocess.Popen(
                    command + [str(first_acquired), str(first_released), "0.25"],
                    env=env,
                )
                processes.append(first)
                deadline = time.monotonic() + 5
                while not first_acquired.exists() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(first_acquired.exists())
                second = subprocess.Popen(
                    command + [str(second_acquired), str(second_released), "0"],
                    env=env,
                )
                processes.append(second)
                time.sleep(0.05)
                self.assertFalse(second_acquired.exists())
                self.assertEqual(first.wait(timeout=10), 0)
                self.assertEqual(second.wait(timeout=10), 0)
                self.assertGreaterEqual(
                    float(second_acquired.read_text()),
                    float(first_released.read_text()),
                )
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.terminate()
                for process in processes:
                    if process.poll() is None:
                        try:
                            process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=2)

    def test_full_run_stage_resume_cannot_downgrade_terminal_mirror(self) -> None:
        problem = MiniF2FProblem(
            problem_id="synthetic-race",
            split="test",
            formal_statement="theorem synthetic_race : True := by trivial",
            header="",
            informal_statement="Synthetic race fixture.",
            source_index=0,
        )
        spec = StageSpec(
            "test_pass128", "test", 1, 1, requires_frozen_config=True
        )
        frozen = {
            "frozen_config_hash": "frozen-hash",
            "dataset": {"synthetic": True},
        }

        async def attempt(problem, system, sample_index, seed):
            return TrajectoryRecord(
                stage="test_pass128",
                split="test",
                problem_id=problem.problem_id,
                system=system,
                sample_index=sample_index,
                config_hash=protocol_hash(TEST_PROTOCOL),
                seed=seed,
                status="complete",
                success=False,
                final_proof="",
                final_error="synthetic failure",
                compiler_calls=1,
                query_calls=0,
                timed_out=False,
                retrieved_results=[],
                events=[],
                model_calls=1,
            )

        async def run(root: Path) -> None:
            await CLI._finalize_test_stage(
                dataset_root=root / "dataset",
                artifact_root=root,
                protocol=TEST_PROTOCOL,
                execution_hash="frozen-hash",
                compiler=object(),
                concurrency=1,
                summary=_summary(),
                reverify=_passing_reverify,
                analyze=_passing_analysis,
            )
            canonical = json.loads((root / "test_summary.json").read_text())
            await runner_module.run_stage(
                dataset_root=root / "dataset",
                artifact_root=root,
                protocol=TEST_PROTOCOL,
                stage_name="test_pass128",
                attempt=attempt,
                max_concurrency=1,
                frozen_config_path=root / "frozen.json",
            )
            mirror = json.loads(
                (
                    root
                    / "stages"
                    / "test_pass128"
                    / "frozen-hash"
                    / "summary.json"
                ).read_text()
            )
            self.assertEqual(mirror, canonical)

        patches = (
            mock.patch.dict(runner_module.STAGES, {"test_pass128": spec}),
            mock.patch.object(
                runner_module,
                "load_frozen_test_config",
                return_value=(TEST_PROTOCOL, frozen),
            ),
            mock.patch.object(
                runner_module, "current_execution_fingerprint", return_value={}
            ),
            mock.patch.object(
                runner_module, "validation_manifest", return_value=frozen["dataset"]
            ),
            mock.patch.object(runner_module, "_select_problems", return_value=[problem]),
        )
        with tempfile.TemporaryDirectory() as directory:
            with patches[0], patches[1], patches[2], patches[3], patches[4]:
                asyncio.run(run(Path(directory)))

    def test_canonical_commit_marker_is_written_last_and_errors_are_bounded(self) -> None:
        writes: list[str] = []
        original_write = AtomicArtifactStore.write_json
        original_exclusive = AtomicArtifactStore.write_json_exclusive

        def record_write(store, relative_path, payload):
            writes.append(str(relative_path))
            return original_write(store, relative_path, payload)

        def record_exclusive_write(store, relative_path, payload):
            writes.append(str(relative_path))
            return original_exclusive(store, relative_path, payload)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(
                AtomicArtifactStore, "write_json", record_write
            ), mock.patch.object(
                AtomicArtifactStore,
                "write_json_exclusive",
                record_exclusive_write,
            ):
                self._finalize(root)
        self.assertEqual(writes[-1], "test_summary.json")
        bounded = CLI._bounded_finalization_error(RuntimeError("x" * 4096))
        self.assertEqual(len(bounded["message"]), 2048)
        self.assertTrue(bounded["message_truncated"])

    def test_failed_terminal_publication_error_falls_back_to_finalization_error(self) -> None:
        async def fail(**_kwargs: object) -> dict[str, object]:
            return _reverification("FAILED", failure_kind="proof")

        original = AtomicArtifactStore.write_json_exclusive

        def fail_canonical(store, relative_path, payload):
            if str(relative_path) == "test_summary.json":
                raise OSError("synthetic failed-terminal commit failure")
            return original(store, relative_path, payload)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(
                AtomicArtifactStore, "write_json_exclusive", fail_canonical
            ):
                with self.assertRaises(OSError):
                    self._finalize(root, reverify=fail)
            self.assertFalse((root / "test_summary.json").exists())
            stage = self._read_stage(root)
            self.assertEqual(stage["status"], "FINALIZATION_ERROR")
            self.assertEqual(stage["finalization"]["phase"], "publication")

    def test_late_publication_error_recovers_committed_passed_terminal(self) -> None:
        original = AtomicArtifactStore.write_json_exclusive

        def commit_then_error(store, relative_path, payload):
            if str(relative_path) != "test_summary.json":
                return original(store, relative_path, payload)
            result = original(store, relative_path, payload)
            raise OSError("synthetic post-commit durability error")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(
                AtomicArtifactStore, "write_json_exclusive", commit_then_error
            ):
                result = self._finalize(root)
            self.assertEqual(result["status"], "PASSED")
            self.assertEqual(self._read_stage(root), result)

    def test_late_publication_error_recovers_committed_failed_terminal(self) -> None:
        async def fail(**_kwargs: object) -> dict[str, object]:
            return _reverification("FAILED", failure_kind="proof")

        original = AtomicArtifactStore.write_json_exclusive

        def commit_then_error(store, relative_path, payload):
            if str(relative_path) != "test_summary.json":
                return original(store, relative_path, payload)
            result = original(store, relative_path, payload)
            raise OSError("synthetic post-commit durability error")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(
                AtomicArtifactStore, "write_json_exclusive", commit_then_error
            ), self.assertRaises(CLI.TerminalReverificationFailure):
                self._finalize(root, reverify=fail)
            canonical = json.loads((root / "test_summary.json").read_text())
            self.assertEqual(canonical["status"], "FAILED_REVERIFICATION")
            self.assertEqual(self._read_stage(root), canonical)

    def test_recovered_winner_status_controls_terminal_disposition(self) -> None:
        async def proof_failure(**_kwargs: object) -> dict[str, object]:
            return _reverification("FAILED", failure_kind="proof")

        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(
                CLI, "_publish_test_summary", side_effect=OSError("lost race")
            ), mock.patch.object(
                CLI,
                "_recover_publication_failure",
                return_value={"status": "PASSED"},
            ):
                result = self._finalize(Path(directory), reverify=proof_failure)
            self.assertEqual(result["status"], "PASSED")

        with tempfile.TemporaryDirectory() as directory:
            failed_winner = {"status": "FAILED_REVERIFICATION"}
            with mock.patch.object(
                CLI, "_publish_test_summary", side_effect=OSError("lost race")
            ), mock.patch.object(
                CLI,
                "_recover_publication_failure",
                return_value=failed_winner,
            ), self.assertRaises(CLI.TerminalReverificationFailure):
                self._finalize(Path(directory))

    def test_publication_recovery_quarantine_failure_is_fail_closed(self) -> None:
        original = AtomicArtifactStore.write_json_exclusive

        def publish_invalid_then_error(store, relative_path, payload):
            if str(relative_path) != "test_summary.json":
                return original(store, relative_path, payload)
            AtomicArtifactStore(store.root).write_bytes(
                relative_path, b'{"malformed-json"'
            )
            raise OSError("synthetic canonical publication failure")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(
                AtomicArtifactStore,
                "write_json_exclusive",
                publish_invalid_then_error,
            ), mock.patch.object(
                CLI,
                "_quarantine_invalid_canonical",
                side_effect=OSError("synthetic quarantine failure"),
            ), self.assertRaisesRegex(
                CLI.FinalizationContractError, "could not be quarantined"
            ):
                self._finalize(root)
            raw_canonical = (root / "test_summary.json").read_bytes()
            stage_path = (
                root / "stages" / "test_pass128" / "frozen-hash" / "summary.json"
            )
            self.assertEqual(raw_canonical, b'{"malformed-json"')
            self.assertEqual(stage_path.read_bytes(), raw_canonical)


if __name__ == "__main__":
    unittest.main()

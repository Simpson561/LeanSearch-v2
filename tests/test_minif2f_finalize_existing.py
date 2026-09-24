from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from leansearchv2.minif2f_eval.artifacts import AtomicArtifactStore, canonical_json_hash
from leansearchv2.minif2f_eval.runner import FreezeGateError, protocol_hash
from leansearchv2.minif2f_eval.schema import ProtocolConfig


REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "minif2f_finalize_existing_cli_for_test",
    REPO_ROOT / "scripts" / "reproduce_minif2f_qwen_tool_eval.py",
)
assert _SPEC is not None and _SPEC.loader is not None
CLI = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(CLI)


PROTOCOL = ProtocolConfig(bootstrap_resamples=2)


def _strict_unsolved_summary(execution_hash: str) -> dict[str, object]:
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
            "success_by_k": {
                str(k): False for k in (1, 8, 16, 32, 64, 128)
            },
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
    paired = {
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
                "n_resamples": 2,
                "seed": PROTOCOL.bootstrap_seed,
                "confidence": 0.95,
                "observed_delta": 0.0,
                "ci_low": 0.0,
                "ci_high": 0.0,
                "ci": [0.0, 0.0],
            },
        }
        for k in (1, 8, 16, 32, 64, 128)
    }
    total = 244 * 3 * 128
    return {
        "schema_version": 1,
        "stage": "test_pass128",
        "split": "test",
        "protocol_hash": protocol_hash(PROTOCOL),
        "execution_config_hash": execution_hash,
        "problem_count": 244,
        "problem_ids": problem_ids,
        "problem_ids_sha256": canonical_json_hash(problem_ids),
        "samples_per_problem": 128,
        "systems": list(CLI.SYSTEMS),
        "completion": {
            "expected_trajectories": total,
            "recorded_trajectories": total,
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
            label: copy.deepcopy(paired)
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


def _write_frozen_config(root: Path, dataset: dict[str, object]) -> tuple[Path, str]:
    material = {
        "schema_version": 2,
        "status": "FROZEN_FOR_TEST",
        "protocol_hash": protocol_hash(PROTOCOL),
        "protocol": PROTOCOL.to_dict(),
        "identity": {"code": {"git_head": "a" * 40}},
        "dataset": dataset,
        "test_rows_materialized_during_freeze": False,
    }
    execution_hash = canonical_json_hash(material)
    payload = {
        **material,
        "created_at": "synthetic",
        "frozen_config_hash": execution_hash,
    }
    path = root / "frozen.json"
    path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    return path, execution_hash


def _source_attestation() -> dict[str, object]:
    return {
        "status": "VERIFIED",
        "generation_git_commit": "a" * 40,
        "generation_semantic_hash": "generation",
        "protocol_hash": protocol_hash(PROTOCOL),
        "manifest_sha256": "1" * 64,
        "sha256sums_sha256": "2" * 64,
        "archive_filename": "frozen.tar.zst",
        "archive_sha256": "3" * 64,
        "source_file_count": 1,
        "frozen_config_sha256": "4" * 64,
        "schema_version": 1,
    }


class _Guard:
    def assert_unchanged(self) -> None:
        return None


async def _passing_reverify(**kwargs: object) -> dict[str, object]:
    payload = {
        "schema_version": 1,
        "status": "PASSED",
        "stage": "test_pass128",
        "protocol_hash": protocol_hash(PROTOCOL),
        "execution_config_hash": kwargs["execution_hash"],
        "successful_record_count": 0,
        "unique_problem_proof_count": 0,
        "reverified_record_count": 0,
        "failure_count": 0,
        "failures": [],
        "proof_results": [],
    }
    AtomicArtifactStore(kwargs["artifact_root"]).write_json(
        "successful_proof_reverification.json", payload
    )
    return payload


def _passing_analysis(**kwargs: object) -> dict[str, object]:
    payload = {
        "schema_version": 1,
        "status": "PASSED",
        "stage": "test_pass128",
        "protocol_hash": protocol_hash(PROTOCOL),
        "execution_config_hash": kwargs["execution_config_hash"],
        "failure_categories": {system: {} for system in CLI.SYSTEMS},
    }
    AtomicArtifactStore(kwargs["artifact_root"]).write_json(
        "error_analysis.json", payload
    )
    return payload


class FinalizeExistingTestTests(unittest.TestCase):
    def _run(
        self,
        root: Path,
        *,
        summary_builder=None,
        capture_trajectory=None,
        analyze=_passing_analysis,
        reverify=_passing_reverify,
        finalizer_commit: str = "b" * 40,
    ) -> dict[str, object]:
        dataset = {"synthetic": True}
        frozen_path, execution_hash = _write_frozen_config(root, dataset)
        total = 244 * 3 * 128
        capture = capture_trajectory or (
            lambda _path, _hash: (
                {
                    "sha256": "5" * 64,
                    "size_bytes": 123,
                    "physical_record_count": total,
                    "effective_record_count": total,
                },
                [],
                _Guard(),
            )
        )
        builder = summary_builder or (
            lambda **_kwargs: _strict_unsolved_summary(execution_hash)
        )
        return asyncio.run(
            CLI._finalize_existing_test(
                dataset_root=root / "dataset",
                artifact_root=root,
                frozen_config_path=frozen_path,
                frozen_runtime_source_dir=root / "source",
                compiler_factory=lambda _protocol: object(),
                source_verifier=lambda **_kwargs: _source_attestation(),
                dataset_manifest_fn=lambda _root: dataset,
                problem_loader=lambda _root, _split: [],
                capture_trajectory=capture,
                summary_builder=builder,
                finalizer_identity_fn=lambda: {
                    "execution_fingerprint": {
                        "schema_version": 1,
                        "semantic_hash": "f" * 64,
                        "prompt_hash": "e" * 64,
                        "tool_definitions_hash": "d" * 64,
                        "source_files": {"finalizer.py": "c" * 64},
                    },
                    "code_commit": finalizer_commit,
                    "worktree_dirty": False,
                },
                reverify=reverify,
                analyze=analyze,
            )
        )

    def test_successful_publish_never_constructs_model_or_retrieval_and_quarantines_old(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            AtomicArtifactStore(root).write_json("test_summary.json", {"old": True})
            with mock.patch.object(
                CLI, "_LocalAttemptAdapter", side_effect=AssertionError("model called")
            ), mock.patch.object(
                CLI, "QwenToolClient", side_effect=AssertionError("model called")
            ), mock.patch.object(
                CLI, "LeanSearchQueryTool", side_effect=AssertionError("retrieval called")
            ):
                result = self._run(root)
            self.assertEqual(result["status"], "PASSED")
            self.assertEqual(
                result["post_run_provenance"]["generation"]["code_commit"],
                "a" * 40,
            )
            self.assertEqual(
                result["post_run_provenance"]["post_run_finalizer"]["code_commit"],
                "b" * 40,
            )
            self.assertEqual(
                result["post_run_provenance"]["trajectory_input"],
                {
                    "sha256": "5" * 64,
                    "size_bytes": 123,
                    "physical_record_count": 244 * 3 * 128,
                    "effective_record_count": 244 * 3 * 128,
                },
            )
            self.assertTrue((root / "test_summary.invalid.json").is_file())
            self.assertEqual(
                json.loads((root / "test_summary.invalid.json").read_text()),
                {"old": True},
            )

    def test_newer_finalizer_preserves_valid_historical_terminal(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = self._run(root, finalizer_commit="b" * 40)
            canonical_path = root / "test_summary.json"
            canonical_bytes = canonical_path.read_bytes()
            stage_path = next(
                (root / "stages" / "test_pass128").glob("*/summary.json")
            )
            stage_path.write_text('{"stale": true}\n', encoding="utf-8")

            second = self._run(root, finalizer_commit="c" * 40)

            self.assertEqual(second, first)
            self.assertEqual(canonical_path.read_bytes(), canonical_bytes)
            self.assertEqual(
                second["post_run_provenance"]["post_run_finalizer"]["code_commit"],
                "b" * 40,
            )
            self.assertFalse((root / "test_summary.invalid.json").exists())
            self.assertEqual(json.loads(stage_path.read_text()), first)

    def test_prior_manifest_schema_remains_immutable_on_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current = self._run(root, finalizer_commit="b" * 40)
            historical = copy.deepcopy(current)
            for entry in historical["supporting_artifact_manifest"].values():
                entry.pop("path")
            canonical_path = root / "test_summary.json"
            AtomicArtifactStore(root).write_json("test_summary.json", historical)
            historical_bytes = canonical_path.read_bytes()

            resumed = self._run(root, finalizer_commit="c" * 40)

            self.assertEqual(resumed, historical)
            self.assertEqual(canonical_path.read_bytes(), historical_bytes)
            self.assertEqual(
                resumed["post_run_provenance"]["post_run_finalizer"]["code_commit"],
                "b" * 40,
            )
            self.assertFalse((root / "test_summary.invalid.json").exists())

    def test_existing_failed_terminal_restores_mirror_and_remains_nonzero(self) -> None:
        async def proof_failure(**kwargs: object) -> dict[str, object]:
            payload = {
                **await _passing_reverify(**kwargs),
                "status": "FAILED",
                "failure_count": 1,
                "failures": [
                    {"error": "synthetic proof failure", "failure_kind": "proof"}
                ],
            }
            AtomicArtifactStore(kwargs["artifact_root"]).write_json(
                "successful_proof_reverification.json", payload
            )
            return payload

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(CLI.TerminalReverificationFailure):
                self._run(root, reverify=proof_failure)
            canonical = json.loads((root / "test_summary.json").read_text())
            stage_path = next(
                (root / "stages" / "test_pass128").glob("*/summary.json")
            )
            stage_path.write_text('{"stale": true}\n', encoding="utf-8")

            with self.assertRaises(CLI.TerminalReverificationFailure):
                self._run(root, reverify=_passing_reverify)

            self.assertEqual(json.loads(stage_path.read_text()), canonical)
            self.assertEqual(canonical["status"], "FAILED_REVERIFICATION")

    def test_operational_reverification_outcomes_remain_retryable(self) -> None:
        for failure_kind in ("timeout", "resource", "configuration"):
            with self.subTest(failure_kind=failure_kind):
                async def operational_failure(**kwargs: object) -> dict[str, object]:
                    payload = {
                        **await _passing_reverify(**kwargs),
                        "status": "FAILED",
                        "failure_count": 1,
                        "failures": [
                            {
                                "error": "synthetic operational failure",
                                "failure_kind": failure_kind,
                            }
                        ],
                    }
                    AtomicArtifactStore(kwargs["artifact_root"]).write_json(
                        "successful_proof_reverification.json", payload
                    )
                    return payload

                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    with self.assertRaises(CLI.FinalizationOperationalError):
                        self._run(root, reverify=operational_failure)
                    self.assertFalse((root / "test_summary.json").exists())
                    stage_path = next(
                        (root / "stages" / "test_pass128").glob("*/summary.json")
                    )
                    stage = json.loads(stage_path.read_text())
                    self.assertEqual(stage["status"], "FINALIZATION_ERROR")
                    self.assertTrue(stage["finalization"]["retryable"])

    def test_incomplete_input_refuses_before_compiler_creation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            called = False

            def incomplete(**_kwargs: object) -> dict[str, object]:
                summary = _strict_unsolved_summary("unused")
                summary["completion"]["complete"] = False
                return summary

            def compiler_factory(_protocol: ProtocolConfig) -> object:
                nonlocal called
                called = True
                return object()

            dataset = {"synthetic": True}
            frozen_path, _ = _write_frozen_config(root, dataset)
            with self.assertRaisesRegex(
                CLI.FinalizationContractError, "completed trajectory store required"
            ):
                asyncio.run(
                    CLI._finalize_existing_test(
                        dataset_root=root / "dataset",
                        artifact_root=root,
                        frozen_config_path=frozen_path,
                        frozen_runtime_source_dir=root / "source",
                        compiler_factory=compiler_factory,
                        source_verifier=lambda **_kwargs: _source_attestation(),
                        dataset_manifest_fn=lambda _root: dataset,
                        problem_loader=lambda _root, _split: [],
                        capture_trajectory=lambda _path, _hash: (
                            {
                                "sha256": "5" * 64,
                                "size_bytes": 1,
                                "physical_record_count": 1,
                                "effective_record_count": 1,
                            },
                            [],
                            _Guard(),
                        ),
                        summary_builder=incomplete,
                    )
                )
            self.assertFalse(called)

    def test_frozen_config_hash_and_dataset_identity_fail_before_runtime_objects(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = {"synthetic": True}
            frozen_path, _ = _write_frozen_config(root, dataset)
            payload = json.loads(frozen_path.read_text())
            payload["status"] = "TAMPERED"
            frozen_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(
                FreezeGateError, "frozen config content hash does not match"
            ):
                asyncio.run(
                    CLI._finalize_existing_test(
                        dataset_root=root / "dataset",
                        artifact_root=root,
                        frozen_config_path=frozen_path,
                        frozen_runtime_source_dir=root / "source",
                        compiler_factory=lambda _protocol: self.fail(
                            "compiler constructed before frozen hash validation"
                        ),
                        source_verifier=lambda **_kwargs: self.fail(
                            "source inspected after invalid frozen hash"
                        ),
                    )
                )

            frozen_path, _ = _write_frozen_config(root, dataset)
            with self.assertRaisesRegex(
                CLI.FinalizationContractError,
                "benchmark identity differs from frozen test config",
            ):
                asyncio.run(
                    CLI._finalize_existing_test(
                        dataset_root=root / "dataset",
                        artifact_root=root,
                        frozen_config_path=frozen_path,
                        frozen_runtime_source_dir=root / "source",
                        compiler_factory=lambda _protocol: self.fail(
                            "compiler constructed before dataset validation"
                        ),
                        source_verifier=lambda **_kwargs: self.fail(
                            "source inspected after dataset mismatch"
                        ),
                        dataset_manifest_fn=lambda _root: {"synthetic": False},
                    )
                )

    def test_trajectory_change_refuses_and_never_leaves_canonical(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trajectory = root / "trajectory.jsonl"
            trajectory.write_text("stable\n", encoding="utf-8")
            raw = CLI._raw_trajectory_fingerprint(trajectory)
            guard = CLI._TrajectoryInputGuard(trajectory, raw)
            total = 244 * 3 * 128

            def capture(_path: Path, _hash: str):
                return (
                    {
                        "sha256": raw["sha256"],
                        "size_bytes": raw["size_bytes"],
                        "physical_record_count": total,
                        "effective_record_count": total,
                    },
                    [],
                    guard,
                )

            def changing_analysis(**kwargs: object) -> dict[str, object]:
                payload = _passing_analysis(**kwargs)
                trajectory.write_text("changed\n", encoding="utf-8")
                return payload

            with self.assertRaises(CLI.TrajectoryInputChangedError):
                self._run(
                    root,
                    capture_trajectory=capture,
                    analyze=changing_analysis,
                )
            self.assertFalse((root / "test_summary.json").exists())
            state_path = next(
                (root / "stages" / "test_pass128").glob("*/summary.json")
            )
            state = json.loads(state_path.read_text())
            self.assertEqual(
                state["finalization"]["phase"], "trajectory_input_stability"
            )

    def test_frozen_archive_tamper_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "bundle"
            (source / "src").mkdir(parents=True)
            source_file = source / "src" / "generation.py"
            source_file.write_text("generation = True\n", encoding="utf-8")
            source_sha = hashlib.sha256(source_file.read_bytes()).hexdigest()
            generation_fingerprint = {
                "schema_version": 1,
                "semantic_hash": "c" * 64,
                "source_files": {"src/generation.py": source_sha},
            }
            protocol = ProtocolConfig(execution_fingerprint=generation_fingerprint)
            frozen_payload = {
                "identity": {"code": {"git_head": "a" * 40}}
            }
            frozen_config = root / "frozen.json"
            frozen_config.write_text("{}\n", encoding="utf-8")
            frozen_config_sha = hashlib.sha256(frozen_config.read_bytes()).hexdigest()
            manifest = {
                "schema_version": 1,
                "status": "RECOVERED_EXACT",
                "files": [
                    {
                        "path": "src/generation.py",
                        "frozen_sha256": source_sha,
                        "archived_sha256": source_sha,
                        "archived_matches_frozen": True,
                    }
                ],
                "frozen_identity": {
                    "execution_semantic_hash": "c" * 64,
                    "protocol_hash": protocol_hash(protocol),
                    "git_head_recorded_at_freeze": "a" * 40,
                },
                "archive": {"filename": "frozen.tar.zst"},
                "attestation_sources": {
                    "frozen_test_config": {"sha256": frozen_config_sha}
                },
            }
            manifest_path = source / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            (source / "SHA256SUMS").write_text(
                f"{manifest_sha}  manifest.json\n"
                f"{source_sha}  src/generation.py\n",
                encoding="utf-8",
            )
            archive = source / "frozen.tar.zst"
            subprocess.run(
                [
                    "tar",
                    "--zstd",
                    "-cf",
                    str(archive),
                    "-C",
                    str(source),
                    "manifest.json",
                    "SHA256SUMS",
                    "src/generation.py",
                ],
                check=True,
                capture_output=True,
            )
            archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
            (source / "frozen.tar.zst.sha256").write_text(
                f"{archive_sha}  frozen.tar.zst\n", encoding="utf-8"
            )
            verified = CLI._verify_frozen_runtime_source(
                source_dir=source,
                frozen_config_path=frozen_config,
                frozen_payload=frozen_payload,
                protocol=protocol,
            )
            self.assertEqual(verified["status"], "VERIFIED")
            archive.write_bytes(b"tampered")
            with self.assertRaisesRegex(
                CLI.FinalizationContractError, "archive checksum mismatch"
            ):
                CLI._verify_frozen_runtime_source(
                    source_dir=source,
                    frozen_config_path=frozen_config,
                    frozen_payload=frozen_payload,
                    protocol=protocol,
                )


if __name__ == "__main__":
    unittest.main()

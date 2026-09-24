from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from leansearchv2.minif2f_eval import benchmark
from leansearchv2.minif2f_eval.artifacts import TrajectoryStore, canonical_json_hash
from leansearchv2.minif2f_eval.fingerprint import current_execution_fingerprint
from leansearchv2.minif2f_eval.runner import (
    STAGES,
    SYSTEMS,
    FreezeGateError,
    IncompleteStageError,
    StageContractError,
    StageSpec,
    freeze_test_config,
    protocol_hash,
    run_stage,
    stage_spec,
    validation_manifest,
    write_analysis_artifacts,
    write_protocol_artifact,
    _smoke_readiness,
)
from leansearchv2.minif2f_eval.schema import ProtocolConfig, TrajectoryRecord
from leansearchv2.minif2f_eval.trajectory import sample_seed


REPO_ROOT = Path(__file__).resolve().parents[1]


def _row(problem_id: str, split: str) -> dict[str, str]:
    return {
        "id": problem_id,
        "split": split,
        "formal_statement": f"theorem {problem_id} : True := sorry",
        "header": "import Mathlib\n\n",
        "nl_statement": "Prove True.",
        "nl_proof": "private reference proof",
    }


def _dataset(root: Path, valid_count: int = 50, test_count: int = 4) -> Path:
    data = root / "data"
    data.mkdir(parents=True)
    (data / "validation-00000-of-00001.jsonl").write_text(
        "".join(
            json.dumps(_row(f"v{index:03d}", "validation")) + "\n"
            for index in range(valid_count)
        ),
        encoding="utf-8",
    )
    (data / "test-00000-of-00001.jsonl").write_text(
        "".join(
            json.dumps(_row(f"t{index:03d}", "test")) + "\n"
            for index in range(test_count)
        ),
        encoding="utf-8",
    )
    return root


def _protocol(**overrides) -> ProtocolConfig:
    values = {
        "base_seed": 73,
        "infrastructure_retries": 1,
        "bootstrap_resamples": 10,
        "bootstrap_seed": 91,
    }
    values.update(overrides)
    return ProtocolConfig(**values)


def _record(
    protocol: ProtocolConfig,
    spec: StageSpec,
    problem_id: str,
    system: str,
    sample_index: int,
    *,
    status: str = "complete",
    success: bool = False,
) -> TrajectoryRecord:
    return TrajectoryRecord(
        stage=spec.name,
        split=spec.split,
        problem_id=problem_id,
        system=system,
        sample_index=sample_index,
        config_hash=protocol_hash(protocol),
        seed=sample_seed(protocol.base_seed, problem_id, sample_index),
        status=status,
        success=success,
        final_proof="by trivial" if success else "",
        final_error="" if status == "complete" else "temporary service failure",
        compiler_calls=1,
        query_calls=0 if system == "compiler_only" else 1,
        timed_out=False,
        retrieved_results=[],
        events=(
            [
                {
                    "type": "compiler",
                    "result": {
                        "success": success,
                        "failure_kind": "none" if success else "proof",
                    },
                }
            ]
            + (
                [
                    {
                        "type": "query",
                        "result": {"error": None, "failure_kind": "none"},
                    }
                ]
                if system != "compiler_only"
                else []
            )
        ),
        model_calls=1,
    )


def _seed_complete_stage(
    dataset_root: Path,
    artifact_root: Path,
    protocol: ProtocolConfig,
    spec: StageSpec,
) -> None:
    problems = benchmark.load_minif2f(dataset_root, spec.split)
    if spec.problem_count is not None:
        problems = problems[: spec.problem_count]
    path = (
        artifact_root
        / "stages"
        / spec.name
        / protocol_hash(protocol)
        / "trajectories.jsonl"
    )
    store = TrajectoryStore(path, protocol_hash(protocol))
    for problem in problems:
        for system in SYSTEMS:
            for sample in range(spec.samples_per_problem):
                store.append(_record(protocol, spec, problem.problem_id, system, sample))


class StageContractTests(unittest.TestCase):
    def test_exact_stage_contracts(self) -> None:
        expected = {
            "smoke": ("valid", 5, 4, 60),
            "valid_20_pass16": ("valid", 20, 16, 960),
            "valid_50_pass32": ("valid", 50, 32, 4800),
            "valid_full_pass128": ("valid", None, 128, None),
            "test_pass128": ("test", None, 128, None),
        }
        for name, (split, count, samples, total) in expected.items():
            with self.subTest(stage=name):
                spec = stage_spec(name)
                self.assertEqual(
                    (spec.split, spec.problem_count, spec.samples_per_problem),
                    (split, count, samples),
                )
                if total is not None:
                    self.assertEqual(count * samples * len(SYSTEMS), total)
        self.assertTrue(stage_spec("test_pass128").requires_frozen_config)
        with self.assertRaisesRegex(ValueError, "unknown MiniF2F stage"):
            stage_spec("train")

    def test_validation_manifest_never_loads_test_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = _dataset(Path(tmp))
            original = benchmark.load_minif2f

            def guarded(dataset_root, split):
                if split == "test":
                    raise AssertionError("test rows were materialized")
                return original(dataset_root, split)

            with mock.patch.object(benchmark, "load_minif2f", side_effect=guarded):
                manifest = validation_manifest(root)

        self.assertFalse(manifest["test_rows_materialized"])
        self.assertFalse(
            manifest["splits"]["test_source_attestation"]["rows_materialized"]
        )
        self.assertEqual(manifest["validation_subsets"]["5"]["problem_ids"][0], "v000")
        self.assertNotIn("problem_ids", manifest["splits"]["test_source_attestation"])

    def test_protocol_artifact_is_content_addressed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            payload = write_protocol_artifact(_protocol(), tmp)
            saved = json.loads((Path(tmp) / "protocol.json").read_text())
        self.assertEqual(payload, saved)
        self.assertEqual(saved["protocol_hash"], canonical_json_hash(saved["protocol"]))
        self.assertEqual(set(saved["tool_definitions"]), set(SYSTEMS))


class StageExecutionTests(unittest.IsolatedAsyncioTestCase):
    def test_smoke_readiness_requires_real_tool_events(self) -> None:
        malformed = [
            {
                "system": system,
                "compiler_calls": 1,
                "query_calls": 1 if system != "compiler_only" else 0,
                "events": [{"type": "tool_error", "name": "compile_lean"}],
            }
            for system in SYSTEMS
        ]
        readiness = _smoke_readiness(malformed)
        self.assertEqual(readiness["status"], "FAILED")
        self.assertEqual(readiness["compiler_call_coverage"], 0)
        self.assertEqual(readiness["query_call_coverage"], 0)

    async def test_smoke_early_stops_and_exact_resume_skips(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = _dataset(root / "dataset")
            artifacts = root / "artifacts"
            protocol = _protocol()
            calls: list[tuple[str, str, int, int]] = []

            async def attempt(problem, system, sample_index, seed):
                calls.append((problem.problem_id, system, sample_index, seed))
                return _record(
                    protocol,
                    stage_spec("smoke"),
                    problem.problem_id,
                    system,
                    sample_index,
                    success=sample_index == 0,
                )

            first = await run_stage(
                dataset_root=dataset,
                artifact_root=artifacts,
                protocol=protocol,
                stage_name="smoke",
                attempt=attempt,
                max_concurrency=4,
            )
            self.assertEqual(len(calls), 15)
            self.assertTrue(first["completion"]["complete"])
            self.assertEqual(first["completion"]["expected_trajectories"], 60)
            self.assertEqual(first["completion"]["recorded_trajectories"], 15)
            self.assertEqual(first["completion"]["missing_count"], 0)
            self.assertEqual(
                first["completion"]["early_stopped_trajectory_count"], 45
            )
            self.assertEqual(first["completion"]["early_stopped_group_count"], 15)
            await run_stage(
                dataset_root=dataset,
                artifact_root=artifacts,
                protocol=protocol,
                stage_name="smoke",
                attempt=attempt,
                max_concurrency=2,
            )
            self.assertEqual(len(calls), 15)
            self.assertTrue((artifacts / "smoke_summary.json").is_file())

    async def test_unsolved_groups_run_the_full_deterministic_budget(self) -> None:
        tiny = StageSpec("smoke", "valid", 1, 4)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            STAGES, {"smoke": tiny}
        ):
            root = Path(tmp)
            dataset = _dataset(root / "dataset", valid_count=1)
            protocol = _protocol()
            calls: list[tuple[str, int, int]] = []

            async def attempt(problem, system, sample_index, seed):
                calls.append((system, sample_index, seed))
                return _record(
                    protocol, tiny, problem.problem_id, system, sample_index
                )

            summary = await run_stage(
                dataset_root=dataset,
                artifact_root=root / "artifacts",
                protocol=protocol,
                stage_name="smoke",
                attempt=attempt,
                max_concurrency=3,
            )

        self.assertEqual(len(calls), 12)
        for system in SYSTEMS:
            self.assertEqual(
                [index for found, index, _seed in calls if found == system],
                [0, 1, 2, 3],
            )
        self.assertTrue(summary["completion"]["complete"])
        self.assertEqual(summary["completion"]["early_stopped_group_count"], 0)

    async def test_resume_continues_failure_prefix_and_stops_at_success(self) -> None:
        tiny = StageSpec("smoke", "valid", 1, 4)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            STAGES, {"smoke": tiny}
        ):
            root = Path(tmp)
            dataset = _dataset(root / "dataset", valid_count=1)
            artifacts = root / "artifacts"
            protocol = _protocol()
            path = (
                artifacts
                / "stages"
                / "smoke"
                / protocol_hash(protocol)
                / "trajectories.jsonl"
            )
            store = TrajectoryStore(path, protocol_hash(protocol))
            for system in SYSTEMS:
                store.append(_record(protocol, tiny, "v000", system, 0))
            calls: list[tuple[str, int, int]] = []

            async def attempt(problem, system, sample_index, seed):
                calls.append((system, sample_index, seed))
                return _record(
                    protocol,
                    tiny,
                    problem.problem_id,
                    system,
                    sample_index,
                    success=True,
                )

            summary = await run_stage(
                dataset_root=dataset,
                artifact_root=artifacts,
                protocol=protocol,
                stage_name="smoke",
                attempt=attempt,
                max_concurrency=3,
            )
            await run_stage(
                dataset_root=dataset,
                artifact_root=artifacts,
                protocol=protocol,
                stage_name="smoke",
                attempt=attempt,
                max_concurrency=3,
            )

        self.assertEqual([(system, index) for system, index, _ in calls], [
            (system, 1) for system in SYSTEMS
        ])
        self.assertTrue(summary["completion"]["complete"])
        self.assertEqual(summary["completion"]["recorded_trajectories"], 6)

    async def test_concurrent_workers_never_run_a_later_index_after_success(self) -> None:
        tiny = StageSpec("smoke", "valid", 2, 8)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            STAGES, {"smoke": tiny}
        ):
            root = Path(tmp)
            dataset = _dataset(root / "dataset", valid_count=2)
            protocol = _protocol()
            active = 0
            maximum_active = 0
            calls: dict[tuple[str, str], list[int]] = {}

            async def attempt(problem, system, sample_index, seed):
                nonlocal active, maximum_active
                active += 1
                maximum_active = max(maximum_active, active)
                await asyncio.sleep(0.001)
                active -= 1
                calls.setdefault((problem.problem_id, system), []).append(sample_index)
                return _record(
                    protocol,
                    tiny,
                    problem.problem_id,
                    system,
                    sample_index,
                    success=sample_index == 1,
                )

            summary = await run_stage(
                dataset_root=dataset,
                artifact_root=root / "artifacts",
                protocol=protocol,
                stage_name="smoke",
                attempt=attempt,
                max_concurrency=6,
            )

        self.assertGreater(maximum_active, 1)
        self.assertEqual(len(calls), 6)
        self.assertTrue(all(indices == [0, 1] for indices in calls.values()))
        self.assertEqual(summary["completion"]["recorded_trajectories"], 12)

    async def test_resume_rejects_noncontiguous_existing_samples(self) -> None:
        tiny = StageSpec("smoke", "valid", 1, 4)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            STAGES, {"smoke": tiny}
        ):
            root = Path(tmp)
            dataset = _dataset(root / "dataset", valid_count=1)
            artifacts = root / "artifacts"
            protocol = _protocol()
            path = (
                artifacts
                / "stages"
                / "smoke"
                / protocol_hash(protocol)
                / "trajectories.jsonl"
            )
            TrajectoryStore(path, protocol_hash(protocol)).append(
                _record(protocol, tiny, "v000", SYSTEMS[0], 1)
            )

            async def never(*args):
                raise AssertionError("invalid resume must not schedule attempts")

            with self.assertRaisesRegex(StageContractError, "noncontiguous"):
                await run_stage(
                    dataset_root=dataset,
                    artifact_root=artifacts,
                    protocol=protocol,
                    stage_name="smoke",
                    attempt=never,
                )

    async def test_infrastructure_retry_reuses_seed_and_key(self) -> None:
        tiny = StageSpec("smoke", "valid", 1, 1)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            STAGES, {"smoke": tiny}
        ):
            root = Path(tmp)
            dataset = _dataset(root / "dataset", valid_count=1)
            protocol = _protocol(infrastructure_retries=1)
            seen: dict[tuple[str, str, int], list[int]] = {}

            async def attempt(problem, system, sample_index, seed):
                key = (problem.problem_id, system, sample_index)
                seen.setdefault(key, []).append(seed)
                status = "infrastructure_error" if len(seen[key]) == 1 else "complete"
                return _record(
                    protocol,
                    tiny,
                    problem.problem_id,
                    system,
                    sample_index,
                    status=status,
                )

            summary = await run_stage(
                dataset_root=dataset,
                artifact_root=root / "artifacts",
                protocol=protocol,
                stage_name="smoke",
                attempt=attempt,
                max_concurrency=3,
            )
        self.assertTrue(summary["completion"]["complete"])
        self.assertTrue(all(len(values) == 2 for values in seen.values()))
        self.assertTrue(all(values[0] == values[1] for values in seen.values()))

    async def test_validation_requires_same_protocol_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = _dataset(root / "dataset")

            async def never(*args):
                raise AssertionError("attempt must not run before predecessor")

            with self.assertRaisesRegex(StageContractError, "smoke.*complete"):
                await run_stage(
                    dataset_root=dataset,
                    artifact_root=root / "artifacts",
                    protocol=_protocol(),
                    stage_name="valid_20_pass16",
                    attempt=never,
                )

    async def test_exhausted_infrastructure_failure_blocks_completion(self) -> None:
        tiny = StageSpec("smoke", "valid", 1, 1)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            STAGES, {"smoke": tiny}
        ):
            root = Path(tmp)
            dataset = _dataset(root / "dataset", valid_count=1)
            protocol = _protocol(infrastructure_retries=0)

            async def attempt(problem, system, sample_index, seed):
                return _record(
                    protocol,
                    tiny,
                    problem.problem_id,
                    system,
                    sample_index,
                    status="infrastructure_error",
                )

            with self.assertRaisesRegex(IncompleteStageError, "incomplete"):
                await run_stage(
                    dataset_root=dataset,
                    artifact_root=root / "artifacts",
                    protocol=protocol,
                    stage_name="smoke",
                    attempt=attempt,
                    max_concurrency=3,
                )
            summary = json.loads(
                (root / "artifacts" / "smoke_summary.json").read_text()
            )
            self.assertEqual(summary["status"], "INCOMPLETE")
            self.assertEqual(summary["completion"]["infrastructure_error_count"], 3)

            calls = 0

            async def recovered(problem, system, sample_index, seed):
                nonlocal calls
                calls += 1
                return _record(
                    protocol,
                    tiny,
                    problem.problem_id,
                    system,
                    sample_index,
                    status="complete",
                )

            resumed = await run_stage(
                dataset_root=dataset,
                artifact_root=root / "artifacts",
                protocol=protocol,
                stage_name="smoke",
                attempt=recovered,
                max_concurrency=3,
            )
            self.assertEqual(calls, 3)
            self.assertEqual(resumed["status"], "PASSED")
            self.assertTrue(resumed["completion"]["complete"])
            self.assertEqual(
                resumed["completion"]["infrastructure_error_count"], 0
            )

    async def test_test_refuses_missing_or_drifted_freeze_before_row_load(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = _dataset(root / "dataset")
            artifacts = root / "artifacts"
            protocol = _protocol()

            async def never(*args):
                raise AssertionError("attempt must not run")

            with mock.patch(
                "leansearchv2.minif2f_eval.runner.load_minif2f",
                side_effect=AssertionError("test rows were materialized"),
            ):
                with self.assertRaisesRegex(FreezeGateError, "requires --frozen-config"):
                    await run_stage(
                        dataset_root=dataset,
                        artifact_root=artifacts,
                        protocol=protocol,
                        stage_name="test_pass128",
                        attempt=never,
                    )
                frozen = artifacts / "frozen.json"
                frozen.parent.mkdir(parents=True)
                frozen.write_text(
                    json.dumps(
                        {
                            "frozen_config_hash": "bad",
                            "protocol_hash": protocol_hash(protocol),
                            "protocol": protocol.to_dict(),
                            "identity": {},
                            "dataset": {},
                        }
                    )
                )
                with self.assertRaisesRegex(FreezeGateError, "content hash"):
                    await run_stage(
                        dataset_root=dataset,
                        artifact_root=artifacts,
                        protocol=protocol,
                        stage_name="test_pass128",
                        attempt=never,
                        frozen_config_path=frozen,
                    )


class FreezeAndAnalysisTests(unittest.IsolatedAsyncioTestCase):
    def _identity(self) -> dict[str, dict]:
        return {
            name: {"id": name}
            for name in ("model", "benchmark", "lean", "retrieval", "code", "hardware")
        }

    async def test_freeze_then_small_test_stage_and_analysis(self) -> None:
        protocol = _protocol(execution_fingerprint=current_execution_fingerprint())
        small_test = StageSpec(
            "test_pass128", "test", 2, 2, requires_frozen_config=True
        )
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(
            STAGES, {"test_pass128": small_test}
        ):
            root = Path(tmp)
            dataset = _dataset(root / "dataset", valid_count=50, test_count=2)
            artifacts = root / "artifacts"
            _seed_complete_stage(dataset, artifacts, protocol, stage_spec("smoke"))
            _seed_complete_stage(
                dataset, artifacts, protocol, stage_spec("valid_50_pass32")
            )
            original = benchmark.load_minif2f

            def guarded(dataset_root, split):
                if split == "test":
                    raise AssertionError("freeze materialized test rows")
                return original(dataset_root, split)

            with mock.patch.object(benchmark, "load_minif2f", side_effect=guarded):
                frozen = freeze_test_config(
                    dataset_root=dataset,
                    artifact_root=artifacts,
                    protocol=protocol,
                    identity=self._identity(),
                    require_pinned_dataset=False,
                )
                frozen_again = freeze_test_config(
                    dataset_root=dataset,
                    artifact_root=artifacts,
                    protocol=protocol,
                    identity=self._identity(),
                    require_pinned_dataset=False,
                )
            self.assertFalse(frozen["test_rows_materialized_during_freeze"])
            self.assertEqual(frozen_again, frozen)

            async def attempt(problem, system, sample_index, seed):
                return _record(
                    protocol,
                    small_test,
                    problem.problem_id,
                    system,
                    sample_index,
                    success=sample_index == 1,
                )

            summary = await run_stage(
                dataset_root=dataset,
                artifact_root=artifacts,
                protocol=protocol,
                stage_name="test_pass128",
                attempt=attempt,
                max_concurrency=2,
                frozen_config_path=artifacts / "frozen_test_config.json",
            )
            self.assertTrue(summary["completion"]["complete"])
            self.assertEqual(summary["completion"]["expected_trajectories"], 12)
            for relative in (
                "stages/test_pass128/"
                + frozen["frozen_config_hash"]
                + "/summary.json",
            ):
                self.assertTrue((artifacts / relative).is_file(), relative)
            self.assertFalse((artifacts / "test_summary.json").exists())

    def test_freeze_requires_identity_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = _dataset(root / "dataset")
            with self.assertRaisesRegex(FreezeGateError, "identity.*model"):
                freeze_test_config(
                    dataset_root=dataset,
                    artifact_root=root / "artifacts",
                    protocol=_protocol(),
                    identity={},
                    require_pinned_dataset=False,
                )

    def test_analysis_writes_failure_categories(self) -> None:
        protocol = _protocol()
        spec = StageSpec("test_pass128", "test", 1, 1, requires_frozen_config=True)
        records = [
            _record(protocol, spec, "p", system, 0, success=system == "compiler_only").to_dict()
            for system in SYSTEMS
        ]
        with tempfile.TemporaryDirectory() as tmp:
            analysis = write_analysis_artifacts(tmp, spec, protocol, records)
            saved = json.loads((Path(tmp) / "error_analysis.json").read_text())
        self.assertEqual(analysis, saved)
        self.assertEqual(saved["usage_heuristic"], "textual_identifier_match")


class RunnerCliTests(unittest.TestCase):
    def test_cli_exposes_required_subcommands(self) -> None:
        completed = subprocess.run(
            [sys.executable, "scripts/reproduce_minif2f_qwen_tool_eval.py", "--help"],
            cwd=REPO_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for command in ("audit", "tool-smoke", "write-protocol", "run-stage", "freeze", "analyze"):
            self.assertIn(command, completed.stdout)


if __name__ == "__main__":
    unittest.main()

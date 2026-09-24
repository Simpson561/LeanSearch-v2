from __future__ import annotations

import concurrent.futures
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from leansearchv2.minif2f_eval.artifacts import (
    ArtifactCorruptionError,
    AtomicArtifactStore,
    ConfigHashMismatchError,
    TrajectoryConflictError,
    TrajectoryStore,
    canonical_json_hash,
)
from leansearchv2.minif2f_eval.schema import TrajectoryRecord, record_key


def _trajectory(
    *,
    config_hash: str = "config-a",
    split: str = "valid",
    final_error: str = "",
    problem_id: str = "duplicate_across_splits",
    sample_index: int = 3,
) -> TrajectoryRecord:
    return TrajectoryRecord(
        stage="valid_20_pass16",
        split=split,
        problem_id=problem_id,
        system="compiler_plus_graph_query",
        sample_index=sample_index,
        config_hash=config_hash,
        seed=903,
        status="complete",
        success=False,
        final_proof="by omega",
        final_error=final_error,
        compiler_calls=2,
        query_calls=1,
        timed_out=False,
        retrieved_results=[{"name": "Nat.add_comm"}],
        events=[{"kind": "model_response"}],
        model_calls=1,
        token_usage={"prompt_tokens": 10, "completion_tokens": 4},
        elapsed_s=1.25,
    )


class CanonicalHashTests(unittest.TestCase):
    def test_hash_ignores_mapping_insertion_order_recursively(self) -> None:
        left = {
            "model": {"revision": "abc", "name": "Qwen"},
            "budgets": {"compiler": 8, "query": 3},
        }
        right = {
            "budgets": {"query": 3, "compiler": 8},
            "model": {"name": "Qwen", "revision": "abc"},
        }

        self.assertEqual(canonical_json_hash(left), canonical_json_hash(right))
        self.assertEqual(len(canonical_json_hash(left)), 64)
        self.assertNotEqual(
            canonical_json_hash(left),
            canonical_json_hash({**right, "budgets": {"query": 4, "compiler": 8}}),
        )

    def test_hash_accepts_typed_schema_records(self) -> None:
        record = _trajectory()
        self.assertEqual(canonical_json_hash(record), canonical_json_hash(record.to_dict()))


class AtomicArtifactStoreTests(unittest.TestCase):
    def test_atomic_json_round_trip_creates_parent_and_fsyncs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = AtomicArtifactStore(root)
            payload = {"unicode": "∀ x", "nested": {"value": 1}}

            with mock.patch(
                "leansearchv2.minif2f_eval.artifacts.os.fsync", wraps=__import__("os").fsync
            ) as fsync:
                path = store.write_json("nested/protocol.json", payload)

            self.assertEqual(path, root / "nested" / "protocol.json")
            self.assertEqual(store.read_json("nested/protocol.json"), payload)
            self.assertGreaterEqual(fsync.call_count, 1)
            self.assertEqual(list((root / "nested").glob("*.tmp")), [])

    def test_artifact_paths_cannot_escape_the_store_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AtomicArtifactStore(tmp)
            with self.assertRaisesRegex(ValueError, "outside"):
                store.write_json("../escaped.json", {})

    def test_exclusive_json_publish_is_atomic_and_never_overwrites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = AtomicArtifactStore(tmp)
            barrier = threading.Barrier(2)

            def publish(value: int) -> tuple[str, int]:
                barrier.wait(timeout=2)
                try:
                    store.write_json_exclusive("terminal.json", {"value": value})
                except FileExistsError:
                    return "conflict", value
                return "published", value

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                outcomes = list(executor.map(publish, (1, 2)))

            self.assertEqual(
                sorted(status for status, _value in outcomes),
                ["conflict", "published"],
            )
            winner = next(value for status, value in outcomes if status == "published")
            self.assertEqual(store.read_json("terminal.json"), {"value": winner})
            self.assertEqual(list(Path(tmp).glob(".terminal.json.*.tmp")), [])


class TrajectoryStoreTests(unittest.TestCase):
    def test_append_rejects_malformed_trajectory_mappings_before_writing(self) -> None:
        valid = _trajectory().to_dict()
        cases = {
            "missing success": ({key: value for key, value in valid.items() if key != "success"}, "success.*required"),
            "string success": ({**valid, "success": "false"}, "success.*bool"),
            "bool sample index": ({**valid, "sample_index": True}, "sample_index.*int"),
            "invalid status": ({**valid, "status": "failed"}, "status.*complete.*infrastructure_error"),
            "retrieved results object": ({**valid, "retrieved_results": {}}, "retrieved_results.*list"),
            "malformed event": ({**valid, "events": [[]]}, "events.*object"),
            "token usage list": ({**valid, "token_usage": []}, "token_usage.*dict"),
        }
        for case_name, (payload, message) in cases.items():
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "trajectories.jsonl"
                store = TrajectoryStore(path, config_hash="config-a")
                with self.assertRaisesRegex(ValueError, message):
                    store.append(payload)
                self.assertFalse(path.exists())

    def test_open_rejects_schema_invalid_existing_records_as_corruption(self) -> None:
        valid = _trajectory().to_dict()
        cases = {
            "missing success": ({key: value for key, value in valid.items() if key != "success"}, "success.*required"),
            "string timed_out": ({**valid, "timed_out": "false"}, "timed_out.*bool"),
            "bool compiler calls": ({**valid, "compiler_calls": True}, "compiler_calls.*int"),
            "invalid status": ({**valid, "status": "failed"}, "status.*complete.*infrastructure_error"),
            "events object": ({**valid, "events": {}}, "events.*list"),
            "token usage list": ({**valid, "token_usage": []}, "token_usage.*dict"),
        }
        for case_name, (payload, message) in cases.items():
            with self.subTest(case=case_name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "trajectories.jsonl"
                path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ArtifactCorruptionError, message):
                    TrajectoryStore(path, config_hash="config-a")

    def test_sequential_appends_do_not_reparse_old_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectories.jsonl"
            store = TrajectoryStore(path, config_hash="config-a")
            with mock.patch(
                "leansearchv2.minif2f_eval.artifacts.json.loads", wraps=json.loads
            ) as loads:
                for sample_index in range(3):
                    store.append(_trajectory(sample_index=sample_index))

            self.assertEqual(loads.call_count, 3)
            self.assertEqual(len(store), 3)

    def test_two_store_instances_incrementally_observe_appends_and_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectories.jsonl"
            first = TrajectoryStore(path, config_hash="config-a")
            second = TrajectoryStore(path, config_hash="config-a")
            first_record = _trajectory(sample_index=0)
            second_record = _trajectory(sample_index=1)

            first.append(first_record)
            self.assertEqual(second.records, [first_record.to_dict()])
            second.append(second_record)
            self.assertEqual(len(first), 2)

            conflict = _trajectory(sample_index=0, final_error="external conflict")
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(conflict.to_dict()) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            with self.assertRaisesRegex(ArtifactCorruptionError, "conflicting duplicate"):
                len(first)

    def test_alternating_writers_apply_bounded_deltas_without_copying_indexes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectories.jsonl"
            first = TrajectoryStore(path, config_hash="config-a")
            second = TrajectoryStore(path, config_hash="config-a")
            first_index = first._records
            second_index = second._records

            for sample_index in range(30):
                writer, observer = (
                    (first, second) if sample_index % 2 == 0 else (second, first)
                )
                writer.append(_trajectory(sample_index=sample_index))
                self.assertEqual(len(observer), sample_index + 1)
                self.assertIs(first._records, first_index)
                self.assertIs(second._records, second_index)

            stable_keys = set(first._records)
            valid_delta = _trajectory(sample_index=30).to_dict()
            invalid_delta = _trajectory(sample_index=31).to_dict()
            invalid_delta["success"] = "false"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(valid_delta) + "\n")
                handle.write(json.dumps(invalid_delta) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            with self.assertRaisesRegex(ArtifactCorruptionError, "success.*bool"):
                len(first)
            self.assertEqual(set(first._records), stable_keys)
            self.assertIs(first._records, first_index)

    def test_incremental_sync_rejects_truncation_and_non_newline_tails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectories.jsonl"
            store = TrajectoryStore(path, config_hash="config-a")
            store.append(_trajectory())
            path.write_bytes(b"")
            with self.assertRaisesRegex(ArtifactCorruptionError, "truncated"):
                len(store)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectories.jsonl"
            path.write_text(json.dumps(_trajectory().to_dict()), encoding="utf-8")
            with self.assertRaisesRegex(ArtifactCorruptionError, "newline"):
                TrajectoryStore(path, config_hash="config-a")

    def test_identical_retry_is_idempotent_and_split_is_part_of_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectories.jsonl"
            store = TrajectoryStore(path, config_hash="config-a")
            record = _trajectory()

            self.assertTrue(store.append(record))
            self.assertFalse(store.append(record.to_dict()))

            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(len(store), 1)
            self.assertTrue(store.has(record_key(record)))
            self.assertEqual(store.get(record_key(record)), record.to_dict())
            self.assertEqual(store.records, [record.to_dict()])
            self.assertNotEqual(record_key(record), record_key(_trajectory(split="test")))

    def test_duplicate_key_with_different_payload_is_rejected_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectories.jsonl"
            store = TrajectoryStore(path, config_hash="config-a")
            original = _trajectory()
            store.append(original)

            with self.assertRaisesRegex(TrajectoryConflictError, "different payload"):
                store.append(_trajectory(final_error="changed"))

            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(store.get(record_key(original)), original.to_dict())

    def test_config_hash_mismatch_cannot_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectories.jsonl"
            TrajectoryStore(path, config_hash="config-a").append(_trajectory())

            with self.assertRaisesRegex(ConfigHashMismatchError, "config-a.*config-b"):
                TrajectoryStore(path, config_hash="config-b")

    def test_open_scans_and_rejects_malformed_or_conflicting_existing_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            malformed = Path(tmp) / "malformed.jsonl"
            malformed.write_text("{not json}\n", encoding="utf-8")
            with self.assertRaisesRegex(ArtifactCorruptionError, "line 1"):
                TrajectoryStore(malformed, config_hash="config-a")

            conflicting = Path(tmp) / "conflicting.jsonl"
            first = _trajectory().to_dict()
            second = _trajectory(final_error="changed").to_dict()
            conflicting.write_text(
                json.dumps(first) + "\n" + json.dumps(second) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ArtifactCorruptionError, "conflicting duplicate"):
                TrajectoryStore(conflicting, config_hash="config-a")


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import tempfile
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
) -> TrajectoryRecord:
    return TrajectoryRecord(
        stage="valid_20_pass16",
        split=split,
        problem_id="duplicate_across_splits",
        system="compiler_plus_graph_query",
        sample_index=3,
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


class TrajectoryStoreTests(unittest.TestCase):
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

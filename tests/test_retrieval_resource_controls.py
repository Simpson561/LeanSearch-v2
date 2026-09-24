from __future__ import annotations

import threading
import tempfile
import unittest
from pathlib import Path

import yaml

from leansearchv2.deploy import build_single_gpu_memory_policy, validate_deploy_config
from leansearchv2.pipeline import RetrievalPipeline


def _pipeline(*, required: bool, batch_size: int = 2) -> RetrievalPipeline:
    pipeline = object.__new__(RetrievalPipeline)
    pipeline.reranker_models = [object(), object()]
    pipeline.reranker_devices = ["cuda:0", "cuda:1"]
    pipeline.reranker_required = required
    pipeline.max_rerank_batch_size = batch_size
    pipeline._rerank_profile_local = threading.local()
    pipeline._rerank_profile_local.events = []
    return pipeline


class RetrievalResourceControlTests(unittest.TestCase):
    def test_single_gpu_policy_has_memory_safe_production_defaults(self) -> None:
        policy = build_single_gpu_memory_policy()

        self.assertEqual(policy["embedding_dtype_default"], "bfloat16")
        self.assertEqual(policy["max_rerank_batch_size_default"], 8)
        self.assertEqual(policy["max_concurrent_requests_default"], 1)
        self.assertTrue(policy["request_queue_enabled_default"])
        self.assertTrue(policy["reranker_required_default"])

    def test_single_gpu_config_validation_supplies_safe_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "deploy.yaml"
            path.write_text(
                yaml.safe_dump(
                    {
                        "serve": {"device_policy": "single_gpu", "num_gpus": 1},
                        "graph": {"graph_augment": False},
                    }
                ),
                encoding="utf-8",
            )

            report = validate_deploy_config(path, require_existing_paths=False)

        self.assertEqual(report["serve"]["embedding_dtype"], "bfloat16")
        self.assertEqual(report["serve"]["max_rerank_batch_size"], 8)
        self.assertEqual(report["serve"]["max_concurrent_requests"], 1)
        self.assertTrue(report["serve"]["request_queue_enabled"])
        self.assertTrue(report["serve"]["reranker_required"])

    def test_microbatches_are_bounded_and_original_order_is_preserved(self) -> None:
        pipeline = _pipeline(required=True, batch_size=2)
        observed: list[tuple[str, list[str]]] = []

        def process_inputs(payload: list[str], device: str):
            observed.append((device, list(payload)))
            return list(payload)

        pipeline._process_inputs = process_inputs
        pipeline._compute_scores = lambda payload, model: [float(value) for value in payload]

        scores = pipeline._rerank(
            ["0", "1", "2", "3", "4"],
            fallback_scores=[0.0] * 5,
        )

        self.assertEqual(scores, [0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertTrue(all(len(payload) <= 2 for _, payload in observed))
        self.assertEqual(
            pipeline._rerank_profile_local.events,
            [{"succeeded": True, "fallback_used": False, "batches": 3}],
        )

    def test_required_reranker_propagates_failure(self) -> None:
        pipeline = _pipeline(required=True)
        pipeline._process_inputs = lambda payload, device: payload

        def fail(inputs, model):
            raise RuntimeError("simulated OOM")

        pipeline._compute_scores = fail

        with self.assertRaisesRegex(RuntimeError, "required reranker failed.*simulated OOM"):
            pipeline._rerank(["a"], fallback_scores=[1.0])

    def test_optional_reranker_records_explicit_fallback(self) -> None:
        pipeline = _pipeline(required=False)
        pipeline._process_inputs = lambda payload, device: payload
        pipeline._compute_scores = lambda inputs, model: (_ for _ in ()).throw(
            RuntimeError("simulated OOM")
        )

        scores = pipeline._rerank(["a", "b"], fallback_scores=[1.0, 0.5])

        self.assertEqual(scores, [1.0, 0.5])
        self.assertEqual(
            pipeline._rerank_profile_local.events,
            [{"succeeded": False, "fallback_used": True, "batches": 1}],
        )

    def test_no_loaded_reranker_fails_closed_when_required(self) -> None:
        pipeline = _pipeline(required=True)
        pipeline.reranker_models = []
        pipeline.reranker_devices = []

        with self.assertRaisesRegex(RuntimeError, "no model replica"):
            pipeline._rerank(["a"], fallback_scores=[1.0])


if __name__ == "__main__":
    unittest.main()

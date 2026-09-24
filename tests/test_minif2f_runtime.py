from __future__ import annotations

import unittest
from pathlib import Path

import yaml

from leansearchv2.deploy import validate_deploy_config


REPO_ROOT = Path(__file__).resolve().parents[1]


class MiniF2FRuntimeTests(unittest.TestCase):
    def test_retrieval_config_is_fixed_and_deploy_ready(self) -> None:
        path = REPO_ROOT / "configs" / "minif2f.retrieval.local.yaml"
        report = validate_deploy_config(
            path,
            repo_root=REPO_ROOT,
            require_existing_paths=True,
        )
        config = yaml.safe_load(path.read_text(encoding="utf-8"))

        self.assertEqual(report["status"], "PASSED")
        self.assertEqual(config["serve"]["num_gpus"], 2)
        self.assertEqual(config["serve"]["device_policy"], "multi_gpu")
        self.assertEqual(config["serve"]["embedding_dtype"], "bfloat16")
        self.assertEqual(config["serve"]["max_concurrent_requests"], 1)
        self.assertTrue(config["serve"]["request_queue_enabled"])
        self.assertEqual(config["graph"]["initial_top_n"], 50)
        self.assertEqual(config["graph"]["graph_expand_m"], 200)
        self.assertEqual(config["graph"]["final_top_k"], 100)
        self.assertEqual(config["graph"]["rank_fusion"], "none")
        self.assertTrue(config["graph"]["reranker_required"])
        self.assertEqual(config["graph"]["edge_weights"]["dep"], 1.0)
        for edge in ("rev_dep", "same_module", "semantic_knn", "co_premise"):
            self.assertEqual(config["graph"]["edge_weights"][edge], 0.0)

    def test_local_launchers_keep_gpu_sets_disjoint(self) -> None:
        qwen = (REPO_ROOT / "scripts" / "serve_minif2f_qwen_local.sh").read_text(
            encoding="utf-8"
        )
        retrieval = (
            REPO_ROOT / "scripts" / "serve_minif2f_retrieval_local.sh"
        ).read_text(encoding="utf-8")

        self.assertIn('QWEN_GPUS:-0,1', qwen)
        self.assertIn("--tensor-parallel-size 2", qwen)
        self.assertIn("--dtype bfloat16", qwen)
        self.assertNotIn("--quantization fp8", qwen)
        self.assertIn('RETRIEVAL_GPUS:-2,3', retrieval)
        self.assertIn("minif2f.retrieval.local.yaml", retrieval)


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: MIT
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from leansearchv2 import config
from leansearchv2.deploy import validate_deploy_config


def _write_config(path: Path, num_gpus: int) -> None:
    path.write_text(yaml.safe_dump({"serve": {"num_gpus": num_gpus}}), encoding="utf-8")


class ConfigOverrideTests(unittest.TestCase):
    def tearDown(self) -> None:
        config._CACHE = None

    def test_config_path_env_selects_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "baseline.yaml"
            _write_config(cfg_path, 2)

            with patch.dict("os.environ", {"CONFIG_PATH": str(cfg_path)}, clear=False):
                config._CACHE = None
                self.assertEqual(config.get("NUM_GPUS", "serve", "num_gpus"), 2)

    def test_leansearch_config_env_selects_config_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "graph.yaml"
            _write_config(cfg_path, 4)

            with patch.dict("os.environ", {"LEANSEARCH_CONFIG": str(cfg_path)}, clear=False):
                config._CACHE = None
                self.assertEqual(config.get("NUM_GPUS", "serve", "num_gpus"), 4)

    def test_leansearchv2_config_remains_supported(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg_path = Path(td) / "legacy.yaml"
            _write_config(cfg_path, 3)

            with patch.dict("os.environ", {"LEANSEARCHV2_CONFIG": str(cfg_path)}, clear=False):
                config._CACHE = None
                self.assertEqual(config.get("NUM_GPUS", "serve", "num_gpus"), 3)

    def test_shipped_deploy_configs_have_safe_single_gpu_runtime_settings(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for name in (
            "deploy.standard.yaml",
            "deploy.graph.yaml",
            "deploy.mounted_assets.yaml",
            "deploy.assets_in_image.yaml",
        ):
            report = validate_deploy_config(
                root / "configs" / name,
                repo_root=root,
                require_existing_paths=False,
            )
            self.assertEqual(report["serve"]["embedding_dtype"], "bfloat16", name)
            self.assertEqual(report["serve"]["max_rerank_batch_size"], 8, name)
            self.assertEqual(report["serve"]["max_concurrent_requests"], 1, name)
            self.assertTrue(report["serve"]["request_queue_enabled"], name)
            self.assertTrue(report["serve"]["reranker_required"], name)

    def test_graph_and_standard_deploy_defaults_are_distinct(self) -> None:
        root = Path(__file__).resolve().parents[1]
        standard = validate_deploy_config(
            root / "configs/deploy.standard.yaml",
            repo_root=root,
            require_existing_paths=False,
        )
        graph = validate_deploy_config(
            root / "configs/deploy.graph.yaml",
            repo_root=root,
            require_existing_paths=False,
        )

        self.assertFalse(standard["graph"]["graph_augment"])
        self.assertTrue(graph["graph"]["graph_augment"])


if __name__ == "__main__":
    unittest.main()

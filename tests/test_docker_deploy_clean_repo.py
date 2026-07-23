# SPDX-License-Identifier: MIT
from __future__ import annotations

import inspect
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import yaml
from fastapi.params import Body

from leansearchv2 import server
from leansearchv2.deploy import (
    DeployConfigError,
    build_docker_commands,
    build_single_gpu_memory_policy,
    choose_pipeline_devices,
    validate_deploy_config,
)
from leansearchv2.pipeline import apply_qwen_ppr_zscore_fusion


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_minimal_cuvs(path: Path) -> None:
    path.mkdir(parents=True)
    for name in ("metadata.pkl", "texts.pkl", "cuvs_index.bin"):
        (path / name).write_bytes(b"x")


def _write_graph_artifact(path: Path) -> None:
    path.mkdir(parents=True)
    for name in ("nodes.json", "edges.json", "edge_stats.json", "graph_adjacency.npz"):
        (path / name).write_text("{}", encoding="utf-8")


class DockerDeployCleanRepoTests(unittest.TestCase):
    def test_deploy_config_validation_accepts_standard_and_graph_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            embed = root / "embed"
            reranker = root / "reranker"
            cuvs = root / "cuvs"
            graph = root / "graph"
            official = root / "official.jsonl"
            embed.mkdir()
            reranker.mkdir()
            _write_minimal_cuvs(cuvs)
            _write_graph_artifact(graph)
            official.write_text("{}", encoding="utf-8")
            config_path = root / "deploy.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "models": {"embedder": str(embed), "reranker": str(reranker)},
                        "paths": {"cuvs_db": str(cuvs), "official_jsonl": str(official)},
                        "serve": {"device_policy": "single_gpu", "num_gpus": 1},
                        "graph": {
                            "graph_augment": True,
                            "artifact_dir": str(graph),
                            "initial_top_n": 50,
                            "graph_expand_m": 200,
                            "final_top_k": 100,
                            "edge_weights": {"dep": 1.0, "semantic_knn": 0.0},
                            "rank_fusion": "none",
                        },
                    }
                ),
                encoding="utf-8",
            )

            report = validate_deploy_config(config_path)

            self.assertEqual(report["status"], "PASSED")
            self.assertEqual(report["device_policy"], "single_gpu")
            self.assertFalse(report["semantic_knn_default_enabled"])
            self.assertEqual(report["graph"]["graph_expand_m"], 200)

    def test_deploy_config_validation_rejects_missing_graph_when_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            embed = root / "embed"
            reranker = root / "reranker"
            cuvs = root / "cuvs"
            embed.mkdir()
            reranker.mkdir()
            _write_minimal_cuvs(cuvs)
            config_path = root / "deploy.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "models": {"embedder": str(embed), "reranker": str(reranker)},
                        "paths": {"cuvs_db": str(cuvs)},
                        "serve": {"device_policy": "single_gpu", "num_gpus": 1},
                        "graph": {
                            "graph_augment": True,
                            "artifact_dir": str(root / "missing_graph"),
                            "graph_expand_m": 200,
                            "final_top_k": 100,
                            "edge_weights": {"semantic_knn": 0.0},
                        },
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(DeployConfigError, "graph artifact"):
                validate_deploy_config(config_path)

    def test_one_gpu_device_policy_places_embedding_and_reranker_on_cuda0(self) -> None:
        devices = choose_pipeline_devices(total_visible_gpus=1, requested_num_gpus=1, device_policy="single_gpu")

        self.assertEqual(devices["embedding_device"], "cuda:0")
        self.assertEqual(devices["reranker_devices"], ["cuda:0"])
        self.assertEqual(devices["num_gpus"], 1)

    def test_server_search_schema_keeps_backward_compatibility_and_adds_deploy_fields(self) -> None:
        params = inspect.signature(server.search).parameters

        self.assertIn("query", params)
        self.assertIn("num_results", params)
        self.assertIn("graph_augment", params)
        self.assertIn("rank_fusion", params)
        self.assertIn("return_metadata", params)
        self.assertIsInstance(params["graph_augment"].default, Body)
        # ``None`` means "use the deploy config default"; an explicit false
        # remains a request-level opt-out on a graph-default container.
        self.assertIsNone(params["graph_augment"].default.default)
        self.assertTrue(callable(server._effective_graph_augment))

    def test_qwen_ppr_zscore_fusion_combines_qwen_score_with_graph_zscore(self) -> None:
        rows = [
            {"name": "seed", "qwen_score": 0.90, "graph_score": 0.0},
            {"name": "graph", "qwen_score": 0.89, "graph_score": 10.0},
            {"name": "mid", "qwen_score": 0.20, "graph_score": 5.0},
        ]

        fused = apply_qwen_ppr_zscore_fusion(rows, weight=0.005)

        self.assertGreater(fused[0]["fusion_score"], fused[1]["fusion_score"])
        self.assertEqual(fused[0]["name"], "graph")
        self.assertIn("ppr_score_zscore_within_query", fused[0])

    def test_docker_command_generation_uses_one_gpu_and_volume_mounts(self) -> None:
        commands = build_docker_commands(image_tag="leansearchv2:deploy", gpu_device="6", host_port=8000)

        self.assertIn("docker build", commands["build"])
        self.assertIn("Dockerfile.runtime", commands["build"])
        self.assertIn("--gpus '\"device=6\"'", commands["run"])
        self.assertIn("/models", commands["run"])
        self.assertIn("/assets", commands["run"])
        self.assertIn("RERANKER_REQUIRED=true", commands["run"])

    def test_single_gpu_memory_policy_schema(self) -> None:
        policy = build_single_gpu_memory_policy()

        self.assertEqual(policy["device_policy"], "single_gpu")
        self.assertEqual(policy["embedding_device"], "cuda:0")
        self.assertEqual(policy["reranker_device"], "cuda:0")
        self.assertFalse(policy["sequential_model_loading_default"])

    def test_docker_image_layers_use_explicit_named_asset_contexts(self) -> None:
        runtime = (REPO_ROOT / "Dockerfile.runtime").read_text(encoding="utf-8")
        assets = (REPO_ROOT / "Dockerfile.assets").read_text(encoding="utf-8")
        allin = (REPO_ROOT / "Dockerfile.allin").read_text(encoding="utf-8")

        self.assertIn("requirements.deploy.txt", runtime)
        self.assertIn("python3 -m pip check", runtime)
        self.assertNotIn("COPY data", runtime)
        self.assertNotIn("COPY artifacts", runtime)
        self.assertIn("FROM leansearch_assets", assets)
        self.assertIn("COPY --from=leansearch_asset_payload", assets)
        self.assertIn("FROM leansearch_models", allin)
        self.assertIn("COPY --from=leansearch_model_payload", allin)

    def test_deploy_scripts_dry_run_without_docker_daemon(self) -> None:
        commands = [
            ["scripts/deploy/build_runtime_image.sh", "--dry-run"],
            [
                "scripts/deploy/build_asset_image.sh",
                "--assets-dir",
                "/srv/leansearch/assets",
                "--dry-run",
            ],
            [
                "scripts/deploy/build_allin_image.sh",
                "--models-dir",
                "/srv/leansearch/models",
                "--i-understand-this-bakes-models",
                "--dry-run",
            ],
            [
                "scripts/deploy/run_graph_container.sh",
                "--models-dir",
                "/srv/leansearch/models",
                "--assets-dir",
                "/srv/leansearch/assets",
                "--dry-run",
            ],
            [
                "scripts/deploy/run_standard_container.sh",
                "--models-dir",
                "/srv/leansearch/models",
                "--assets-dir",
                "/srv/leansearch/assets",
                "--dry-run",
            ],
            ["scripts/deploy/smoke_container.sh", "--mode", "graph", "--dry-run"],
            ["scripts/deploy/stop_container.sh", "--dry-run"],
        ]
        outputs = []
        for command in commands:
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                check=True,
                text=True,
                capture_output=True,
            )
            outputs.append(completed.stdout)

        self.assertIn("--build-context", outputs[1])
        self.assertIn("leansearch_assets=", outputs[1])
        self.assertIn("CONFIG_PATH=/app/configs/deploy.mounted_assets.yaml", outputs[3])
        self.assertIn("CONFIG_PATH=/app/configs/deploy.standard.yaml", outputs[4])

    def test_release_deploy_files_have_no_developer_specific_paths(self) -> None:
        files = [
            REPO_ROOT / "Dockerfile.runtime",
            REPO_ROOT / "Dockerfile.assets",
            REPO_ROOT / "Dockerfile.allin",
            REPO_ROOT / ".dockerignore",
            REPO_ROOT / "docker-compose.runtime.yml",
            REPO_ROOT / "docker-compose.graph.yml",
            REPO_ROOT / "requirements.deploy.txt",
            REPO_ROOT / "constraints.deploy.txt",
            REPO_ROOT / "docs/deployment.md",
        ]
        files.extend((REPO_ROOT / "docker").glob("*"))
        files.extend((REPO_ROOT / "scripts/deploy").glob("*.sh"))
        forbidden = (
            "/" + "data" + "2/",
            "yi" + "han",
            "junyi" + "zhang",
            "Simp" + "son",
            "simpson" + "561",
        )
        violations = []
        for path in files:
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8")
            for token in forbidden:
                if token in text:
                    violations.append(f"{path.relative_to(REPO_ROOT)}: {token}")
        self.assertEqual(violations, [])

    def test_deployment_docs_state_single_server_and_memory_limit(self) -> None:
        docs = (REPO_ROOT / "docs/deployment.md").read_text(encoding="utf-8")

        self.assertIn("one unified server per physical GPU", docs)
        self.assertIn("80 GiB", docs)
        self.assertIn("40/48 GiB", docs)
        self.assertIn("may OOM", docs)

    def test_offline_python_license_inventory_tool(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            json_output = Path(td) / "inventory.json"
            markdown_output = Path(td) / "inventory.md"
            completed = subprocess.run(
                [
                    "python",
                    "scripts/deploy/generate_license_inventory.py",
                    "--json-output",
                    str(json_output),
                    "--markdown-output",
                    str(markdown_output),
                ],
                cwd=REPO_ROOT,
                check=False,
                text=True,
                capture_output=True,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            payload = json.loads(json_output.read_text(encoding="utf-8"))
            self.assertEqual(payload["scope"], "installed-python-distributions")
            self.assertTrue(payload["packages"])
            self.assertTrue(markdown_output.is_file())


if __name__ == "__main__":
    unittest.main()

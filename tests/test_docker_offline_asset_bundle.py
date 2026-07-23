# SPDX-License-Identifier: MIT
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import yaml

from leansearchv2.asset_bundle import (
    AssetVerificationError,
    _normalize_public_layout,
    build_download_plan,
    copy_upstream_metadata,
    create_asset_manifest,
    download_graph_artifact,
    download_public_assets,
    verify_asset_bundle,
)
from leansearchv2.deploy import build_container_run_command, validate_deploy_config


def _write(path: Path, data: bytes | str = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, str):
        path.write_text(data, encoding="utf-8")
    else:
        path.write_bytes(data)


def _write_asset_tree(root: Path) -> dict[str, Path]:
    cuvs = root / "cuvs/mathlib-v4.28.0-rc1"
    jsonl_dir = root / "jsonl/mathlib-v4.28.0-rc1"
    graph = root / "graph/jixia_merged_graph_dep_only"
    models = root / "models"
    for name in ("metadata.pkl", "texts.pkl", "cuvs_index.bin"):
        _write(cuvs / name, f"{name}\n")
    _write(jsonl_dir / "lsv2-mathlib-v4.28.0-rc1.jsonl", '{"name":"Nat.zero"}\n')
    for name in ("nodes.json", "edges.json", "edge_stats.json"):
        _write(graph / name, "{}\n")
    _write(graph / "graph_adjacency.npz", b"npz")
    for model_name in ("Qwen3-Embedding-8B", "Qwen3-Reranker-8B"):
        model = models / model_name
        _write(model / "config.json", "{}\n")
        _write(model / "tokenizer.json", "{}\n")
    return {"cuvs": cuvs, "jsonl": jsonl_dir, "graph": graph, "models": models}


class DockerOfflineAssetBundleTests(unittest.TestCase):
    def test_upstream_cards_and_license_files_are_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "snapshot"
            _write(source / "README.md", "dataset card\n")
            _write(source / "LICENSE", "license\n")
            _write(source / "nested/NOTICE.txt", "notice\n")
            _write(source / "payload.jsonl", "{}\n")

            copied = copy_upstream_metadata(source, root / "notices")

            self.assertEqual(len(copied), 3)
            self.assertTrue((root / "notices/README.md").is_file())
            self.assertTrue((root / "notices/LICENSE").is_file())
            self.assertTrue((root / "notices/nested/NOTICE.txt").is_file())
            self.assertFalse((root / "notices/payload.jsonl").exists())

    def test_asset_manifest_creation_records_checksums_and_verify_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _write_asset_tree(root / "assets")
            manifest = create_asset_manifest(
                output_dir=root / "bundle",
                cuvs_dir=paths["cuvs"],
                jsonl_path=paths["jsonl"],
                graph_dir=paths["graph"],
                model_dirs=[paths["models"] / "Qwen3-Embedding-8B"],
                bundle_root=root / "assets",
                version="test-v1",
            )

            report = verify_asset_bundle(root / "assets", manifest_path=manifest.manifest_path)

            self.assertEqual(report["status"], "PASSED")
            manifest_payload = manifest.manifest
            rel_paths = {entry["path"] for entry in manifest_payload["files"]}
            self.assertIn("cuvs/mathlib-v4.28.0-rc1/metadata.pkl", rel_paths)
            self.assertIn("graph/jixia_merged_graph_dep_only/edge_stats.json", rel_paths)
            expected_sha = hashlib.sha256((paths["cuvs"] / "metadata.pkl").read_bytes()).hexdigest()
            metadata_entry = next(
                entry for entry in manifest_payload["files"] if entry["path"].endswith("metadata.pkl")
            )
            self.assertEqual(metadata_entry["sha256"], expected_sha)
            self.assertTrue(manifest.sha256sums_path.exists())
            self.assertTrue(all("source_path" not in entry for entry in manifest_payload["files"]))
            self.assertTrue(all("path" not in component for component in manifest_payload["components"]))
            sources = {component["name"]: component["source"] for component in manifest_payload["components"]}
            self.assertEqual(sources["cuvs"]["repository"], "FrenzyMath/lsv2-mathlib-v4.28.0-rc1-cuvs")
            self.assertEqual(sources["model:Qwen3-Embedding-8B"]["license"], "Apache-2.0")
            self.assertIn("Mathlib and Jixia Apache-2.0 attribution", sources["graph"]["license"])

    def test_asset_verification_reports_missing_required_cuvs_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _write_asset_tree(root / "assets")
            manifest = create_asset_manifest(
                output_dir=root / "bundle",
                cuvs_dir=paths["cuvs"],
                jsonl_path=paths["jsonl"],
                graph_dir=paths["graph"],
                bundle_root=root / "assets",
                version="test-v1",
            )
            (paths["cuvs"] / "cuvs_index.bin").unlink()

            with self.assertRaisesRegex(AssetVerificationError, "cuvs_index.bin"):
                verify_asset_bundle(root / "assets", manifest_path=manifest.manifest_path)

    def test_deploy_config_validation_expands_environment_paths_and_graph_is_optional_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _write_asset_tree(root / "assets")
            config_path = root / "deploy.yaml"
            config_path.write_text(
                yaml.safe_dump(
                    {
                        "models": {
                            "embedder": "${MODEL_ROOT}/Qwen3-Embedding-8B",
                            "reranker": "${MODEL_ROOT}/Qwen3-Reranker-8B",
                        },
                        "paths": {
                            "cuvs_db": "${ASSET_ROOT}/cuvs/mathlib-v4.28.0-rc1",
                            "official_jsonl": "${ASSET_ROOT}/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl",
                        },
                        "serve": {"device_policy": "single_gpu", "num_gpus": 1},
                        "graph": {
                            "graph_augment": False,
                            "artifact_dir": "${ASSET_ROOT}/graph/missing",
                            "graph_expand_m": 200,
                            "final_top_k": 100,
                            "rank_fusion": "none",
                            "edge_weights": {"semantic_knn": 0.0},
                        },
                    }
                ),
                encoding="utf-8",
            )
            old = dict(os.environ)
            try:
                os.environ["ASSET_ROOT"] = str(root / "assets")
                os.environ["MODEL_ROOT"] = str(paths["models"])
                report = validate_deploy_config(config_path)
            finally:
                os.environ.clear()
                os.environ.update(old)

            self.assertEqual(report["status"], "PASSED")
            self.assertFalse(report["graph"]["graph_augment"])
            self.assertFalse(report["paths"]["graph_artifact"]["exists"])
            self.assertEqual(report["graph"]["rank_fusion"], "none")

    def test_download_plan_dry_run_lists_public_models_and_corpus_without_downloading(self) -> None:
        plan = build_download_plan(
            local_dir=Path("/tmp/leansearch-assets"),
            dry_run=True,
            models_only=False,
            corpus_only=False,
            skip_models=False,
            skip_corpus=False,
            hf_cache_dir=Path("/tmp/hf-cache"),
        )

        repos = {item["repo_id"] for item in plan["items"]}
        self.assertIn("Qwen/Qwen3-Embedding-8B", repos)
        self.assertIn("Qwen/Qwen3-Reranker-8B", repos)
        self.assertIn("FrenzyMath/lsv2-mathlib-v4.28.0-rc1-cuvs", repos)
        self.assertIn("FrenzyMath/lsv2-mathlib-v4.28.0-rc1-jsonl", repos)
        corpus_items = [item for item in plan["items"] if item["kind"] == "corpus"]
        self.assertTrue(all(item["repo_type"] == "dataset" for item in corpus_items))
        self.assertTrue(plan["dry_run"])

    def test_graph_release_is_explicit_in_dry_run_plan_with_optional_checksum(self) -> None:
        checksum = "a" * 64
        plan = build_download_plan(
            local_dir=Path("/tmp/leansearch-assets"),
            dry_run=True,
            graph_url="https://github.example/releases/graph.tar.gz",
            graph_sha256=checksum,
        )

        graph = next(item for item in plan["items"] if item["kind"] == "graph")
        self.assertEqual(graph["source_url"], "https://github.example/releases/graph.tar.gz")
        self.assertEqual(graph["sha256"], checksum)
        self.assertTrue(graph["local_dir"].endswith("graph/jixia_merged_graph_dep_only"))

    def test_graph_download_checks_sha_and_installs_canonical_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            payload_io = io.BytesIO()
            with tarfile.open(fileobj=payload_io, mode="w:gz") as archive:
                for name in ("nodes.json", "edges.json", "edge_stats.json", "graph_adjacency.npz"):
                    data = f"{name}\n".encode()
                    info = tarfile.TarInfo(f"release/graph/{name}")
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
            payload = payload_io.getvalue()
            checksum = hashlib.sha256(payload).hexdigest()

            with mock.patch(
                "leansearchv2.asset_bundle.urllib.request.urlopen",
                return_value=io.BytesIO(payload),
            ):
                report = download_graph_artifact(
                    url="https://github.example/releases/graph.tar.gz",
                    destination=root / "graph/jixia_merged_graph_dep_only",
                    sha256=checksum,
                )

            self.assertEqual(report["sha256"], checksum)
            for name in ("nodes.json", "edges.json", "edge_stats.json", "graph_adjacency.npz"):
                self.assertTrue((root / "graph/jixia_merged_graph_dep_only" / name).is_file())

    def test_public_asset_verification_allows_missing_graph_but_complete_mode_requires_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "assets"
            paths = _write_asset_tree(root)
            for child in paths["graph"].iterdir():
                child.unlink()
            paths["graph"].rmdir()

            report = verify_asset_bundle(root, require_graph=False)
            self.assertEqual(report["status"], "PASSED")
            self.assertFalse(report["graph_required"])
            self.assertEqual(report["checked"]["graph"], [])
            with self.assertRaisesRegex(AssetVerificationError, "graph artifact"):
                verify_asset_bundle(root)

    def test_public_snapshot_layout_is_normalized_to_canonical_paths(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cuvs = root / "cuvs/mathlib-v4.28.0-rc1/nested"
            for name in ("metadata.pkl", "texts.pkl", "cuvs_index.bin"):
                _write(cuvs / name, name)
            _write(root / "jsonl/mathlib-v4.28.0-rc1/data/part.jsonl", "{}\n")

            normalized = _normalize_public_layout(root)

            canonical_cuvs = root / "cuvs/mathlib-v4.28.0-rc1"
            self.assertTrue(all((canonical_cuvs / name).is_file() for name in ("metadata.pkl", "texts.pkl", "cuvs_index.bin")))
            self.assertTrue(
                (root / "jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl").is_file()
            )
            self.assertEqual(len(normalized["cuvs"]), 3)
            self.assertEqual(len(normalized["jsonl"]), 1)

    def test_public_corpus_download_uses_dataset_repos_and_verifies_without_graph(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            calls: list[dict[str, object]] = []

            def fake_snapshot_download(**kwargs: object) -> None:
                calls.append(kwargs)
                target = Path(str(kwargs["local_dir"])) / "snapshot"
                repo_id = str(kwargs["repo_id"])
                if repo_id.endswith("-cuvs"):
                    for name in ("metadata.pkl", "texts.pkl", "cuvs_index.bin"):
                        _write(target / name, name)
                else:
                    _write(target / "corpus.jsonl", "{}\n")

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.snapshot_download = fake_snapshot_download  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
                result = download_public_assets(
                    local_dir=td,
                    corpus_only=True,
                    verify=True,
                )

            self.assertEqual(result["verification"]["status"], "PASSED")
            self.assertEqual(result["verification"]["scope"], "downloaded-items")
            self.assertTrue(all(call["repo_type"] == "dataset" for call in calls))
            self.assertTrue((Path(td) / "cuvs/mathlib-v4.28.0-rc1/metadata.pkl").is_file())
            self.assertTrue(
                (Path(td) / "jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl").is_file()
            )

    def test_download_and_package_script_graph_url_dry_run(self) -> None:
        script = Path("scripts/deploy/download_and_package_assets.sh")
        checksum = "b" * 64
        result = subprocess.run(
            [
                "bash",
                str(script),
                "--local-dir",
                "/tmp/leansearch-assets",
                "--graph-url",
                "https://github.example/releases/graph.tar.gz",
                "--graph-sha256",
                checksum,
                "--package",
                "--verify",
                "--dry-run",
            ],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
            check=False,
            env={**os.environ, "PYTHON_BIN": sys.executable},
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--graph-url", result.stdout)
        self.assertIn("https://github.example/releases/graph.tar.gz", result.stdout)
        self.assertIn("--graph-source-url", result.stdout)

    def test_complete_package_uses_bundled_graph_release_by_default(self) -> None:
        script = Path("scripts/deploy/download_and_package_assets.sh")
        result = subprocess.run(
            ["bash", str(script), "--local-dir", "/tmp/leansearch-assets", "--package", "--dry-run"],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
            check=False,
            env={**os.environ, "PYTHON_BIN": sys.executable},
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("release-assets/jixia_merged_graph_dep_only", result.stdout)
        self.assertIn("sha256sum", result.stdout)
        self.assertIn("download_public_assets.py", result.stdout)

    def test_package_assets_builds_and_verifies_complete_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = _write_asset_tree(root / "source")
            result = subprocess.run(
                [
                    "bash",
                    "scripts/assets/package_assets.sh",
                    "--version",
                    "mathlib-v4.28.0-rc1",
                    "--output-root",
                    str(root / "dist"),
                    "--cuvs-dir",
                    str(paths["cuvs"]),
                    "--jsonl",
                    str(paths["jsonl"] / "lsv2-mathlib-v4.28.0-rc1.jsonl"),
                    "--graph-dir",
                    str(paths["graph"]),
                    "--graph-source-url",
                    "https://github.example/releases/graph.tar.gz",
                ],
                cwd=Path(__file__).resolve().parents[1],
                text=True,
                capture_output=True,
                check=False,
                env={**os.environ, "PYTHON_BIN": sys.executable},
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            bundle = root / "dist/leansearch_graph_assets_mathlib-v4.28.0-rc1"
            report = verify_asset_bundle(bundle, manifest_path=bundle / "manifest.json")
            self.assertEqual(report["status"], "PASSED")
            self.assertTrue((bundle / "legal/project/LICENSE").is_file())
            self.assertTrue((bundle / "legal/project/LICENSE-MIT").is_file())
            graph_source = next(
                component["source"]
                for component in (json.loads((bundle / "manifest.json").read_text()))["components"]
                if component["name"] == "graph"
            )
            self.assertEqual(graph_source["url"], "https://github.example/releases/graph.tar.gz")
            self.assertTrue(
                (root / "dist/leansearch_graph_assets_mathlib-v4.28.0-rc1.tar.zst").exists()
                or (root / "dist/leansearch_graph_assets_mathlib-v4.28.0-rc1.tar.gz").exists()
            )

    def test_docker_run_command_generation_supports_slim_fat_and_allin_modes(self) -> None:
        slim = build_container_run_command(
            image="leansearch-graph-runtime:test",
            mode="graph",
            gpu="6",
            port=8000,
            assets_dir="/srv/assets",
            models_dir="/srv/models",
            assets_in_image=False,
            all_in_image=False,
        )
        fat = build_container_run_command(
            image="leansearch-graph-assets:test",
            mode="graph",
            gpu="7",
            port=8001,
            assets_dir=None,
            models_dir="/srv/models",
            assets_in_image=True,
            all_in_image=False,
        )
        allin = build_container_run_command(
            image="leansearch-graph-allin:test",
            mode="graph",
            gpu="0",
            port=8002,
            assets_dir=None,
            models_dir=None,
            assets_in_image=True,
            all_in_image=True,
        )

        self.assertIn("--gpus '\"device=6\"'", slim)
        self.assertIn("-v /srv/assets:/assets:ro", slim)
        self.assertIn("CONFIG_PATH=/app/configs/deploy.mounted_assets.yaml", slim)
        self.assertIn("CONFIG_PATH=/app/configs/deploy.assets_in_image.yaml", fat)
        self.assertIn("-v /srv/models:/models:ro", fat)
        self.assertNotIn("-v ", allin)

    def test_run_graph_container_script_dry_run_prints_command(self) -> None:
        script = Path("scripts/deploy/run_graph_container.sh")
        result = subprocess.run(
            [
                "bash",
                str(script),
                "--dry-run",
                "--gpu",
                "6",
                "--port",
                "8000",
                "--assets-dir",
                "/srv/assets",
                "--models-dir",
                "/srv/models",
                "--image",
                "leansearch-graph-runtime:test",
            ],
            cwd=Path(__file__).resolve().parents[1],
            text=True,
            capture_output=True,
            check=False,
            env={**os.environ, "PYTHON_BIN": sys.executable},
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(
            "docker run" in result.stdout or "+ docker + run" in result.stdout,
            result.stdout,
        )
        self.assertTrue(
            "--gpus '\"device=6\"'" in result.stdout or "--gpus + device=6" in result.stdout,
            result.stdout,
        )
        self.assertIn("leansearch-graph-runtime:test", result.stdout)


if __name__ == "__main__":
    unittest.main()

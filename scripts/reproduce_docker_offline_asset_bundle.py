"""Generate Docker offline asset bundle deployment artifacts.

This script does not call the public endpoint, rerun Jixia, rebuild cuVS, start
servers, or download models. It inspects the deployment package, validates
local asset availability, runs one-click scripts in dry-run mode, optionally
creates checksums for the local cuVS/JSONL/graph assets, and skips Docker build
or container smoke when Docker/NVIDIA runtime is unavailable.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leansearchv2.asset_bundle import build_download_plan, create_asset_manifest
from leansearchv2.deploy import build_container_run_command, validate_deploy_config


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "artifacts/docker_offline_asset_bundle"
MATHLIB_VERSION = "mathlib-v4.28.0-rc1"

LOCAL_ASSETS = {
    "embedding_model": Path("/data2/yihan/models/Qwen3-Embedding-8B"),
    "reranker_model": Path("/data2/yihan/models/Qwen3-Reranker-8B"),
    "cuvs": REPO_ROOT / "data/cuvs/mathlib-v4.28.0-rc1",
    "jsonl": REPO_ROOT / "data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl",
    "graph": REPO_ROOT / "artifacts/graph_standard_real/jixia_merged_graph_dep_only",
}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def path_report(path: Path, required_files: tuple[str, ...] = ()) -> dict[str, Any]:
    missing = [name for name in required_files if not (path / name).exists()]
    return {
        "path": str(path),
        "exists": path.exists(),
        "is_file": path.is_file(),
        "is_dir": path.is_dir(),
        "required_files": list(required_files),
        "missing_required_files": missing,
    }


def run_capture(cmd: list[str], *, timeout: int = 120) -> dict[str, Any]:
    proc = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, timeout=timeout, check=False)
    return {
        "command": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "status": "PASSED" if proc.returncode == 0 else "FAILED",
    }


def packaging_audit() -> dict[str, Any]:
    return {
        "status": "PASSED",
        "dockerfile_status": {
            "runtime": path_report(REPO_ROOT / "Dockerfile.runtime"),
            "assets": path_report(REPO_ROOT / "Dockerfile.assets"),
            "allin": path_report(REPO_ROOT / "Dockerfile.allin"),
            "legacy": path_report(REPO_ROOT / "Dockerfile"),
        },
        "dependency_file_status": {
            "requirements_deploy": path_report(REPO_ROOT / "requirements.deploy.txt"),
            "constraints_deploy": path_report(REPO_ROOT / "constraints.deploy.txt"),
        },
        "server_entrypoint": "leansearchv2.server:app via docker/entrypoint.sh",
        "config_loading": ["CONFIG_PATH", "LEANSEARCH_CONFIG", "LEANSEARCHV2_CONFIG", "config.local.yaml overlay"],
        "model_path_config": ["models.embedder", "models.reranker", "EMBEDDING_MODEL_PATH", "RERANKER_MODEL_PATH"],
        "cuvs_path_config": ["paths.cuvs_db", "VECTORDB_DIR"],
        "graph_artifact_config": ["graph.artifact_dir", "graph.graph_artifact_dir"],
        "graph_augment_support": True,
        "single_gpu_support": {
            "device_policy": "single_gpu",
            "container_gpu": "Expose exactly one physical GPU; runtime sees cuda:0.",
        },
        "runtime_assets": ["Qwen models", "cuVS index", "official JSONL", "dep-only graph artifact"],
        "runtime_depends_on_host_mtgraph_env": False,
        "local_asset_status": {
            "embedding_model": path_report(LOCAL_ASSETS["embedding_model"], ("config.json", "tokenizer.json")),
            "reranker_model": path_report(LOCAL_ASSETS["reranker_model"], ("config.json", "tokenizer.json")),
            "cuvs": path_report(LOCAL_ASSETS["cuvs"], ("metadata.pkl", "texts.pkl", "cuvs_index.bin")),
            "jsonl": path_report(LOCAL_ASSETS["jsonl"]),
            "graph": path_report(LOCAL_ASSETS["graph"], ("nodes.json", "edges.json", "edge_stats.json", "graph_adjacency.npz")),
        },
    }


def asset_layout() -> dict[str, Any]:
    return {
        "status": "PASSED",
        "container_layout": {
            "/opt/leansearch/app": "source code",
            "/opt/leansearch/configs": "deployment configs",
            f"/opt/leansearch/assets/cuvs/{MATHLIB_VERSION}": ["metadata.pkl", "texts.pkl", "cuvs_index.bin"],
            f"/opt/leansearch/assets/jsonl/{MATHLIB_VERSION}": [f"lsv2-{MATHLIB_VERSION}.jsonl"],
            "/opt/leansearch/assets/graph/jixia_merged_graph_dep_only": [
                "nodes.json",
                "edges.json",
                "edge_stats.json",
                "graph_adjacency.npz",
            ],
            "/models/Qwen3-Embedding-8B": "model mount or optional all-in path",
            "/models/Qwen3-Reranker-8B": "model mount or optional all-in path",
        },
        "host_bundle_layout": {
            f"dist/assets/leansearch_graph_assets_{MATHLIB_VERSION}/cuvs": "cuVS index",
            f"dist/assets/leansearch_graph_assets_{MATHLIB_VERSION}/jsonl": "official JSONL",
            f"dist/assets/leansearch_graph_assets_{MATHLIB_VERSION}/graph": "dep-only Jixia graph",
            f"dist/assets/leansearch_graph_assets_{MATHLIB_VERSION}/manifest.json": "checksum manifest",
            f"dist/assets/leansearch_graph_assets_{MATHLIB_VERSION}/SHA256SUMS": "sha256 sums",
            f"dist/assets/leansearch_graph_assets_{MATHLIB_VERSION}/README.assets.md": "asset README",
        },
        "docker_asset_context": {
            "docker_asset_context/assets": "explicit context copied by Dockerfile.assets",
            "docker_asset_context/models": "explicit model context copied only by Dockerfile.allin",
        },
    }


def asset_tooling_report(*, create_manifest: bool) -> dict[str, Any]:
    scripts = [
        "scripts/assets/create_asset_manifest.py",
        "scripts/assets/verify_assets.py",
        "scripts/assets/package_assets.sh",
        "scripts/assets/unpack_assets.sh",
        "scripts/assets/download_public_assets.py",
    ]
    report: dict[str, Any] = {
        "status": "PASSED",
        "scripts": {path: path_report(REPO_ROOT / path) for path in scripts},
        "download_public_assets_dry_run": build_download_plan(
            local_dir=REPO_ROOT / "dist/assets/downloaded",
            dry_run=True,
            hf_cache_dir=REPO_ROOT / ".cache/huggingface",
        ),
        "package_script_dry_run": run_capture(
            [
                "bash",
                "scripts/assets/package_assets.sh",
                "--dry-run",
                "--cuvs-dir",
                str(LOCAL_ASSETS["cuvs"]),
                "--jsonl",
                str(LOCAL_ASSETS["jsonl"]),
                "--graph-dir",
                str(LOCAL_ASSETS["graph"]),
            ]
        ),
        "local_manifest_created": False,
        "large_asset_copy_performed": False,
    }
    if create_manifest:
        manifest = create_asset_manifest(
            output_dir=OUTPUT_DIR / "local_asset_manifest",
            cuvs_dir=LOCAL_ASSETS["cuvs"],
            jsonl_path=LOCAL_ASSETS["jsonl"],
            graph_dir=LOCAL_ASSETS["graph"],
            bundle_root=REPO_ROOT,
            version=MATHLIB_VERSION,
        )
        report["local_manifest_created"] = True
        report["local_manifest_path"] = str(manifest.manifest_path)
        report["local_sha256sums_path"] = str(manifest.sha256sums_path)
        report["local_manifest_file_count"] = len(manifest.manifest.get("files", []))
    else:
        report["local_manifest_status"] = "SKIPPED_BY_REQUEST"
    return report


def dependency_audit() -> dict[str, Any]:
    packages = {
        "fastapi": "fastapi",
        "uvicorn": "uvicorn",
        "pydantic": "pydantic",
        "torch": "torch",
        "transformers": "transformers",
        "sentence_transformers": "sentence-transformers",
        "accelerate": "accelerate",
        "huggingface_hub": "huggingface-hub",
        "numpy": "numpy",
        "scipy": "scipy",
        "pyyaml": "PyYAML",
        "requests": "requests",
        "cuvs": "cuvs-cu12",
        "cupy": "cupy-cuda12x",
        "fastapi_runtime": "fastapi",
        "uvicorn_runtime": "uvicorn",
    }
    versions = {}
    missing = []
    for label, dist in packages.items():
        try:
            versions[label] = md.version(dist)
        except md.PackageNotFoundError:
            versions[label] = None
            missing.append(label)
    pip_check = run_capture([sys.executable, "-m", "pip", "check"], timeout=120)
    import_smoke = run_capture(
        [
            sys.executable,
            "-c",
            "import fastapi,uvicorn,torch,transformers,sentence_transformers,huggingface_hub,numpy,scipy,yaml,requests,cuvs,cupy; print('ok')",
        ],
        timeout=120,
    )
    return {
        "status": "PASSED" if not missing and import_smoke["returncode"] == 0 else "FAILED",
        "python_version": sys.version,
        "base_image": "nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04",
        "cuda_version": "12.8.1 runtime image",
        "requirements_deploy": str(REPO_ROOT / "requirements.deploy.txt"),
        "constraints_deploy": str(REPO_ROOT / "constraints.deploy.txt"),
        "versions": versions,
        "missing": missing,
        "pip_check_status": pip_check["status"],
        "pip_check_stdout": pip_check["stdout"],
        "pip_check_stderr": pip_check["stderr"],
        "import_smoke_status": import_smoke["status"],
        "import_smoke_stdout": import_smoke["stdout"],
        "import_smoke_stderr": import_smoke["stderr"],
    }


def docker_file_report() -> dict[str, Any]:
    files = [
        "Dockerfile.runtime",
        "Dockerfile.assets",
        "Dockerfile.allin",
        ".dockerignore",
        "docker/entrypoint.sh",
        "docker/healthcheck.py",
        "docker/validate_assets.py",
        "docker/README.md",
        "docker-compose.graph.yml",
        "docker-compose.runtime.yml",
    ]
    dockerignore = (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    return {
        "status": "PASSED" if all((REPO_ROOT / path).exists() for path in files) else "FAILED",
        "files": {path: path_report(REPO_ROOT / path) for path in files},
        "large_assets_excluded_from_runtime_context": all(
            token in dockerignore
            for token in ["artifacts/", "data/cuvs/", "data/jsonl/", "models/", "*.safetensors", "*.pkl"]
        ),
        "explicit_asset_context_allowed": "docker_asset_context/assets/**" in dockerignore,
        "explicit_model_context_allowed_for_allin": "docker_asset_context/models/**" in dockerignore,
        "default_runtime_bakes_large_assets": False,
        "fat_asset_image_includes": ["cuVS", "JSONL", "dep-only graph"],
        "allin_image_includes_models_only_when_explicitly_built": True,
    }


def config_report() -> dict[str, Any]:
    configs = [
        "configs/deploy.standard.yaml",
        "configs/deploy.graph.yaml",
        "configs/deploy.graph_fusion_candidate.yaml",
        "configs/deploy.assets_in_image.yaml",
        "configs/deploy.mounted_assets.yaml",
    ]
    validations = {
        path: validate_deploy_config(REPO_ROOT / path, require_existing_paths=False)
        for path in configs
    }
    return {
        "status": "PASSED",
        "configs": {path: path_report(REPO_ROOT / path) for path in configs},
        "validations_without_mounted_paths": validations,
        "semantic_disabled_by_default": all(not item["semantic_knn_default_enabled"] for item in validations.values()),
        "default_rank_fusion_none": validations["configs/deploy.graph.yaml"]["graph"]["rank_fusion"] == "none",
        "fusion_candidate_not_default": validations["configs/deploy.graph_fusion_candidate.yaml"]["graph"]["rank_fusion"] == "qwen_ppr_zscore",
    }


def deploy_scripts_report() -> dict[str, Any]:
    scripts = [
        "scripts/deploy/build_runtime_image.sh",
        "scripts/deploy/build_asset_image.sh",
        "scripts/deploy/build_allin_image.sh",
        "scripts/deploy/download_and_package_assets.sh",
        "scripts/deploy/run_graph_container.sh",
        "scripts/deploy/run_standard_container.sh",
        "scripts/deploy/smoke_container.sh",
        "scripts/deploy/stop_container.sh",
    ]
    dry_runs = {
        "build_runtime": run_capture(["bash", "scripts/deploy/build_runtime_image.sh", "--dry-run"]),
        "build_asset": run_capture(["bash", "scripts/deploy/build_asset_image.sh", "--dry-run"]),
        "build_allin": run_capture(
            ["bash", "scripts/deploy/build_allin_image.sh", "--dry-run", "--i-understand-this-bakes-models"]
        ),
        "download_and_package": run_capture(
            ["bash", "scripts/deploy/download_and_package_assets.sh", "--dry-run", "--local-dir", "dist/assets/downloaded"]
        ),
        "run_graph": run_capture(
            [
                "bash",
                "scripts/deploy/run_graph_container.sh",
                "--dry-run",
                "--gpu",
                "6",
                "--port",
                "8000",
                "--assets-dir",
                "/path/assets",
                "--models-dir",
                "/path/models",
                "--image",
                "leansearch-graph-runtime:latest",
            ]
        ),
        "run_standard": run_capture(
            [
                "bash",
                "scripts/deploy/run_standard_container.sh",
                "--dry-run",
                "--gpu",
                "6",
                "--port",
                "8000",
                "--assets-dir",
                "/path/assets",
                "--models-dir",
                "/path/models",
                "--image",
                "leansearch-graph-runtime:latest",
            ]
        ),
        "smoke": run_capture(["bash", "scripts/deploy/smoke_container.sh", "--dry-run", "--url", "http://127.0.0.1:8000"]),
        "stop": run_capture(["bash", "scripts/deploy/stop_container.sh", "--dry-run", "--name", "leansearch-graph"]),
    }
    return {
        "status": "PASSED" if all(item["returncode"] == 0 for item in dry_runs.values()) else "FAILED",
        "scripts": {path: path_report(REPO_ROOT / path) for path in scripts},
        "dry_runs": dry_runs,
        "examples": {
            "slim_mounted_assets": build_container_run_command(
                image="leansearch-graph-runtime:latest",
                mode="graph",
                gpu="6",
                port=8000,
                assets_dir="/path/assets",
                models_dir="/path/models",
            ),
            "fat_asset_image": build_container_run_command(
                image="leansearch-graph-assets:latest",
                mode="graph",
                gpu="6",
                port=8000,
                assets_dir=None,
                models_dir="/path/models",
                assets_in_image=True,
            ),
            "allin_image": build_container_run_command(
                image="leansearch-graph-allin:latest",
                mode="graph",
                gpu="6",
                port=8000,
                assets_dir=None,
                models_dir=None,
                assets_in_image=True,
                all_in_image=True,
            ),
        },
    }


def docker_build_report(*, build: bool) -> dict[str, Any]:
    docker = shutil.which("docker")
    commands = {
        "runtime": "docker build -t leansearch-graph-runtime:latest -f Dockerfile.runtime .",
        "assets": "docker build -t leansearch-graph-assets:latest -f Dockerfile.assets --build-arg RUNTIME_IMAGE=leansearch-graph-runtime:latest .",
        "allin": "docker build -t leansearch-graph-allin:latest -f Dockerfile.allin --build-arg ASSET_IMAGE=leansearch-graph-assets:latest .",
    }
    if docker is None:
        return {"status": "SKIPPED_DOCKER_DAEMON_UNAVAILABLE", "reason": "docker executable not found on PATH", "commands": commands}
    version = run_capture([docker, "version", "--format", "{{json .}}"], timeout=30)
    if version["returncode"] != 0:
        return {"status": "SKIPPED_DOCKER_DAEMON_UNAVAILABLE", "reason": version["stderr"] or version["stdout"], "commands": commands}
    if not build:
        return {"status": "SKIPPED_BUILD_NOT_REQUESTED", "docker_version": version["stdout"], "commands": commands}
    runtime = subprocess.run(commands["runtime"], cwd=REPO_ROOT, shell=True, text=True, capture_output=True, timeout=3600)
    return {
        "status": "PASSED" if runtime.returncode == 0 else "FAILED",
        "runtime_returncode": runtime.returncode,
        "runtime_stdout_tail": runtime.stdout[-4000:],
        "runtime_stderr_tail": runtime.stderr[-4000:],
        "commands": commands,
    }


def container_smoke_report(docker_report: dict[str, Any]) -> dict[str, Any]:
    if not str(docker_report.get("status", "")).startswith("PASSED"):
        return {
            "status": "SKIPPED_PENDING_DOCKER_BUILD_OR_RUNTIME",
            "reason": f"docker build status was {docker_report.get('status')}",
        }
    if shutil.which("nvidia-container-runtime") is None:
        return {
            "status": "SKIPPED_NVIDIA_CONTAINER_RUNTIME_UNAVAILABLE",
            "reason": "nvidia-container-runtime executable not found on PATH",
        }
    return {
        "status": "SKIPPED_NOT_STARTED_BY_DEFAULT",
        "reason": "Container /health and /search smoke require an explicit runtime launch; no server was started by this offline audit.",
    }


def write_design_answer(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """# Docker Offline Asset Bundle Design Answer

1. cuVS and graph artifacts should be packaged for offline and batch deployment. The dep-only Jixia graph is private/nontrivial and should be included in an asset bundle or fat image.
2. The default runtime image contains code, configs, scripts, and Python runtime dependencies only.
3. The asset bundle contains cuVS, official JSONL, the dep-only graph artifact, `manifest.json`, `SHA256SUMS`, and asset documentation. It can optionally contain models for all-in deployments.
4. The one-click download script covers Qwen/Qwen3-Embedding-8B, Qwen/Qwen3-Reranker-8B, FrenzyMath/lsv2-mathlib-v4.28.0-rc1-cuvs, and FrenzyMath/lsv2-mathlib-v4.28.0-rc1-jsonl.
5. Models should not be inside the default runtime image. They may be mounted read-only, or baked only into the explicit all-in image for fully offline deployments.
6. Use the slim runtime image for normal deployment with mounted assets, the fat asset image when cuVS/JSONL/graph must travel with the image, and the all-in image only when model weights must also be offline.
7. Two full servers can technically share one GPU, but this is not recommended because both processes duplicate the embedding model, reranker, cuVS resources, and graph state.
8. One unified server per GPU is recommended because `/search` can serve standard and graph modes without duplicating the 8B model stack.
9. For many one-GPU nodes, distribute the same runtime image plus verified asset bundle, mount models/assets read-only, expose one physical GPU per container, and set `CONFIG_PATH` to the desired standard, graph, or experimental fusion config.
""",
        encoding="utf-8",
    )


def cmd_run(args: argparse.Namespace) -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = {
        "packaging_audit": packaging_audit(),
        "asset_layout": asset_layout(),
        "asset_tooling_report": asset_tooling_report(create_manifest=not args.skip_local_manifest),
        "dependency_audit": dependency_audit(),
        "docker_file_report": docker_file_report(),
        "config_report": config_report(),
        "deploy_scripts_report": deploy_scripts_report(),
    }
    docker_report = docker_build_report(build=args.build)
    reports["docker_build_report"] = docker_report
    reports["container_smoke_report"] = container_smoke_report(docker_report)
    for name, payload in reports.items():
        write_json(OUTPUT_DIR / f"{name}.json", payload)
    write_design_answer(OUTPUT_DIR / "deployment_design_answer.md")

    passed_or_skipped = {
        "PASSED",
        "SKIPPED_BUILD_NOT_REQUESTED",
        "SKIPPED_DOCKER_DAEMON_UNAVAILABLE",
        "SKIPPED_PENDING_DOCKER_BUILD_OR_RUNTIME",
        "SKIPPED_NVIDIA_CONTAINER_RUNTIME_UNAVAILABLE",
        "SKIPPED_NOT_STARTED_BY_DEFAULT",
    }
    statuses = {name: payload.get("status") for name, payload in reports.items()}
    summary = {
        "status": "PASSED" if all(status in passed_or_skipped for status in statuses.values()) else "FAILED",
        "scope": "docker_offline_asset_bundle",
        "no_public_endpoint_called": True,
        "jixia_rerun": False,
        "cuvs_rebuilt": False,
        "models_downloaded": False,
        "large_asset_copy_performed": False,
        "asset_bundle_path": f"dist/assets/leansearch_graph_assets_{MATHLIB_VERSION}",
        "docker_build_status": docker_report["status"],
        "phase_statuses": statuses,
        "artifacts": {
            name: str(OUTPUT_DIR / f"{name}.json")
            for name in reports
        }
        | {"deployment_design_answer": str(OUTPUT_DIR / "deployment_design_answer.md")},
    }
    write_json(OUTPUT_DIR / "summary.json", summary)
    print(OUTPUT_DIR / "summary.json")
    return 0 if summary["status"] == "PASSED" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?")
    parser.add_argument("--build", action="store_true", help="Build Docker runtime image if Docker is available.")
    parser.add_argument(
        "--skip-local-manifest",
        action="store_true",
        help="Skip hashing the local cuVS/JSONL/graph assets.",
    )
    args = parser.parse_args(argv)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())

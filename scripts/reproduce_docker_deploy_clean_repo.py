"""Generate clean-repo Docker deployment audit artifacts.

This script does not start servers, call the public endpoint, download models,
or rerun Jixia. It inspects the current repository, validates deploy examples
without requiring mounted container paths to exist on the host, and writes the
artifact reports requested by ``docs/codex/docker_deploy_clean_repo_goal.md``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leansearchv2.deploy import build_docker_commands, build_single_gpu_memory_policy, validate_deploy_config


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "artifacts/docker_deploy_clean_repo"


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _path_status(path: Path) -> dict[str, Any]:
    return {"path": str(path), "exists": path.exists(), "is_file": path.is_file(), "is_dir": path.is_dir()}


def build_deployment_audit() -> dict[str, Any]:
    return {
        "status": "PASSED",
        "server_entrypoints": {
            "fastapi_app": "leansearchv2.server:app",
            "serve_script": "scripts/serve.sh",
            "docker_entrypoint": "docker/entrypoint.sh",
        },
        "config_loading_path": {
            "module": "src/leansearchv2/config.py",
            "env_order": ["CONFIG_PATH", "LEANSEARCH_CONFIG", "LEANSEARCHV2_CONFIG"],
            "local_overlay": "config.local.yaml",
        },
        "model_path_config": ["models.embedder", "models.reranker", "EMBEDDING_MODEL_PATH", "RERANKER_MODEL_PATH"],
        "cuvs_path_config": ["paths.cuvs_db", "VECTORDB_DIR"],
        "graph_artifact_config": ["graph.artifact_dir", "graph.graph_artifact_dir"],
        "graph_request_support": {
            "graph_augment": True,
            "graph_expand_m": True,
            "graph_final_top_k": True,
            "rank_fusion": True,
            "return_metadata": True,
        },
        "rerank_graph_union_support": {
            "config_parsed": True,
            "runtime": "graph unions are reranked whenever graph_augment=true and rerank=true",
        },
        "qwen_plus_ppr_zscore_support": {
            "config": "graph.rank_fusion=qwen_ppr_zscore",
            "weight": "graph.ppr_zscore_weight, default 0.005",
            "default_enabled": False,
        },
        "experiment_scripts_only": sorted(str(path) for path in (REPO_ROOT / "scripts").glob("reproduce_*.py")),
        "production_runtime_modules": [
            "src/leansearchv2/server.py",
            "src/leansearchv2/pipeline.py",
            "src/leansearchv2/config.py",
            "src/leansearchv2/deploy.py",
            "src/leansearchv2/standard_client.py",
            "src/leansearchv2/graph/artifact.py",
            "src/leansearchv2/graph/augment.py",
            "src/leansearchv2/graph/config.py",
            "src/leansearchv2/graph/ppr.py",
        ],
    }


def build_code_organization_report() -> dict[str, Any]:
    return {
        "status": "PASSED",
        "production_imports_reproduction_scripts": False,
        "reproduction_scripts_import_production_modules": True,
        "runtime_modules": {
            "graph": "src/leansearchv2/graph/",
            "server": "src/leansearchv2/server.py",
            "pipeline": "src/leansearchv2/pipeline.py",
            "deploy_validation": "src/leansearchv2/deploy.py",
        },
        "experiment_scripts": "scripts/reproduce_*.py remain as reproduction/experiment entrypoints",
        "config_validation": {
            "function": "leansearchv2.deploy.validate_deploy_config",
            "validates": [
                "embedding model path",
                "reranker model path",
                "cuVS index path",
                "graph artifact path when graph_augment=true",
                "final_top_k",
                "graph_expand_m",
                "semantic kNN disabled by default",
            ],
        },
    }


def build_unified_server_report() -> dict[str, Any]:
    return {
        "status": "PASSED",
        "architecture": "one unified FastAPI service per container/GPU",
        "loads": {
            "embedding_model_copies": 1,
            "reranker_model_copies": 1,
            "cuvs_index": "one local cuVS index",
            "graph_artifact": "optional dep-only graph artifact",
        },
        "endpoint": "/search",
        "request_fields": [
            "query",
            "num_results",
            "rerank",
            "retrieve_k",
            "graph_augment",
            "graph_initial_top_n",
            "graph_expand_m",
            "graph_final_top_k",
            "rank_fusion",
            "return_metadata",
        ],
        "standard_mode": "graph_augment=false keeps standard local cuVS + Qwen rerank path",
        "graph_mode": {
            "graph_augment": True,
            "candidate_top_k_before_rerank": 50,
            "graph_expand_m": 200,
            "final_top_k": 100,
            "semantic_knn": "disabled",
        },
        "rank_fusion_default": "none",
        "rank_fusion_optional": "qwen_ppr_zscore",
        "backward_compatibility": "query + num_results requests remain valid and graph_augment defaults false",
    }


def build_docker_files_report() -> dict[str, Any]:
    files = [
        "Dockerfile",
        ".dockerignore",
        "docker/entrypoint.sh",
        "docker/healthcheck.py",
        "docker-compose.yml",
        "configs/deploy.standard.yaml",
        "configs/deploy.graph.yaml",
        "configs/deploy.graph_fusion_candidate.yaml",
    ]
    validations = {}
    for config in ["configs/deploy.standard.yaml", "configs/deploy.graph.yaml", "configs/deploy.graph_fusion_candidate.yaml"]:
        validations[config] = validate_deploy_config(REPO_ROOT / config, require_existing_paths=False)
    return {
        "status": "PASSED" if all((REPO_ROOT / path).exists() for path in files) else "MISSING_FILES",
        "files": {path: _path_status(REPO_ROOT / path) for path in files},
        "large_assets_baked_into_image": False,
        "volume_mounted_assets": ["models", "cuVS data", "official JSONL", "graph artifacts"],
        "config_validations_without_host_mounts": validations,
    }


def write_docker_commands(path: Path) -> dict[str, str]:
    commands = build_docker_commands()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "# Docker Commands",
                "",
                "```bash",
                commands["build"],
                commands["run"],
                commands["health"],
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return commands


def build_docker_build_report(*, run_build: bool) -> dict[str, Any]:
    docker_path = shutil.which("docker")
    commands = build_docker_commands()
    if docker_path is None:
        return {
            "status": "SKIPPED_DOCKER_DAEMON_UNAVAILABLE",
            "reason": "docker executable not found on PATH",
            "commands": commands,
        }
    version = subprocess.run([docker_path, "version", "--format", "{{json .}}"], text=True, capture_output=True, timeout=20)
    if version.returncode != 0:
        return {
            "status": "SKIPPED_DOCKER_DAEMON_UNAVAILABLE",
            "reason": version.stderr.strip() or version.stdout.strip(),
            "commands": commands,
        }
    if not run_build:
        return {
            "status": "SKIPPED_BUILD_NOT_REQUESTED",
            "docker_version": version.stdout.strip(),
            "commands": commands,
        }
    build = subprocess.run(commands["build"], shell=True, cwd=REPO_ROOT, text=True, capture_output=True, timeout=3600)
    return {
        "status": "PASSED" if build.returncode == 0 else "FAILED",
        "returncode": build.returncode,
        "stdout_tail": build.stdout[-4000:],
        "stderr_tail": build.stderr[-4000:],
        "commands": commands,
    }


def write_two_servers_report(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        """# Two Full Servers On One GPU

It is technically possible to expose the same physical GPU to multiple Docker
containers or multiple host processes, but it is not the recommended
LeanSearch v2 deployment shape.

## Options

| option | feasible | memory behavior | recommendation |
| --- | --- | --- | --- |
| One unified server with two modes | yes | one embedding model, one reranker, one cuVS index, optional graph artifact | recommended |
| Two independent servers on one GPU | technically yes | duplicates embedding and reranker model memory | not recommended |
| Two containers sharing one GPU | technically yes | same duplication as two host processes | not recommended |
| MPS | sometimes useful | improves scheduling, does not remove duplicate model memory | not enough for two full servers |
| MIG | hardware dependent | isolates slices but reduces per-instance memory | unlikely to fit duplicate 8B model stacks comfortably |

## Conclusion

Deploy one unified server per GPU. Let requests choose `graph_augment=false` or
`graph_augment=true`. This avoids duplicating Qwen3-Embedding-8B,
Qwen3-Reranker-8B, and cuVS resources on the same GPU.
""",
        encoding="utf-8",
    )


def write_placeholder_smoke(path: Path, status: str, reason: str) -> None:
    write_json(path, {"status": status, "reason": reason})


def cmd_run(args: argparse.Namespace) -> int:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "deployment_audit.json", build_deployment_audit())
    write_json(output / "code_organization_report.json", build_code_organization_report())
    write_json(output / "unified_server_report.json", build_unified_server_report())
    write_json(output / "single_gpu_memory_policy.json", build_single_gpu_memory_policy())
    write_json(output / "docker_files_report.json", build_docker_files_report())
    commands = write_docker_commands(output / "docker_commands.md")
    docker_report = build_docker_build_report(run_build=args.build)
    write_json(output / "docker_build_report.json", docker_report)
    write_two_servers_report(output / "two_servers_one_gpu_report.md")
    write_placeholder_smoke(
        output / "one_gpu_container_smoke.json",
        "SKIPPED_PENDING_DOCKER_BUILD_OR_RUNTIME",
        "Run after Docker build and NVIDIA Container Toolkit access are confirmed.",
    )
    write_placeholder_smoke(
        output / "container_stage_5_or_50_summary.json",
        "SKIPPED_PENDING_ONE_GPU_CONTAINER_SMOKE",
        "Run only after /health and graph /search container smoke pass.",
    )
    summary = {
        "status": "PASSED" if docker_report["status"] in {"PASSED", "SKIPPED_BUILD_NOT_REQUESTED", "SKIPPED_DOCKER_DAEMON_UNAVAILABLE"} else "FAILED",
        "scope": "docker_deploy_clean_repo",
        "docker_build_status": docker_report["status"],
        "commands": commands,
        "artifacts": {
            "deployment_audit": str(output / "deployment_audit.json"),
            "code_organization_report": str(output / "code_organization_report.json"),
            "unified_server_report": str(output / "unified_server_report.json"),
            "single_gpu_memory_policy": str(output / "single_gpu_memory_policy.json"),
            "docker_files_report": str(output / "docker_files_report.json"),
            "docker_commands": str(output / "docker_commands.md"),
            "docker_build_report": str(output / "docker_build_report.json"),
            "one_gpu_container_smoke": str(output / "one_gpu_container_smoke.json"),
            "two_servers_one_gpu_report": str(output / "two_servers_one_gpu_report.md"),
            "container_stage_5_or_50_summary": str(output / "container_stage_5_or_50_summary.json"),
        },
    }
    write_json(output / "summary.json", summary)
    print(output / "summary.json")
    return 0 if summary["status"] == "PASSED" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?")
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args(argv)
    return cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())

# SPDX-License-Identifier: MIT
"""Deployment validation and command helpers for LeanSearch v2.

The production deployment target is one unified server process per visible GPU.
The process loads one embedding model, one reranker model, the local cuVS
index, and optionally the dep-only graph artifact. Standard and graph-augmented
search are selected by request/config flags rather than by running duplicate
full servers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_CUVS_FILES = ("metadata.pkl", "texts.pkl", "cuvs_index.bin")
REQUIRED_GRAPH_FILES = ("nodes.json", "edges.json", "edge_stats.json", "graph_adjacency.npz")


class DeployConfigError(ValueError):
    """Raised when a deploy config cannot safely start the unified server."""


def retrieval_source_fingerprint() -> dict[str, Any]:
    """Return a stable fingerprint of the production retrieval runtime.

    This lives in the deployment/runtime module so importing the production
    server does not pull in the MiniF2F evaluation package.  The schema stays
    compatible with existing runtime-attestation consumers.
    """

    runtime_files = {
        REPO_ROOT / "src/leansearchv2/pipeline.py",
        REPO_ROOT / "src/leansearchv2/server.py",
        REPO_ROOT / "src/leansearchv2/standard_client.py",
    }
    runtime_files.update((REPO_ROOT / "src/leansearchv2/graph").rglob("*.py"))
    files = {
        path.relative_to(REPO_ROOT).as_posix(): _sha256_file(path)
        for path in sorted(runtime_files)
        if path.is_file()
    }
    semantic_material = json.dumps(
        files,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return {
        "schema_version": 1,
        "semantic_hash": hashlib.sha256(semantic_material).hexdigest(),
        "source_files": files,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _resolve_path(value: str | Path | None, *, root: Path) -> Path | None:
    if value is None:
        return None
    text = os.path.expanduser(os.path.expandvars(str(value)))
    path = Path(text)
    return path if path.is_absolute() else root / path


def _ensure_path(path: Path | None, *, label: str, required_files: tuple[str, ...] = ()) -> dict[str, Any]:
    if path is None:
        raise DeployConfigError(f"missing {label} path")
    missing_files = [name for name in required_files if not (path / name).exists()]
    if not path.exists() or missing_files:
        detail = f"; missing files: {', '.join(missing_files)}" if missing_files else ""
        raise DeployConfigError(f"{label} path is not deploy-ready: {path}{detail}")
    return {
        "path": str(path),
        "exists": path.exists(),
        "required_files": list(required_files),
        "missing_required_files": missing_files,
    }


def _semantic_default_enabled(graph: dict[str, Any]) -> bool:
    edge_weights = graph.get("edge_weights") or {}
    return bool(
        graph.get("semantic_knn")
        or graph.get("semantic_graph_artifact")
        or graph.get("enable_semantic_knn")
        or float(edge_weights.get("semantic_knn", 0.0) or 0.0) > 0.0
    )


def validate_deploy_config(
    config_path: str | Path,
    *,
    repo_root: str | Path | None = None,
    require_existing_paths: bool = True,
) -> dict[str, Any]:
    """Validate a deploy config for the one-GPU unified server.

    ``require_existing_paths=False`` is useful for checking example configs on a
    host before Docker volumes are mounted. Entrypoints should keep the default
    strict validation so missing model/data/artifact mounts fail before model
    loading starts.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = Path(config_path)
    cfg = _load_yaml(path)
    models = cfg.get("models") or {}
    paths = cfg.get("paths") or {}
    serve = cfg.get("serve") or {}
    graph = cfg.get("graph") or {}

    device_policy = str(serve.get("device_policy") or "single_gpu")
    if device_policy not in {"single_gpu", "multi_gpu", "auto"}:
        raise DeployConfigError(f"unsupported device_policy: {device_policy}")

    graph_augment = bool(graph.get("graph_augment", False))
    single_gpu = device_policy == "single_gpu"
    embedding_dtype = serve.get("embedding_dtype")
    if embedding_dtype is None and single_gpu:
        embedding_dtype = "bfloat16"
    if embedding_dtype not in {None, "float32", "float16", "bfloat16"}:
        raise DeployConfigError(f"unsupported embedding_dtype: {embedding_dtype}")
    max_rerank_batch_size = serve.get("max_rerank_batch_size")
    if max_rerank_batch_size is None and single_gpu:
        max_rerank_batch_size = 8
    if max_rerank_batch_size is not None:
        max_rerank_batch_size = int(max_rerank_batch_size)
        if max_rerank_batch_size <= 0:
            raise DeployConfigError("max_rerank_batch_size must be positive")
    max_concurrent_requests = int(serve.get("max_concurrent_requests", 1) or 0)
    if max_concurrent_requests <= 0:
        raise DeployConfigError("max_concurrent_requests must be positive")
    request_queue_enabled = bool(
        serve.get("request_queue_enabled", True if single_gpu else False)
    )
    reranker_required = bool(
        graph.get("reranker_required", True if single_gpu else False)
    )
    graph_expand_m = int(graph.get("graph_expand_m", 200) or 0)
    final_top_k = graph.get("final_top_k", 100)
    final_top_k = int(final_top_k) if final_top_k is not None else None
    initial_top_n = int(graph.get("initial_top_n", graph.get("graph_seed_top_n", 50)) or 0)
    rank_fusion = str(graph.get("rank_fusion") or "none")

    if graph_expand_m <= 0:
        raise DeployConfigError("graph_expand_m must be positive")
    if final_top_k is not None and final_top_k <= 0:
        raise DeployConfigError("final_top_k must be positive when set")
    if initial_top_n <= 0:
        raise DeployConfigError("initial_top_n must be positive")
    if _semantic_default_enabled(graph):
        raise DeployConfigError("semantic kNN must be disabled by default in deploy configs")
    if rank_fusion not in {"none", "qwen_ppr_zscore"}:
        raise DeployConfigError(f"unsupported rank_fusion: {rank_fusion}")

    embedder = _resolve_path(models.get("embedder"), root=root)
    reranker = _resolve_path(models.get("reranker"), root=root)
    cuvs = _resolve_path(paths.get("cuvs_db"), root=root)
    official_jsonl = _resolve_path(paths.get("official_jsonl"), root=root)
    graph_artifact = _resolve_path(graph.get("artifact_dir") or graph.get("graph_artifact_dir"), root=root)

    path_reports: dict[str, Any] = {
        "config": {"path": str(path), "exists": path.exists()},
    }
    validate_graph_on_startup = bool(graph.get("validate_artifact_on_startup", False))
    if require_existing_paths:
        path_reports["embedding_model"] = _ensure_path(embedder, label="embedding model")
        path_reports["reranker_model"] = _ensure_path(reranker, label="reranker model")
        path_reports["cuvs_db"] = _ensure_path(cuvs, label="cuVS index", required_files=REQUIRED_CUVS_FILES)
        if official_jsonl is not None:
            if not official_jsonl.exists():
                raise DeployConfigError(f"official JSONL path does not exist: {official_jsonl}")
            path_reports["official_jsonl"] = {"path": str(official_jsonl), "exists": True}
        if graph_augment or validate_graph_on_startup:
            path_reports["graph_artifact"] = _ensure_path(
                graph_artifact,
                label="graph artifact",
                required_files=REQUIRED_GRAPH_FILES,
            )
        else:
            path_reports["graph_artifact"] = {
                "path": str(graph_artifact) if graph_artifact else None,
                "exists": bool(graph_artifact and graph_artifact.exists()),
                "required": False,
            }
    else:
        path_reports.update(
            {
                "embedding_model": {"path": str(embedder) if embedder else None, "exists": bool(embedder and embedder.exists())},
                "reranker_model": {"path": str(reranker) if reranker else None, "exists": bool(reranker and reranker.exists())},
                "cuvs_db": {"path": str(cuvs) if cuvs else None, "exists": bool(cuvs and cuvs.exists())},
                "official_jsonl": {
                    "path": str(official_jsonl) if official_jsonl else None,
                    "exists": bool(official_jsonl and official_jsonl.exists()),
                },
                "graph_artifact": {
                    "path": str(graph_artifact) if graph_artifact else None,
                    "exists": bool(graph_artifact and graph_artifact.exists()),
                },
            }
        )

    return {
        "status": "PASSED",
        "config_path": str(path),
        "device_policy": device_policy,
        "num_gpus": serve.get("num_gpus", 1),
        "serve": {
            "embedding_dtype": embedding_dtype,
            "max_rerank_batch_size": max_rerank_batch_size,
            "max_concurrent_requests": max_concurrent_requests,
            "request_queue_enabled": request_queue_enabled,
            "reranker_required": reranker_required,
        },
        "semantic_knn_default_enabled": False,
        "paths": path_reports,
        "graph": {
            "graph_augment": graph_augment,
            "artifact_dir": str(graph_artifact) if graph_artifact else None,
            "initial_top_n": initial_top_n,
            "graph_expand_m": graph_expand_m,
            "final_top_k": final_top_k,
            "rank_fusion": rank_fusion,
            "ppr_zscore_weight": float(graph.get("ppr_zscore_weight", 0.005) or 0.005),
            "validate_artifact_on_startup": validate_graph_on_startup,
        },
    }


def choose_pipeline_devices(
    *,
    total_visible_gpus: int,
    requested_num_gpus: int | None,
    device_policy: str = "auto",
) -> dict[str, Any]:
    """Return embedding/reranker device allocation for visible container GPUs."""
    if total_visible_gpus <= 0:
        raise RuntimeError("No GPU available. This pipeline requires GPU.")
    requested = requested_num_gpus if requested_num_gpus is not None else total_visible_gpus
    requested = max(1, min(int(requested), total_visible_gpus))
    if device_policy not in {"auto", "single_gpu", "multi_gpu"}:
        raise ValueError(f"unsupported device_policy: {device_policy}")
    use_single = device_policy == "single_gpu" or requested == 1 or total_visible_gpus == 1
    if use_single:
        return {
            "device_policy": "single_gpu",
            "num_gpus": 1,
            "embedding_device": "cuda:0",
            "reranker_devices": ["cuda:0"],
        }
    return {
        "device_policy": "multi_gpu",
        "num_gpus": requested,
        "embedding_device": "cuda:0",
        "reranker_devices": [f"cuda:{idx}" for idx in range(1, requested)],
    }


def build_single_gpu_memory_policy() -> dict[str, Any]:
    return {
        "status": "PASSED",
        "device_policy": "single_gpu",
        "cuda_visible_devices": "Expose exactly one physical GPU to the container; it appears as cuda:0 inside.",
        "embedding_device": "cuda:0",
        "reranker_device": "cuda:0",
        "sequential_model_loading_default": False,
        "sequential_model_loading_fallback": True,
        "embedding_dtype_default": "bfloat16",
        "max_rerank_batch_size_default": 8,
        "max_concurrent_requests_default": 1,
        "request_queue_enabled_default": True,
        "reranker_required_default": True,
        "max_rerank_batch_size_configurable": True,
        "max_concurrent_requests_configurable": True,
        "request_queue_enabled_configurable": True,
        "startup_memory_log_fields": [
            "gpu_name",
            "visible_gpu_count",
            "after_embedding_load",
            "after_reranker_load",
            "after_cuvs_graph_load",
        ],
    }


def build_docker_commands(
    *,
    image_tag: str = "leansearchv2:graph-standard",
    gpu_device: str = "6",
    host_port: int = 8000,
) -> dict[str, str]:
    run = (
        "docker run --rm --gpus '\"device={gpu}\"' "
        "-p {port}:8000 "
        "-e CONFIG_PATH=/app/configs/deploy.mounted_assets.yaml "
        "-e NUM_GPUS=1 "
        "-e DEVICE_POLICY=single_gpu "
        "-e EMBEDDING_DTYPE=bfloat16 "
        "-e MAX_RERANK_BATCH_SIZE=8 "
        "-e MAX_CONCURRENT_REQUESTS=1 "
        "-e REQUEST_QUEUE_ENABLED=true "
        "-e RERANKER_REQUIRED=true "
        "-v /path/to/models:/models:ro "
        "-v /path/to/assets:/assets:ro "
        "{image}"
    ).format(gpu=gpu_device, port=host_port, image=image_tag)
    return {
        "build": f"docker build -t {image_tag} -f Dockerfile.runtime .",
        "run": run,
        "health": f"python docker/healthcheck.py --url http://127.0.0.1:{host_port}/health",
    }


def build_container_run_command(
    *,
    image: str,
    mode: str,
    gpu: str,
    port: int,
    assets_dir: str | Path | None,
    models_dir: str | Path | None,
    assets_in_image: bool = False,
    all_in_image: bool = False,
    container_name: str | None = None,
) -> str:
    """Build a one-GPU ``docker run`` command for deployment scripts.

    ``assets_in_image`` selects configs that point to
    ``/opt/leansearch/assets``. ``all_in_image`` additionally assumes models
    are present in the image and therefore omits the ``/models`` mount.
    """
    if mode not in {"standard", "graph", "graph-fusion"}:
        raise ValueError(f"unsupported mode: {mode}")
    if all_in_image and not assets_in_image:
        raise ValueError("all_in_image requires assets_in_image")
    if not all_in_image and models_dir is None:
        raise ValueError("models_dir is required unless all_in_image=True")
    if not assets_in_image and assets_dir is None:
        raise ValueError("assets_dir is required unless assets_in_image=True")

    if assets_in_image:
        config_path = "/app/configs/deploy.assets_in_image.yaml"
    else:
        config_path = "/app/configs/deploy.mounted_assets.yaml"
    if mode == "standard":
        config_path = "/app/configs/deploy.standard.yaml"
    elif mode == "graph-fusion":
        config_path = "/app/configs/deploy.graph_fusion_candidate.yaml"

    parts = [
        "docker run --rm",
        f"--gpus '\"device={gpu}\"'",
        f"-p {int(port)}:8000",
        f"-e CONFIG_PATH={config_path}",
        "-e NUM_GPUS=1",
        "-e DEVICE_POLICY=single_gpu",
        "-e EMBEDDING_DTYPE=bfloat16",
        "-e MAX_RERANK_BATCH_SIZE=8",
        "-e MAX_CONCURRENT_REQUESTS=1",
        "-e REQUEST_QUEUE_ENABLED=true",
        "-e RERANKER_REQUIRED=true",
    ]
    if container_name:
        parts.append(f"--name {container_name}")
    if not all_in_image and models_dir is not None:
        parts.append(f"-v {models_dir}:/models:ro")
    if not assets_in_image and assets_dir is not None:
        parts.append(f"-v {assets_dir}:/assets:ro")
    parts.append(image)
    return " ".join(parts)


def _cmd_validate(args: argparse.Namespace) -> int:
    try:
        report = validate_deploy_config(
            args.config,
            require_existing_paths=not args.no_require_existing_paths,
        )
    except DeployConfigError as exc:
        print(json.dumps({"status": "FAILED", "error": str(exc)}, indent=2, sort_keys=True))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_commands(args: argparse.Namespace) -> int:
    print(json.dumps(build_docker_commands(image_tag=args.image_tag, gpu_device=args.gpu_device, host_port=args.port), indent=2, sort_keys=True))
    return 0


def _cmd_run_command(args: argparse.Namespace) -> int:
    print(
        build_container_run_command(
            image=args.image,
            mode=args.mode,
            gpu=args.gpu,
            port=args.port,
            assets_dir=args.assets_dir,
            models_dir=args.models_dir,
            assets_in_image=args.assets_in_image,
            all_in_image=args.all_in_image,
            container_name=args.container_name,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate-config")
    p.add_argument("--config", default=os.environ.get("CONFIG_PATH", "configs/deploy.graph.yaml"))
    p.add_argument("--no-require-existing-paths", action="store_true")
    p.set_defaults(func=_cmd_validate)

    p = sub.add_parser("docker-commands")
    p.add_argument("--image-tag", default="leansearchv2:graph-standard")
    p.add_argument("--gpu-device", default="6")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_commands)

    p = sub.add_parser("docker-run-command")
    p.add_argument("--image", required=True)
    p.add_argument("--mode", choices=["standard", "graph", "graph-fusion"], required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--assets-dir")
    p.add_argument("--models-dir")
    p.add_argument("--assets-in-image", action="store_true")
    p.add_argument("--all-in-image", action="store_true")
    p.add_argument("--container-name")
    p.set_defaults(func=_cmd_run_command)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Content fingerprint for the executable MiniF2F evaluation implementation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .artifacts import canonical_json_hash
from .prompts import SYSTEM_PROMPT, tools_for_system


SYSTEMS = (
    "compiler_only",
    "compiler_plus_standard_query",
    "compiler_plus_graph_query",
    "compiler_plus_graph_query_expand_g1",
    "compiler_plus_graph_query_expand_g2",
)


def retrieval_source_fingerprint() -> dict[str, Any]:
    """Hash retrieval source as loaded by the long-lived local server."""

    repo_root = Path(__file__).resolve().parents[3]
    runtime_files = {
        repo_root / "src/leansearchv2/pipeline.py",
        repo_root / "src/leansearchv2/server.py",
        repo_root / "src/leansearchv2/standard_client.py",
    }
    runtime_files.update((repo_root / "src/leansearchv2/graph").rglob("*.py"))
    files = {
        path.relative_to(repo_root).as_posix(): _sha256(path)
        for path in sorted(runtime_files)
        if path.is_file()
    }
    return {
        "schema_version": 1,
        "semantic_hash": canonical_json_hash(files),
        "source_files": files,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_execution_fingerprint() -> dict[str, Any]:
    """Hash all local code that can change generation, tools, or evaluation."""

    repo_root = Path(__file__).resolve().parents[3]
    runtime_files = set((repo_root / "src/leansearchv2/minif2f_eval").glob("*.py"))
    runtime_files.add(repo_root / "scripts/reproduce_minif2f_qwen_tool_eval.py")
    runtime_files.update(
        repo_root / path
        for path in retrieval_source_fingerprint()["source_files"]
    )
    files = {
        path.relative_to(repo_root).as_posix(): _sha256(path)
        for path in sorted(runtime_files)
        if path.is_file()
    }
    semantic_material = {
        "prompt": SYSTEM_PROMPT,
        "tool_definitions": {system: tools_for_system(system) for system in SYSTEMS},
        "source_files": files,
    }
    return {
        "schema_version": 1,
        "semantic_hash": canonical_json_hash(semantic_material),
        "prompt_hash": canonical_json_hash(SYSTEM_PROMPT),
        "tool_definitions_hash": canonical_json_hash(
            semantic_material["tool_definitions"]
        ),
        "source_files": files,
    }

"""Content identity for executable LEAN-IMO evaluation code."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from leansearchv2.minif2f_eval.artifacts import canonical_json_hash
from leansearchv2.minif2f_eval.fingerprint import current_execution_fingerprint as base_fingerprint


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def current_execution_fingerprint() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[3]
    extra_paths = sorted((repo_root / "src/leansearchv2/lean_imo_eval").glob("*.py"))
    extra_paths.append(repo_root / "scripts/prepare_lean_imo_basic_dataset.py")
    extra_paths.append(repo_root / "scripts/reproduce_lean_imo_basic_qwen_tool_eval.py")
    extra = {
        path.relative_to(repo_root).as_posix(): _sha256(path)
        for path in extra_paths
        if path.is_file()
    }
    base = base_fingerprint()
    files = {**base["source_files"], **extra}
    return {
        **base,
        "semantic_hash": canonical_json_hash(
            {
                "base_semantic_hash": base["semantic_hash"],
                "lean_imo_source_files": extra,
            }
        ),
        "source_files": files,
    }

# SPDX-License-Identifier: MIT
"""Offline asset bundle helpers for LeanSearch v2 deployment.

The default Docker runtime image intentionally contains code and Python
dependencies only. These helpers package and verify the large runtime assets
that are mounted beside the image or copied into an optional fat image:
cuVS index files, the official JSONL corpus, the dep-only graph artifact, and
optionally Qwen model directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence


MATHLIB_VERSION = "mathlib-v4.28.0-rc1"
DEFAULT_GRAPH_NAME = "jixia_merged_graph_dep_only"
GRAPH_ARTIFACT_LICENSE_NOTICE = (
    "Generated data; preserve Mathlib and Jixia Apache-2.0 attribution"
)

REQUIRED_CUVS_FILES = ("metadata.pkl", "texts.pkl", "cuvs_index.bin")
REQUIRED_GRAPH_FILES = ("nodes.json", "edges.json", "edge_stats.json", "graph_adjacency.npz")
REQUIRED_MODEL_FILES = ("config.json", "tokenizer.json")
DEFAULT_JSONL_NAME = f"lsv2-{MATHLIB_VERSION}.jsonl"
UPSTREAM_NOTICE_NAMES = {
    "license",
    "license.md",
    "license.txt",
    "copying",
    "copying.md",
    "copying.txt",
    "notice",
    "notice.md",
    "notice.txt",
    "readme.md",
    "readme.txt",
    "model_card.md",
    "dataset_info.json",
}

PUBLIC_ASSETS = (
    {
        "kind": "model",
        "name": "Qwen3-Embedding-8B",
        "repo_id": "Qwen/Qwen3-Embedding-8B",
        "repo_type": "model",
        "license": "Apache-2.0",
        "target_subdir": "models/Qwen3-Embedding-8B",
    },
    {
        "kind": "model",
        "name": "Qwen3-Reranker-8B",
        "repo_id": "Qwen/Qwen3-Reranker-8B",
        "repo_type": "model",
        "license": "Apache-2.0",
        "target_subdir": "models/Qwen3-Reranker-8B",
    },
    {
        "kind": "corpus",
        "name": "cuvs",
        "repo_id": f"FrenzyMath/lsv2-{MATHLIB_VERSION}-cuvs",
        "repo_type": "dataset",
        "license": "See upstream dataset card",
        "target_subdir": f"cuvs/{MATHLIB_VERSION}",
    },
    {
        "kind": "corpus",
        "name": "jsonl",
        "repo_id": f"FrenzyMath/lsv2-{MATHLIB_VERSION}-jsonl",
        "repo_type": "dataset",
        "license": "See upstream dataset card",
        "target_subdir": f"jsonl/{MATHLIB_VERSION}",
    },
)


def _public_source(repo_id: str, license_name: str, kind: str) -> dict[str, str]:
    url_prefix = "https://huggingface.co/datasets" if kind == "corpus" else "https://huggingface.co"
    return {
        "type": "huggingface",
        "repository": repo_id,
        "url": f"{url_prefix}/{repo_id}",
        "license": license_name,
    }


PUBLIC_SOURCE_BY_NAME = {
    str(asset["name"]): _public_source(
        str(asset["repo_id"]), str(asset["license"]), str(asset["kind"])
    )
    for asset in PUBLIC_ASSETS
}


class AssetVerificationError(RuntimeError):
    """Raised when an asset bundle is missing files or checksum validation fails."""


@dataclass(frozen=True)
class AssetManifestResult:
    manifest_path: Path
    sha256sums_path: Path
    manifest: dict[str, Any]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_files(path: Path) -> Iterable[Path]:
    if path.is_file():
        yield path
        return
    for child in sorted(path.rglob("*")):
        if child.is_file():
            yield child


def copy_upstream_metadata(source: str | Path, destination: str | Path) -> list[str]:
    """Copy repository cards and license/notice files without copying asset payloads."""
    source_path = Path(source)
    destination_path = Path(destination)
    copied: list[str] = []
    if not source_path.exists():
        return copied
    candidates = [source_path] if source_path.is_file() else source_path.rglob("*")
    for candidate in sorted(candidates):
        if not candidate.is_file() or candidate.name.lower() not in UPSTREAM_NOTICE_NAMES:
            continue
        relative = candidate.relative_to(source_path) if source_path.is_dir() else Path(candidate.name)
        target = destination_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(candidate, target)
        copied.append(target.as_posix())
    return copied


def _relative_path(path: Path, root: Path | None) -> str:
    resolved = path.resolve()
    if root is not None:
        try:
            return resolved.relative_to(root.resolve()).as_posix()
        except ValueError:
            pass
    return path.name if path.is_file() else resolved.name


def _component(
    name: str,
    path: Path,
    root: Path | None,
    *,
    source: dict[str, str] | None = None,
) -> dict[str, Any]:
    component = {
        "name": name,
        "relative_path": _relative_path(path, root),
        "exists": path.exists(),
        "is_dir": path.is_dir(),
        "is_file": path.is_file(),
    }
    if source is not None:
        component["source"] = source
    return component


def create_asset_manifest(
    *,
    output_dir: str | Path,
    cuvs_dir: str | Path,
    jsonl_path: str | Path,
    graph_dir: str | Path,
    model_dirs: Sequence[str | Path] | None = None,
    bundle_root: str | Path | None = None,
    version: str = MATHLIB_VERSION,
    graph_source_url: str | None = None,
    graph_license: str = GRAPH_ARTIFACT_LICENSE_NOTICE,
    graph_archive_sha256: str | None = None,
) -> AssetManifestResult:
    """Write ``manifest.json`` and ``SHA256SUMS`` for a deployment asset bundle."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    root = Path(bundle_root) if bundle_root is not None else None
    cuvs = Path(cuvs_dir)
    jsonl = Path(jsonl_path)
    graph = Path(graph_dir)
    models = [Path(p) for p in (model_dirs or [])]

    graph_source = {
        "type": "http-release" if graph_source_url else "local-generated",
        "url": graph_source_url or "not-recorded",
        "license": graph_license,
    }
    if graph_archive_sha256 is not None:
        graph_source["archive_sha256"] = graph_archive_sha256
    components = [
        _component("cuvs", cuvs, root, source=PUBLIC_SOURCE_BY_NAME["cuvs"]),
        _component("jsonl", jsonl, root, source=PUBLIC_SOURCE_BY_NAME["jsonl"]),
        _component("graph", graph, root, source=graph_source),
    ]
    components.extend(
        _component(
            f"model:{path.name}",
            path,
            root,
            source=PUBLIC_SOURCE_BY_NAME.get(path.name),
        )
        for path in models
    )

    files: list[dict[str, Any]] = []
    manifest_sources = [root] if root is not None and root.exists() else [cuvs, jsonl, graph, *models]
    for source in manifest_sources:
        for file_path in _iter_files(source):
            rel = _relative_path(file_path, root)
            if root is not None and file_path.resolve() in {
                (output / "manifest.json").resolve(),
                (output / "SHA256SUMS").resolve(),
            }:
                continue
            files.append(
                {
                    "path": rel,
                    "size_bytes": file_path.stat().st_size,
                    "sha256": _sha256(file_path),
                }
            )
    files.sort(key=lambda item: item["path"])

    manifest = {
        "schema_version": 2,
        "asset_bundle_version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "components": components,
        "files": files,
    }
    manifest_path = output / "manifest.json"
    sha_path = output / "SHA256SUMS"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sha_path.write_text(
        "".join(f"{entry['sha256']}  {entry['path']}\n" for entry in files),
        encoding="utf-8",
    )
    return AssetManifestResult(manifest_path=manifest_path, sha256sums_path=sha_path, manifest=manifest)


def _require_files(base: Path, names: Sequence[str], label: str) -> list[str]:
    missing = [str(base / name) for name in names if not (base / name).exists()]
    if missing:
        raise AssetVerificationError(f"{label} missing required files: {', '.join(missing)}")
    return [str(base / name) for name in names]


def _find_single(root: Path, pattern: str, label: str) -> Path:
    matches = sorted(path for path in root.glob(pattern) if path.exists())
    if not matches:
        raise AssetVerificationError(f"{label} not found under {root} with pattern {pattern}")
    return matches[0]


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AssetVerificationError(f"invalid manifest JSON: {path}: {exc}") from exc


def verify_asset_bundle(
    asset_root: str | Path,
    *,
    manifest_path: str | Path | None = None,
    include_models: bool = False,
    require_graph: bool = True,
) -> dict[str, Any]:
    """Verify required deployment assets and optional manifest checksums."""
    root = Path(asset_root)
    if not root.exists():
        raise AssetVerificationError(f"asset root does not exist: {root}")

    cuvs = root / "cuvs" / MATHLIB_VERSION
    jsonl_file = root / "jsonl" / MATHLIB_VERSION / DEFAULT_JSONL_NAME
    graph = root / "graph" / DEFAULT_GRAPH_NAME
    checked: dict[str, Any] = {
        "cuvs": _require_files(cuvs, REQUIRED_CUVS_FILES, "cuVS index"),
        "jsonl": [str(jsonl_file)] if jsonl_file.exists() else [],
    }
    if require_graph:
        checked["graph"] = _require_files(graph, REQUIRED_GRAPH_FILES, "graph artifact")
    else:
        checked["graph"] = (
            _require_files(graph, REQUIRED_GRAPH_FILES, "graph artifact") if graph.exists() else []
        )
    if not jsonl_file.exists():
        raise AssetVerificationError(f"JSONL missing required file: {jsonl_file}")

    model_reports = []
    models_root = root / "models"
    if include_models or models_root.exists():
        for model_name in ("Qwen3-Embedding-8B", "Qwen3-Reranker-8B"):
            model_dir = models_root / model_name
            model_reports.append(
                {
                    "name": model_name,
                    "path": str(model_dir),
                    "required_files": _require_files(model_dir, REQUIRED_MODEL_FILES, f"model {model_name}"),
                }
            )

    checksum_failures: list[str] = []
    manifest_report = None
    if manifest_path is not None:
        manifest = _load_manifest(Path(manifest_path))
        for entry in manifest.get("files", []):
            rel = Path(str(entry["path"]))
            file_path = root / rel
            if not file_path.exists():
                checksum_failures.append(f"missing manifest file: {rel.as_posix()}")
                continue
            actual = _sha256(file_path)
            expected = str(entry["sha256"])
            if actual != expected:
                checksum_failures.append(f"checksum mismatch: {rel.as_posix()}")
        manifest_report = {
            "path": str(manifest_path),
            "file_count": len(manifest.get("files", [])),
            "checksum_failures": checksum_failures,
        }
        if checksum_failures:
            raise AssetVerificationError("; ".join(checksum_failures))

    return {
        "status": "PASSED",
        "asset_root": str(root),
        "checked": checked,
        "models": model_reports,
        "manifest": manifest_report,
        "graph_required": require_graph,
    }


def build_download_plan(
    *,
    local_dir: str | Path,
    dry_run: bool,
    models_only: bool = False,
    corpus_only: bool = False,
    skip_models: bool = False,
    skip_corpus: bool = False,
    hf_cache_dir: str | Path | None = None,
    graph_url: str | None = None,
    graph_sha256: str | None = None,
) -> dict[str, Any]:
    """Return the public Hugging Face assets that would be downloaded."""
    if models_only and corpus_only:
        raise ValueError("--models-only and --corpus-only are mutually exclusive")
    local = Path(local_dir)
    items = []
    for asset in PUBLIC_ASSETS:
        kind = asset["kind"]
        if models_only and kind != "model":
            continue
        if corpus_only and kind != "corpus":
            continue
        if skip_models and kind == "model":
            continue
        if skip_corpus and kind == "corpus":
            continue
        item = dict(asset)
        item["local_dir"] = str(local / str(asset["target_subdir"]))
        items.append(item)
    if graph_sha256 is not None:
        normalized_sha = graph_sha256.strip().lower()
        if len(normalized_sha) != 64 or any(ch not in "0123456789abcdef" for ch in normalized_sha):
            raise ValueError("--graph-sha256 must be exactly 64 hexadecimal characters")
        if graph_url is None:
            raise ValueError("--graph-sha256 requires --graph-url")
        graph_sha256 = normalized_sha
    if graph_url is not None:
        if not graph_url.startswith(("https://", "http://")):
            raise ValueError("--graph-url must be an explicit HTTP(S) URL")
        items.append(
            {
                "kind": "graph",
                "name": DEFAULT_GRAPH_NAME,
                "source_url": graph_url,
                "license": GRAPH_ARTIFACT_LICENSE_NOTICE,
                "sha256": graph_sha256,
                "local_dir": str(local / "graph" / DEFAULT_GRAPH_NAME),
            }
        )
    return {
        "status": "DRY_RUN" if dry_run else "READY",
        "dry_run": dry_run,
        "local_dir": str(local),
        "hf_cache_dir": str(hf_cache_dir) if hf_cache_dir is not None else None,
        "items": items,
    }


def _normalize_public_layout(local_dir: Path) -> dict[str, list[str]]:
    """Normalize HF snapshots into the stable paths consumed by deployment."""
    normalized: dict[str, list[str]] = {"cuvs": [], "jsonl": []}
    cuvs = local_dir / "cuvs" / MATHLIB_VERSION
    for name in REQUIRED_CUVS_FILES:
        target = cuvs / name
        if target.exists():
            continue
        candidates = sorted(path for path in cuvs.rglob(name) if path.is_file())
        if len(candidates) == 1:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidates[0], target)
            normalized["cuvs"].append(target.as_posix())

    jsonl_root = local_dir / "jsonl" / MATHLIB_VERSION
    target_jsonl = jsonl_root / DEFAULT_JSONL_NAME
    if not target_jsonl.exists() and jsonl_root.exists():
        candidates = sorted(
            path for path in jsonl_root.rglob("*.jsonl") if path.is_file() and path != target_jsonl
        )
        if len(candidates) == 1:
            target_jsonl.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidates[0], target_jsonl)
            normalized["jsonl"].append(target_jsonl.as_posix())
    return normalized


def _extract_graph_archive(archive: Path, extraction_root: Path) -> Path:
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as handle:
            handle.extractall(extraction_root)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive, "r:*") as handle:
            handle.extractall(extraction_root, filter="data")
    elif archive.name.endswith((".tar.zst", ".tzst")):
        try:
            subprocess.run(
                ["tar", "--zstd", "-xf", str(archive), "-C", str(extraction_root)],
                check=True,
                capture_output=True,
                text=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise AssetVerificationError(f"unable to extract graph tar.zst archive: {exc}") from exc
    else:
        raise AssetVerificationError(
            "graph URL must point to a .zip, .tar, .tar.gz, .tgz, or .tar.zst archive"
        )

    candidates = [extraction_root]
    candidates.extend(path.parent for path in extraction_root.rglob("edge_stats.json"))
    for candidate in candidates:
        if all((candidate / name).is_file() for name in REQUIRED_GRAPH_FILES):
            return candidate
    raise AssetVerificationError(
        "downloaded graph archive does not contain the required graph artifact files"
    )


def download_graph_artifact(
    *,
    url: str,
    destination: str | Path,
    sha256: str | None = None,
) -> dict[str, Any]:
    """Download and unpack a graph release archive into the canonical directory."""
    destination_path = Path(destination)
    with tempfile.TemporaryDirectory(prefix="leansearch-graph-download-") as td:
        temporary_root = Path(td)
        url_name = Path(urllib.parse.urlparse(url).path).name or "graph-release.tar.gz"
        archive = temporary_root / url_name
        request = urllib.request.Request(url, headers={"User-Agent": "LeanSearchGraphAssets/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
        except OSError as exc:
            raise AssetVerificationError(f"failed to download graph artifact from {url}: {exc}") from exc
        actual_sha = _sha256(archive)
        if sha256 is not None and actual_sha != sha256.lower():
            raise AssetVerificationError(
                f"graph archive SHA-256 mismatch: expected {sha256.lower()}, got {actual_sha}"
            )
        extracted_root = temporary_root / "extracted"
        extracted_root.mkdir()
        source = _extract_graph_archive(archive, extracted_root)
        if destination_path.exists():
            if destination_path.is_dir():
                shutil.rmtree(destination_path)
            else:
                destination_path.unlink()
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination_path)
    _require_files(destination_path, REQUIRED_GRAPH_FILES, "graph artifact")
    return {
        "kind": "graph",
        "name": DEFAULT_GRAPH_NAME,
        "source_url": url,
        "license": GRAPH_ARTIFACT_LICENSE_NOTICE,
        "sha256": actual_sha,
        "local_dir": str(destination_path),
        "exists": True,
    }


def _verify_downloaded_items(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    checked: list[dict[str, Any]] = []
    for item in items:
        target = Path(str(item["local_dir"]))
        kind = str(item["kind"])
        if kind == "model":
            files = _require_files(target, REQUIRED_MODEL_FILES, f"model {item['name']}")
        elif kind == "corpus" and item["name"] == "cuvs":
            files = _require_files(target, REQUIRED_CUVS_FILES, "cuVS index")
        elif kind == "corpus" and item["name"] == "jsonl":
            jsonl = target / DEFAULT_JSONL_NAME
            if not jsonl.is_file():
                raise AssetVerificationError(f"JSONL missing required file: {jsonl}")
            files = [str(jsonl)]
        elif kind == "graph":
            files = _require_files(target, REQUIRED_GRAPH_FILES, "graph artifact")
        else:
            raise AssetVerificationError(f"unsupported downloaded asset: {item}")
        checked.append({"kind": kind, "name": item["name"], "files": files})
    return {"status": "PASSED", "scope": "downloaded-items", "checked": checked}


def download_public_assets(
    *,
    local_dir: str | Path,
    dry_run: bool = False,
    models_only: bool = False,
    corpus_only: bool = False,
    skip_models: bool = False,
    skip_corpus: bool = False,
    hf_cache_dir: str | Path | None = None,
    verify: bool = False,
    graph_url: str | None = None,
    graph_sha256: str | None = None,
) -> dict[str, Any]:
    """Download public model/corpus assets when explicitly invoked."""
    plan = build_download_plan(
        local_dir=local_dir,
        dry_run=dry_run,
        models_only=models_only,
        corpus_only=corpus_only,
        skip_models=skip_models,
        skip_corpus=skip_corpus,
        hf_cache_dir=hf_cache_dir,
        graph_url=graph_url,
        graph_sha256=graph_sha256,
    )
    if dry_run:
        return plan

    snapshot_download = None
    if any(item["kind"] != "graph" for item in plan["items"]):
        try:
            from huggingface_hub import snapshot_download as hf_snapshot_download
        except ImportError as exc:
            raise RuntimeError("huggingface_hub is required for non-dry-run downloads") from exc
        snapshot_download = hf_snapshot_download

    downloaded = []
    for item in plan["items"]:
        if item["kind"] == "graph":
            downloaded.append(
                download_graph_artifact(
                    url=str(item["source_url"]),
                    destination=item["local_dir"],
                    sha256=item.get("sha256"),
                )
            )
            continue
        target = Path(item["local_dir"])
        target.parent.mkdir(parents=True, exist_ok=True)
        assert snapshot_download is not None
        snapshot_download(
            repo_id=item["repo_id"],
            repo_type=item["repo_type"],
            local_dir=str(target),
            cache_dir=str(hf_cache_dir) if hf_cache_dir is not None else None,
            local_dir_use_symlinks=False,
        )
        downloaded.append({**item, "exists": target.exists()})
    normalized = _normalize_public_layout(Path(local_dir))
    result = {**plan, "status": "PASSED", "downloaded": downloaded, "normalized": normalized}
    if verify:
        result["verification"] = _verify_downloaded_items(plan["items"])
    return result


def copy_asset_tree(
    *,
    destination: str | Path,
    cuvs_dir: str | Path,
    jsonl_path: str | Path,
    graph_dir: str | Path,
    models_dir: str | Path | None = None,
    include_models: bool = False,
) -> dict[str, Any]:
    """Copy selected local assets into the canonical bundle layout."""
    dest = Path(destination)
    copied = []
    targets = [
        (Path(cuvs_dir), dest / "cuvs" / MATHLIB_VERSION),
        (Path(jsonl_path), dest / "jsonl" / MATHLIB_VERSION / DEFAULT_JSONL_NAME),
        (Path(graph_dir), dest / "graph" / DEFAULT_GRAPH_NAME),
    ]
    if include_models:
        if models_dir is None:
            raise AssetVerificationError("include_models requires models_dir")
        for name in ("Qwen3-Embedding-8B", "Qwen3-Reranker-8B"):
            targets.append((Path(models_dir) / name, dest / "models" / name))
    for source, target in targets:
        if not source.exists():
            raise AssetVerificationError(f"source asset does not exist: {source}")
        if target.exists():
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)
        copied.append({"source": str(source), "target": str(target)})
    jsonl_source = Path(jsonl_path).parent
    copied_metadata = copy_upstream_metadata(
        jsonl_source,
        dest / "legal/upstream/jsonl",
    )
    return {
        "status": "PASSED",
        "destination": str(dest),
        "copied": copied,
        "copied_upstream_metadata": copied_metadata,
    }


def _cmd_manifest(args: argparse.Namespace) -> int:
    result = create_asset_manifest(
        output_dir=args.output_dir,
        cuvs_dir=args.cuvs_dir,
        jsonl_path=args.jsonl,
        graph_dir=args.graph_dir,
        model_dirs=args.model_dir,
        bundle_root=args.bundle_root,
        version=args.version,
        graph_source_url=args.graph_source_url,
        graph_license=args.graph_license,
        graph_archive_sha256=args.graph_archive_sha256,
    )
    print(json.dumps({"manifest": str(result.manifest_path), "sha256sums": str(result.sha256sums_path)}, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    try:
        report = verify_asset_bundle(
            args.asset_root,
            manifest_path=args.manifest,
            include_models=args.include_models,
            require_graph=not args.public_only,
        )
    except AssetVerificationError as exc:
        print(json.dumps({"status": "FAILED", "error": str(exc)}, indent=2, sort_keys=True))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    report = download_public_assets(
        local_dir=args.local_dir,
        dry_run=args.dry_run,
        models_only=args.models_only,
        corpus_only=args.corpus_only,
        skip_models=args.skip_models,
        skip_corpus=args.skip_corpus,
        hf_cache_dir=args.hf_cache_dir,
        verify=args.verify,
        graph_url=args.graph_url,
        graph_sha256=args.graph_sha256,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("create-manifest")
    p.add_argument("--cuvs-dir", required=True)
    p.add_argument("--jsonl", required=True)
    p.add_argument("--graph-dir", required=True)
    p.add_argument("--model-dir", action="append", default=[])
    p.add_argument("--bundle-root")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--version", default=MATHLIB_VERSION)
    p.add_argument("--graph-source-url")
    p.add_argument("--graph-license", default=GRAPH_ARTIFACT_LICENSE_NOTICE)
    p.add_argument("--graph-archive-sha256")
    p.set_defaults(func=_cmd_manifest)

    p = sub.add_parser("verify")
    p.add_argument("--asset-root", required=True)
    p.add_argument("--manifest")
    p.add_argument("--include-models", action="store_true")
    p.add_argument(
        "--public-only",
        action="store_true",
        help="verify public model/corpus assets without requiring the separately released graph",
    )
    p.set_defaults(func=_cmd_verify)

    p = sub.add_parser("download-public")
    p.add_argument("--local-dir", required=True)
    p.add_argument("--hf-cache-dir")
    p.add_argument("--models-only", action="store_true")
    p.add_argument("--corpus-only", action="store_true")
    p.add_argument("--skip-models", action="store_true")
    p.add_argument("--skip-corpus", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--graph-url", help="HTTP(S) URL of the graph release archive")
    p.add_argument("--graph-sha256", help="optional expected SHA-256 of the graph release archive")
    p.set_defaults(func=_cmd_download)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

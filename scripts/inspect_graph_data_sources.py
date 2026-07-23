#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Download and inspect graph-source declaration record files."""

from __future__ import annotations

import argparse
import fnmatch
import importlib.util
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "src" / "leansearchv2" / "graph" / "schema_inspection.py"
SPEC = importlib.util.spec_from_file_location("leansearchv2_graph_schema_inspection", SCHEMA_PATH)
assert SPEC is not None and SPEC.loader is not None
schema_inspection = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(schema_inspection)

REFERENCE_FIELDS = schema_inspection.REFERENCE_FIELDS
inspect_record_sources = schema_inspection.inspect_record_sources
record_files = schema_inspection.record_files


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = "FrenzyMath/lsv2-mathlib-v4.28.0-rc1-jsonl"
DEFAULT_OFFICIAL_DIR = REPO_ROOT / "data" / "jsonl" / "mathlib-v4.28.0-rc1"
DEFAULT_OFFICIAL_REPORT = REPO_ROOT / "artifacts" / "jsonl_schema_inspection" / "official_released_jsonl_schema.json"
DEFAULT_CANDIDATE_REPORT = REPO_ROOT / "artifacts" / "jsonl_schema_inspection" / "local_jixia_candidate_schema.json"
CANDIDATE_PATTERNS = [
    "mathlib_declarations.jsonl",
    "merged.jsonl",
    "declarations.jsonl",
    "*merged*.jsonl",
    "*jixia*.jsonl",
    "*.sym.json",
    "*sym*.json",
]


def _download_with_huggingface_hub(repo_id: str, local_dir: Path) -> dict[str, Any] | None:
    try:
        from huggingface_hub import snapshot_download
    except Exception:
        return None
    try:
        path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(local_dir),
            local_dir_use_symlinks=False,
        )
    except TypeError:
        path = snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(local_dir))
    return {"method": "huggingface_hub", "snapshot_path": str(path)}


def _download_with_http_api(repo_id: str, local_dir: Path) -> dict[str, Any]:
    api = f"https://huggingface.co/api/datasets/{repo_id}/tree/main?recursive=1"
    with urllib.request.urlopen(api, timeout=120) as response:
        entries = json.loads(response.read().decode("utf-8"))
    downloaded: list[str] = []
    skipped: list[str] = []
    for entry in entries:
        if entry.get("type") != "file":
            continue
        path = str(entry.get("path") or "")
        if not path:
            continue
        if not any(path.lower().endswith(suffix) for suffix in [".json", ".jsonl", ".json.gz", ".jsonl.gz", ".parquet"]):
            skipped.append(path)
            continue
        target = local_dir / path
        target.parent.mkdir(parents=True, exist_ok=True)
        quoted = urllib.parse.quote(path)
        url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{quoted}?download=true"
        with urllib.request.urlopen(url, timeout=300) as response, target.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        downloaded.append(str(target))
    return {"method": "http_api", "api": api, "downloaded_files": downloaded, "skipped_files": skipped}


def _snapshot_download(repo_id: str, local_dir: Path) -> dict[str, Any]:
    local_dir.mkdir(parents=True, exist_ok=True)
    try:
        details = _download_with_huggingface_hub(repo_id, local_dir)
        if details is None:
            details = _download_with_http_api(repo_id, local_dir)
        return {"status": "PASSED", "repo_id": repo_id, "local_dir": str(local_dir), **details}
    except Exception as exc:
        return {"status": "FAILED_DOWNLOAD", "repo_id": repo_id, "local_dir": str(local_dir), "error": str(exc)}


def _download_status_without_download(
    repo_id: str, local_dir: Path, report_path: Path, official_files: list[Path]
) -> dict[str, Any]:
    if report_path.exists():
        try:
            previous = json.loads(report_path.read_text()).get("download_status")
        except Exception:
            previous = None
        if isinstance(previous, dict) and previous.get("status") == "PASSED":
            return previous
    if official_files:
        return {
            "status": "REUSED_EXISTING_DOWNLOAD",
            "repo_id": repo_id,
            "local_dir": str(local_dir),
            "files": [str(path) for path in official_files],
        }
    return {"status": "SKIPPED", "repo_id": repo_id, "local_dir": str(local_dir)}


def _matches_candidate(path: Path) -> bool:
    name = path.name
    return any(fnmatch.fnmatch(name, pattern) for pattern in CANDIDATE_PATTERNS)


def find_candidate_files(roots: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        if root.is_file():
            if _matches_candidate(root):
                files.append(root)
            continue
        for path in root.rglob("*"):
            if path.is_file() and _matches_candidate(path):
                files.append(path)
    return sorted(dict.fromkeys(files))


def _structured_ref_total(report: dict[str, Any]) -> int:
    counts = report.get("nonempty_counts") or {}
    return sum(int(counts.get(field) or 0) for field in REFERENCE_FIELDS)


def _looks_like_merged_jixia_jsonl(path: Path, report: dict[str, Any], type_value_total: int) -> bool:
    name = path.name
    merged_name = any(
        fnmatch.fnmatch(name, pattern)
        for pattern in [
            "mathlib_declarations.jsonl",
            "merged.jsonl",
            "declarations.jsonl",
            "*merged*.jsonl",
            "*jixia*.jsonl",
        ]
    )
    return (
        merged_name
        and type_value_total > 0
        and int(report.get("distinct_declaration_names") or 0) > 0
    )


def _candidate_role(path: Path, report: dict[str, Any], structured_ref_total: int, type_value_total: int) -> str:
    if _looks_like_merged_jixia_jsonl(path, report, type_value_total):
        return "merged_jixia_candidate_with_structured_refs"
    if structured_ref_total > 0:
        return "structured_refs_not_merged_jixia_jsonl"
    return "no_structured_refs"


def inspect_candidates(files: list[Path]) -> dict[str, Any]:
    candidates = []
    has_merged_jixia_refs = False
    structured_reference_files: list[str] = []
    for path in files:
        report = inspect_record_sources([path])
        structured_ref_total = _structured_ref_total(report)
        type_value_total = sum(int((report.get("nonempty_counts") or {}).get(field) or 0) for field in ["typeReferences", "valueReferences"])
        role = _candidate_role(path, report, structured_ref_total, type_value_total)
        if structured_ref_total > 0:
            structured_reference_files.append(str(path))
        candidate = {
            "path": str(path),
            "candidate_role": role,
            "total_rows": report.get("total_rows", 0),
            "distinct_declaration_names": report.get("distinct_declaration_names", 0),
            "nonempty_counts": report.get("nonempty_counts", {}),
            "fields_present": report.get("fields_present", []),
            "errors": report.get("errors", []),
            "structured_ref_total": structured_ref_total,
            "type_value_reference_total": type_value_total,
            "has_type_or_value_references": type_value_total > 0,
        }
        has_merged_jixia_refs = has_merged_jixia_refs or role == "merged_jixia_candidate_with_structured_refs"
        candidates.append(candidate)
    return {
        "candidate_count": len(candidates),
        "structured_reference_file_count": len(structured_reference_files),
        "structured_reference_files": structured_reference_files,
        "real_jixia_dependency_graph_status": (
            "FOUND_MERGED_JSONL_WITH_STRUCTURED_REFS" if has_merged_jixia_refs else "BLOCKED_MISSING_MERGED_JSONL"
        ),
        "candidates": candidates,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--official-dir", default=str(DEFAULT_OFFICIAL_DIR))
    parser.add_argument("--official-report", default=str(DEFAULT_OFFICIAL_REPORT))
    parser.add_argument("--candidate-report", default=str(DEFAULT_CANDIDATE_REPORT))
    parser.add_argument("--download-official", action="store_true")
    parser.add_argument("--search-root", action="append", default=[])
    args = parser.parse_args()

    official_dir = Path(args.official_dir)
    official_out = Path(args.official_report)
    if args.download_official:
        download_status = _snapshot_download(args.dataset, official_dir)

    official_files = record_files([official_dir])
    if not args.download_official:
        download_status = _download_status_without_download(args.dataset, official_dir, official_out, official_files)
    official_report = inspect_record_sources(official_files)
    official_report["download_status"] = download_status
    official_report["dataset"] = args.dataset
    official_report["local_dir"] = str(official_dir)
    official_out.parent.mkdir(parents=True, exist_ok=True)
    official_out.write_text(json.dumps(official_report, ensure_ascii=False, indent=2))

    roots = [Path(root) for root in args.search_root]
    candidate_report = inspect_candidates(find_candidate_files(roots)) if roots else {
        "candidate_count": 0,
        "real_jixia_dependency_graph_status": "NOT_SEARCHED",
        "candidates": [],
    }
    candidate_out = Path(args.candidate_report)
    candidate_out.parent.mkdir(parents=True, exist_ok=True)
    candidate_out.write_text(json.dumps(candidate_report, ensure_ascii=False, indent=2))

    print(json.dumps({
        "official_report": str(official_out),
        "official_jsonl_has_structured_refs": official_report["official_jsonl_has_structured_refs"],
        "candidate_report": str(candidate_out),
        "real_jixia_dependency_graph_status": candidate_report["real_jixia_dependency_graph_status"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

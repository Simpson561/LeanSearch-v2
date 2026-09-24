"""Load the pinned MiniF2F Lean 4 snapshot without exposing reference proofs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .schema import MiniF2FProblem


DATASET_REVISION = (
    "cat-searcher/70a1249ce240667f6bcdd1ccd62f847f0e065d57"
    "+yangky11/5746b7d6c47855ce1294bed87329618ff7f1bc31-composite-v3"
)
PINNED_SOURCE_SHA256 = {
    "valid": "c8ef00af217c29058c7eabdac9aa0e8234a44fdc91cd36758c055de670a7e9bb",
    "test": "d961709d5e48efd6d55089c15cc49dee641509622420749c690424e6d6883f35",
}
PINNED_SOURCE_NAMES = {
    "valid": "valid.jsonl",
    "test": "test.jsonl",
}
PINNED_SPLIT_COUNT = 244
_COLUMN_ALIASES = {
    "id": ("id",),
    "split": ("split",),
    "formal_statement": ("formal_statement",),
    "header": ("header",),
    # The proof-free composite and cat-searcher snapshots use the
    # ``informal_*`` names; the earlier brando parquet snapshot used ``nl_*``.
    # Normalize both at the loader boundary so the prompt-facing schema
    # remains stable.
    "nl_statement": ("nl_statement", "informal_stmt"),
    "nl_proof": ("nl_proof", "informal_proof"),
}
PINNED_COLUMNS = tuple(_COLUMN_ALIASES)
SAFE_COLUMNS = PINNED_COLUMNS[:-1]
VALIDATION_SUBSET_SIZES = (5, 20, 50)


def _normalize_split(split: str) -> str:
    if split in {"valid", "validation"}:
        return "valid"
    if split == "test":
        return "test"
    raise ValueError("split must be one of: valid, validation, test")


def _source_split_names(split: str) -> tuple[str, ...]:
    return ("validation", "valid") if split == "valid" else ("test",)


def _discover_split_files(root: Path, split: str) -> list[Path]:
    if root.is_file():
        if root.suffix.lower() not in {".jsonl", ".parquet"}:
            raise ValueError(f"unsupported MiniF2F data file: {root}")
        return [root]
    if not root.exists():
        raise FileNotFoundError(f"MiniF2F root does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"MiniF2F root is not a directory: {root}")

    search_dirs = (root / "data", root)
    for source_name in _source_split_names(split):
        for suffix in ("parquet", "jsonl"):
            matches: set[Path] = set()
            for directory in search_dirs:
                if directory.is_dir():
                    matches.update(directory.glob(f"{source_name}-*.{suffix}"))
                    direct = directory / f"{source_name}.{suffix}"
                    if direct.is_file():
                        matches.add(direct)
            if matches:
                return sorted(matches, key=lambda path: path.as_posix())
    source_names = ", ".join(_source_split_names(split))
    raise FileNotFoundError(
        f"no MiniF2F {split} data files found below {root} "
        f"(expected {source_names} parquet or JSONL files)"
    )


def _resolved_columns(columns: Iterable[str]) -> dict[str, str]:
    available = set(columns)
    return {
        canonical: next(alias for alias in aliases if alias in available)
        for canonical, aliases in _COLUMN_ALIASES.items()
        if any(alias in available for alias in aliases)
    }


def _missing_columns(columns: Iterable[str]) -> list[str]:
    resolved = _resolved_columns(columns)
    return sorted(set(PINNED_COLUMNS) - set(resolved))


def _normalize_json_row(
    value: Mapping[str, Any], location: str
) -> dict[str, Any]:
    missing = _missing_columns(value)
    if missing:
        raise ValueError(
            f"MiniF2F row in {location} is missing columns: " + ", ".join(missing)
        )

    normalized: dict[str, Any] = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        present = [alias for alias in aliases if alias in value]
        selected = present[0]
        if any(value[alias] != value[selected] for alias in present[1:]):
            raise ValueError(
                f"MiniF2F row in {location} has conflicting aliases for "
                f"{canonical!r}: " + ", ".join(present)
            )
        # The proof is schema-checked but deliberately never copied into the
        # normalized row returned to callers.
        if canonical in SAFE_COLUMNS:
            normalized[canonical] = value[selected]
    return normalized


def _read_jsonl(paths: list[Path]) -> Iterable[tuple[dict[str, Any], str]]:
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"invalid JSON in {path} line {line_number}: {exc.msg}"
                    ) from exc
                if not isinstance(value, dict):
                    raise ValueError(
                        f"MiniF2F row in {path} line {line_number} must be an object"
                    )
                location = f"{path}:{line_number}"
                yield (_normalize_json_row(value, location), location)


def _read_parquet(paths: list[Path]) -> Iterable[tuple[dict[str, Any], str]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "reading the pinned MiniF2F parquet snapshot requires pyarrow"
        ) from exc

    for path in paths:
        parquet_file = parquet.ParquetFile(path)
        resolved = _resolved_columns(parquet_file.schema.names)
        missing = sorted(set(PINNED_COLUMNS) - set(resolved))
        if missing:
            raise ValueError(
                f"MiniF2F parquet file {path} is missing columns: " + ", ".join(missing)
            )
        # Never materialize either spelling of the private proof column.
        safe_source_columns = [resolved[name] for name in SAFE_COLUMNS]
        rows = parquet_file.read(columns=safe_source_columns).to_pylist()
        for row_number, row in enumerate(rows):
            normalized = {
                canonical: row[resolved[canonical]] for canonical in SAFE_COLUMNS
            }
            yield (normalized, f"{path}:row {row_number}")


def _read_rows(paths: list[Path]) -> Iterable[tuple[dict[str, Any], str]]:
    suffixes = {path.suffix.lower() for path in paths}
    if suffixes == {".jsonl"}:
        return _read_jsonl(paths)
    if suffixes == {".parquet"}:
        return _read_parquet(paths)
    raise ValueError("MiniF2F split files must use one consistent format")


def _required_string(row: Mapping[str, Any], name: str, location: str) -> str:
    value = row[name]
    if type(value) is not str:
        raise ValueError(
            f"MiniF2F column {name!r} at {location} must be a string, "
            f"got {type(value).__name__}"
        )
    if name in {"id", "split", "formal_statement"} and not value:
        raise ValueError(f"MiniF2F column {name!r} at {location} must not be empty")
    return value


def load_minif2f(root: str | Path, split: str) -> list[MiniF2FProblem]:
    """Load one split in source order and normalize ``validation`` to ``valid``.

    IDs are required to be unique within the selected split. The same ID may
    legitimately occur once in each split, so no cross-split registry is used.
    """

    normalized_split = _normalize_split(split)
    paths = _discover_split_files(Path(root), normalized_split)
    problems: list[MiniF2FProblem] = []
    seen_ids: dict[str, int] = {}

    for source_index, (row, location) in enumerate(_read_rows(paths)):
        problem_id = _required_string(row, "id", location)
        row_split_raw = _required_string(row, "split", location)
        try:
            row_split = _normalize_split(row_split_raw)
        except ValueError as exc:
            raise ValueError(
                f"MiniF2F row {source_index} at {location} has invalid split {row_split_raw!r}"
            ) from exc
        if row_split != normalized_split:
            raise ValueError(
                f"MiniF2F row {source_index} at {location} belongs to {row_split!r}, "
                f"not requested split {normalized_split!r}"
            )
        if problem_id in seen_ids:
            raise ValueError(
                f"duplicate MiniF2F id {problem_id!r} in split {normalized_split!r} "
                f"at rows {seen_ids[problem_id]} and {source_index}"
            )
        seen_ids[problem_id] = source_index
        problems.append(
            MiniF2FProblem(
                problem_id=problem_id,
                split=normalized_split,
                formal_statement=_required_string(row, "formal_statement", location),
                header=_required_string(row, "header", location),
                informal_statement=_required_string(row, "nl_statement", location),
                source_index=source_index,
            )
        )
    if not problems:
        raise ValueError(f"MiniF2F split {normalized_split!r} is empty")
    return problems


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonl_nonempty_line_count(path: Path) -> int:
    """Count JSONL records without decoding or parsing any row content."""

    count = 0
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def _relative_source_path(path: Path, root: Path) -> str:
    if root.is_file():
        return root.name
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _split_manifest(root: Path, split: str) -> dict[str, Any]:
    problems = load_minif2f(root, split)
    paths = _discover_split_files(root, split)
    ids = [problem.problem_id for problem in problems]
    return {
        "count": len(problems),
        "problem_ids": ids,
        "problem_ids_sha256": _canonical_sha256(ids),
        "split_sha256": _canonical_sha256([problem.to_dict() for problem in problems]),
        "source_files": [
            {
                "path": _relative_source_path(path, root),
                "size_bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
            }
            for path in paths
        ],
    }


def split_source_attestation(root: str | Path, split: str) -> dict[str, Any]:
    """Identify split files without materializing any benchmark rows.

    This is the only test-split operation permitted before the protocol is
    frozen.  File bytes may be streamed into SHA-256 and parquet footer
    metadata may be inspected, but no columns (especially ``nl_proof``) are
    read.  Keeping this separate from :func:`load_minif2f` makes the freeze
    boundary straightforward to audit and unit test.
    """

    normalized_split = _normalize_split(split)
    dataset_root = Path(root)
    paths = _discover_split_files(dataset_root, normalized_split)
    source_files: list[dict[str, Any]] = []
    for path in paths:
        row_count: int | None = None
        row_count_method: str | None = None
        if path.suffix.lower() == ".parquet":
            try:
                import pyarrow.parquet as parquet
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError(
                    "attesting the pinned MiniF2F parquet snapshot requires pyarrow"
                ) from exc
            # ParquetFile reads the footer only; it does not materialize rows.
            row_count = int(parquet.ParquetFile(path).metadata.num_rows)
            row_count_method = "parquet_footer"
        elif path.suffix.lower() == ".jsonl":
            # A line count streams raw bytes only.  In particular it neither
            # decodes JSON nor exposes the test split's informal proof field.
            row_count = _jsonl_nonempty_line_count(path)
            row_count_method = "jsonl_nonempty_line_count"
        source_files.append(
            {
                "path": _relative_source_path(path, dataset_root),
                "size_bytes": path.stat().st_size,
                "sha256": _file_sha256(path),
                "row_count_from_metadata": row_count,
                "row_count_method": row_count_method,
            }
        )
    return {
        "split": normalized_split,
        "rows_materialized": False,
        "source_files": source_files,
    }


def validation_manifest(root: str | Path) -> dict[str, Any]:
    """Return validation identities plus a non-row-reading test attestation.

    Unlike :func:`dataset_manifest`, this function never calls
    :func:`load_minif2f` for the test split.  Staged validation, audits, and
    freezing must use this API so test examples cannot accidentally become
    prompt- or tuning-visible before the frozen-config gate.
    """

    dataset_root = Path(root)
    valid = _split_manifest(dataset_root, "valid")
    valid_ids = valid["problem_ids"]
    subsets: dict[str, dict[str, Any]] = {}
    for size in VALIDATION_SUBSET_SIZES:
        ids = valid_ids[:size]
        subsets[str(size)] = {
            "count": len(ids),
            "problem_ids": ids,
            "problem_ids_sha256": _canonical_sha256(ids),
        }
    subsets["full"] = {
        "count": len(valid_ids),
        "problem_ids": valid_ids,
        "problem_ids_sha256": _canonical_sha256(valid_ids),
    }
    test_attestation = split_source_attestation(dataset_root, "test")
    valid_attested = (
        valid["count"] == PINNED_SPLIT_COUNT
        and len(valid["source_files"]) == 1
        and Path(valid["source_files"][0]["path"]).name
        == PINNED_SOURCE_NAMES["valid"]
        and valid["source_files"][0]["sha256"] == PINNED_SOURCE_SHA256["valid"]
    )
    test_files = test_attestation["source_files"]
    test_attested = (
        len(test_files) == 1
        and Path(test_files[0]["path"]).name == PINNED_SOURCE_NAMES["test"]
        and test_files[0]["sha256"] == PINNED_SOURCE_SHA256["test"]
        and test_files[0]["row_count_from_metadata"] == PINNED_SPLIT_COUNT
    )
    revision_attested = valid_attested and test_attested
    return {
        "schema_version": 1,
        "dataset_revision": DATASET_REVISION if revision_attested else None,
        "expected_dataset_revision": DATASET_REVISION,
        "revision_attested": revision_attested,
        "pinned_source_sha256": dict(PINNED_SOURCE_SHA256),
        "splits": {
            "valid": valid,
            "test_source_attestation": test_attestation,
        },
        "validation_subsets": subsets,
        "test_rows_materialized": False,
    }


def dataset_manifest(root: str | Path) -> dict[str, Any]:
    """Return reproducible split identities and fixed validation prefixes."""

    dataset_root = Path(root)
    splits = {
        "valid": _split_manifest(dataset_root, "valid"),
        "test": _split_manifest(dataset_root, "test"),
    }
    valid_ids = splits["valid"]["problem_ids"]
    subsets: dict[str, dict[str, Any]] = {}
    for size in VALIDATION_SUBSET_SIZES:
        ids = valid_ids[:size]
        subsets[str(size)] = {
            "count": len(ids),
            "problem_ids": ids,
            "problem_ids_sha256": _canonical_sha256(ids),
        }
    subsets["full"] = {
        "count": len(valid_ids),
        "problem_ids": valid_ids,
        "problem_ids_sha256": _canonical_sha256(valid_ids),
    }
    revision_attested = all(
        splits[split]["count"] == PINNED_SPLIT_COUNT
        and len(splits[split]["source_files"]) == 1
        and Path(splits[split]["source_files"][0]["path"]).name
        == PINNED_SOURCE_NAMES[split]
        and splits[split]["source_files"][0]["sha256"]
        == PINNED_SOURCE_SHA256[split]
        for split in ("valid", "test")
    )
    return {
        "schema_version": 1,
        "dataset_revision": DATASET_REVISION if revision_attested else None,
        "expected_dataset_revision": DATASET_REVISION,
        "revision_attested": revision_attested,
        "pinned_source_sha256": dict(PINNED_SOURCE_SHA256),
        "splits": splits,
        "validation_subsets": subsets,
    }

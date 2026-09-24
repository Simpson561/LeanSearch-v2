#!/usr/bin/env python3
"""Build a proof-free MiniF2F dataset from cat-searcher and Yang sources.

The cat-searcher snapshot supplies row order, stable IDs, and informal
statements.  The Yang Lean 4 repository supplies statements that parse as
Lean 4.  Reference proofs from neither source are copied to the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
from collections.abc import Iterable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any


EXPECTED_SPLIT_COUNT = 244
SPLIT_DIRECTORIES = {"valid": "Valid", "test": "Test"}
KNOWN_ID_ALIASES = {
    "valid": {"imo_2006_p6": "imo_2006_p3"},
    "test": {
        "numbertheory_notequiv2i2jasqbsqdiv8": "numbertheory_notEquiv2i2jasqbsqdiv8"
    },
}
LEAN428_COMPAT_IMPORTS = (
    "Mathlib.Analysis.SpecialFunctions.Log.Base",
    "Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic",
    "Mathlib.Analysis.SpecialFunctions.Pow.Real",
    "Mathlib.NumberTheory.Real.Irrational",
)
LEAN428_IMPORT_REPLACEMENTS = {
    "Mathlib.Algebra.BigOperators.Basic": "Mathlib.Algebra.BigOperators.Fin",
    "Mathlib.Data.Nat.Digits": "Mathlib.Data.Nat.Digits.Defs",
}
_THEOREM_START = re.compile(r"(?m)^theorem\s+([^\s(:]+)")
_SORRY_END = re.compile(r":=\s*by\s+sorry\s*\Z", re.DOTALL)
_IMPORT_LINE = re.compile(r"^\s*import\s+(\S+)\s*$")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _discover_cat_file(root: Path, split: str) -> Path:
    candidates = (root / f"{split}.jsonl", root / "data" / f"{split}.jsonl")
    matches = [path for path in candidates if path.is_file()]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one cat-searcher {split}.jsonl below {root}"
        )
    return matches[0]


def _read_cat_rows(path: Path, split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {path.name} line {line_number}: {exc.msg}"
                ) from exc
            if not isinstance(row, dict):
                raise ValueError(f"row {line_number} in {path.name} must be an object")
            missing = {"id", "split", "header", "informal_stmt"} - set(row)
            if missing:
                raise ValueError(
                    f"row {line_number} in {path.name} is missing: "
                    + ", ".join(sorted(missing))
                )
            row_split = "valid" if row["split"] == "validation" else row["split"]
            if row_split != split:
                raise ValueError(
                    f"row {line_number} in {path.name} has split {row_split!r}, "
                    f"expected {split!r}"
                )
            if not isinstance(row["id"], str) or not row["id"]:
                raise ValueError(f"row {line_number} in {path.name} has an invalid id")
            if not isinstance(row["informal_stmt"], str):
                raise ValueError(
                    f"row {line_number} in {path.name} has a non-string informal_stmt"
                )
            if not isinstance(row["header"], str) or not row["header"].strip():
                raise ValueError(
                    f"row {line_number} in {path.name} has an invalid header"
                )
            rows.append(row)
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"cat-searcher {split} contains duplicate IDs")
    return rows


def _git_revision(root: Path) -> str | None:
    if not (root / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    revision = result.stdout.strip()
    return revision if result.returncode == 0 and revision else None


def _huggingface_revision(root: Path) -> str | None:
    metadata_dir = root / ".cache" / "huggingface" / "download"
    revisions: set[str] = set()
    for split in ("valid", "test"):
        metadata = metadata_dir / f"{split}.jsonl.metadata"
        if metadata.is_file():
            first_line = metadata.read_text(encoding="utf-8").splitlines()[0].strip()
            if first_line:
                revisions.add(first_line)
    return next(iter(revisions)) if len(revisions) == 1 else None


@dataclass(frozen=True)
class YangRecord:
    source_path: str
    source_sha256: str
    text: str


class YangSource(AbstractContextManager["YangSource"]):
    """Read Yang Lean files from either a repository directory or tar archive."""

    def __init__(self, source: Path):
        self.source = source
        self._tar: tarfile.TarFile | None = None
        self._records: dict[str, dict[str, YangRecord]] = {"valid": {}, "test": {}}
        self.revision: str | None = None
        self.source_sha256: str | None = None

    def __enter__(self) -> "YangSource":
        if self.source.is_dir():
            self.revision = _git_revision(self.source)
            self._load_directory()
        elif self.source.is_file() and tarfile.is_tarfile(self.source):
            self.source_sha256 = _sha256_file(self.source)
            self._tar = tarfile.open(self.source, mode="r:*")
            self._load_tar()
        else:
            raise ValueError(
                f"Yang source must be a repository directory or tar archive: {self.source}"
            )
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._tar is not None:
            self._tar.close()

    @property
    def records(self) -> dict[str, dict[str, YangRecord]]:
        return self._records

    def _add(self, split: str, source_path: str, data: bytes) -> None:
        stem = PurePosixPath(source_path).stem
        if stem in self._records[split]:
            raise ValueError(f"duplicate Yang source for {split}/{stem}")
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Yang source is not UTF-8: {source_path}") from exc
        self._records[split][stem] = YangRecord(
            source_path=source_path,
            source_sha256=_sha256_bytes(data),
            text=text,
        )

    @staticmethod
    def _split_from_path(path: PurePosixPath) -> str | None:
        parts = path.parts
        for split, directory in SPLIT_DIRECTORIES.items():
            if len(parts) >= 3 and parts[-3:-1] == ("MiniF2F", directory):
                return split
        return None

    def _load_directory(self) -> None:
        matches = list(self.source.glob("MiniF2F/Valid/*.lean")) + list(
            self.source.glob("MiniF2F/Test/*.lean")
        )
        if not matches and self.source.name == "MiniF2F":
            matches = list(self.source.glob("Valid/*.lean")) + list(
                self.source.glob("Test/*.lean")
            )
        if not matches:
            matches = list(self.source.glob("*/MiniF2F/Valid/*.lean")) + list(
                self.source.glob("*/MiniF2F/Test/*.lean")
            )
        for path in sorted(matches):
            parts = path.parts
            parent = path.parent.name
            split = "valid" if parent == "Valid" else "test" if parent == "Test" else None
            if split is None:
                continue
            try:
                relative = path.relative_to(self.source).as_posix()
            except ValueError:
                relative = PurePosixPath(*parts[-3:]).as_posix()
            self._add(split, relative, path.read_bytes())

    def _load_tar(self) -> None:
        assert self._tar is not None
        for member in sorted(self._tar.getmembers(), key=lambda item: item.name):
            if not member.isfile() or not member.name.endswith(".lean"):
                continue
            split = self._split_from_path(PurePosixPath(member.name))
            if split is None:
                continue
            extracted = self._tar.extractfile(member)
            if extracted is None:
                raise ValueError(f"could not read Yang tar member: {member.name}")
            self._add(split, member.name, extracted.read())


def _split_yang_source(text: str, expected_name: str, output_name: str) -> tuple[str, str]:
    matches = list(_THEOREM_START.finditer(text))
    if len(matches) != 1:
        raise ValueError(
            f"Yang source for {expected_name} must contain exactly one theorem"
        )
    match = matches[0]
    actual_name = match.group(1)
    if actual_name != expected_name:
        raise ValueError(
            f"Yang declaration name {actual_name!r} does not match source {expected_name!r}"
        )
    header = text[: match.start()].rstrip()
    formal_statement = text[match.start() :].strip()
    if not _SORRY_END.search(formal_statement):
        raise ValueError(f"Yang theorem {expected_name} does not end in ':= by sorry'")
    formal_statement = _SORRY_END.sub(":= sorry", formal_statement)
    formal_statement = re.sub(
        rf"\Atheorem\s+{re.escape(actual_name)}(?=[\s(:])",
        f"theorem {output_name}",
        formal_statement,
        count=1,
    )
    output_match = _THEOREM_START.match(formal_statement)
    if output_match is None or output_match.group(1) != output_name:
        raise ValueError(f"failed to rewrite Yang theorem name for {output_name}")
    return (header + "\n", formal_statement + "\n")


def _add_lean428_compat_imports(
    header: str,
) -> tuple[str, list[str], list[dict[str, str]]]:
    """Normalize stale imports and add fixed Lean 4.28 compatibility imports."""

    lines = header.splitlines()
    replacements: list[dict[str, str]] = []
    normalized_lines: list[str] = []
    for line in lines:
        match = _IMPORT_LINE.fullmatch(line)
        if match is None:
            normalized_lines.append(line)
            continue
        module = match.group(1)
        replacement = LEAN428_IMPORT_REPLACEMENTS.get(module)
        if replacement is None:
            normalized_lines.append(line)
            continue
        indentation = line[: len(line) - len(line.lstrip())]
        normalized_lines.append(f"{indentation}import {replacement}")
        replacements.append({"from": module, "to": replacement})
    lines = normalized_lines
    initial_import_end = 0
    while initial_import_end < len(lines) and _IMPORT_LINE.fullmatch(
        lines[initial_import_end]
    ):
        initial_import_end += 1
    if initial_import_end == 0:
        raise ValueError("cat-searcher header must begin with an import block")

    existing_imports = {
        match.group(1)
        for line in lines
        if (match := _IMPORT_LINE.fullmatch(line)) is not None
    }
    added = [module for module in LEAN428_COMPAT_IMPORTS if module not in existing_imports]
    runtime_lines = (
        lines[:initial_import_end]
        + [f"import {module}" for module in added]
        + lines[initial_import_end:]
    )
    return ("\n".join(runtime_lines), added, replacements)


def _aggregate_source_hash(records: Mapping[str, YangRecord]) -> str:
    digest = hashlib.sha256()
    for name, record in sorted(records.items()):
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(record.source_sha256.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("wb") as handle:
        for row in rows:
            handle.write(_json_bytes(row))
            handle.write(b"\n")


def prepare_dataset(
    cat_root: Path,
    yang_source: Path,
    output_dir: Path,
    *,
    expected_split_count: int = EXPECTED_SPLIT_COUNT,
) -> dict[str, Any]:
    """Prepare the composite dataset and return its deterministic manifest."""

    cat_root = cat_root.resolve()
    yang_source = yang_source.resolve()
    output_dir = output_dir.resolve()
    cat_files = {split: _discover_cat_file(cat_root, split) for split in SPLIT_DIRECTORIES}
    cat_rows = {
        split: _read_cat_rows(path, split) for split, path in cat_files.items()
    }
    for split, rows in cat_rows.items():
        if len(rows) != expected_split_count:
            raise ValueError(
                f"cat-searcher {split} has {len(rows)} rows; "
                f"expected exactly {expected_split_count}"
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    with YangSource(yang_source) as yang:
        output_rows: dict[str, list[dict[str, Any]]] = {"valid": [], "test": []}
        mappings: dict[str, list[dict[str, Any]]] = {"valid": [], "test": []}
        for split in SPLIT_DIRECTORIES:
            records = yang.records[split]
            if len(records) != expected_split_count:
                raise ValueError(
                    f"Yang {split} has {len(records)} sources; "
                    f"expected exactly {expected_split_count}"
                )
            used_names: set[str] = set()
            aliases = KNOWN_ID_ALIASES[split]
            for row in cat_rows[split]:
                problem_id = row["id"]
                yang_name = aliases.get(problem_id, problem_id)
                record = records.get(yang_name)
                if record is None:
                    raise ValueError(
                        f"no Yang {split} source maps to cat-searcher ID {problem_id!r}"
                    )
                header, formal_statement = _split_yang_source(
                    record.text, yang_name, problem_id
                )
                (
                    runtime_header,
                    added_compatibility_imports,
                    replaced_compatibility_imports,
                ) = (
                    _add_lean428_compat_imports(row["header"])
                )
                output_row = {
                    "id": problem_id,
                    "split": split,
                    "formal_statement": formal_statement,
                    # Retain the lightweight cat-searcher header at runtime.
                    # The Yang repository currently uses ``import Mathlib``,
                    # whose one-shot elaboration is prohibitively expensive
                    # on the benchmark filesystem.
                    "header": runtime_header,
                    "informal_stmt": row["informal_stmt"],
                    # Keep the loader-compatible schema while emitting no
                    # reference proof content.
                    "informal_proof": "",
                }
                output_rows[split].append(output_row)
                mappings[split].append(
                    {
                        "output_id": problem_id,
                        "cat_row_sha256": _sha256_bytes(_json_bytes(row)),
                        "cat_header_sha256": _sha256_bytes(
                            row["header"].encode("utf-8")
                        ),
                        "runtime_header_sha256": _sha256_bytes(
                            runtime_header.encode("utf-8")
                        ),
                        "added_compatibility_imports": added_compatibility_imports,
                        "replaced_compatibility_imports": replaced_compatibility_imports,
                        "yang_name": yang_name,
                        "yang_source_path": record.source_path,
                        "yang_source_sha256": record.source_sha256,
                        "yang_header": header,
                        "yang_header_sha256": _sha256_bytes(
                            header.encode("utf-8")
                        ),
                        "declaration_renamed": yang_name != problem_id,
                        "runtime_header_source": "cat_searcher_plus_lean428_compat",
                    }
                )
                used_names.add(yang_name)
            unused = sorted(set(records) - used_names)
            if unused:
                raise ValueError(
                    f"Yang {split} has {len(unused)} unmapped sources; first: {unused[0]}"
                )

        with tempfile.TemporaryDirectory(prefix="minif2f-compose-", dir=output_dir) as tmp:
            staging = Path(tmp)
            for split, rows in output_rows.items():
                _write_jsonl(staging / f"{split}.jsonl", rows)

            cat_revision = _git_revision(cat_root) or _huggingface_revision(cat_root)
            source_splits: dict[str, Any] = {}
            output_splits: dict[str, Any] = {}
            for split in SPLIT_DIRECTORIES:
                source_splits[split] = {
                    "cat_file": cat_files[split].name,
                    "cat_file_sha256": _sha256_file(cat_files[split]),
                    "yang_aggregate_sha256": _aggregate_source_hash(
                        yang.records[split]
                    ),
                    "row_count": len(output_rows[split]),
                }
                staged_output = staging / f"{split}.jsonl"
                output_splits[split] = {
                    "file": staged_output.name,
                    "sha256": _sha256_file(staged_output),
                    "row_count": len(output_rows[split]),
                }
            manifest: dict[str, Any] = {
                "schema_version": 1,
                "reference_proofs_emitted": False,
                "expected_split_count": expected_split_count,
                "sources": {
                    "cat_searcher": {
                        "revision": cat_revision,
                        "splits": source_splits,
                    },
                    "yangky11": {
                        "revision": yang.revision,
                        "archive_sha256": yang.source_sha256,
                    },
                },
                "known_id_aliases": KNOWN_ID_ALIASES,
                "lean428_compatibility_imports": list(LEAN428_COMPAT_IMPORTS),
                "lean428_import_replacements": dict(LEAN428_IMPORT_REPLACEMENTS),
                "mappings": mappings,
                "outputs": output_splits,
            }
            manifest_path = staging / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            for name in ("valid.jsonl", "test.jsonl", "manifest.json"):
                (staging / name).replace(output_dir / name)
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cat-root", type=Path, required=True)
    parser.add_argument("--yang-source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    manifest = prepare_dataset(
        args.cat_root,
        args.yang_source,
        args.output_dir,
        expected_split_count=EXPECTED_SPLIT_COUNT,
    )
    # Only operational metadata is printed.  In particular, test statements
    # and proof fields are never written to stdout/stderr.
    summary = {
        "manifest": str(args.output_dir / "manifest.json"),
        "valid_rows": manifest["outputs"]["valid"]["row_count"],
        "test_rows": manifest["outputs"]["test"]["row_count"],
        "reference_proofs_emitted": False,
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

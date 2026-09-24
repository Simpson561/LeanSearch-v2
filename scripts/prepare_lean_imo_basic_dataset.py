#!/usr/bin/env python3
"""Prepare the proof-free LEAN-IMO-Bench Basic subset published with LEAP."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any


PINNED_SUPERHUMAN_COMMIT = "96fa6c4cc3a9bb7450ee7b6773b659d3a030dace"
PINNED_CSV_SHA256 = "6650004fac2fc246692508a27a0fd35d3bd22c74d3a24d369210d97b70a0dfa7"
EXPECTED_SOLUTION_COUNT = 25
_SOLUTION_RE = re.compile(r"PBBasic(?P<number>[0-9]{3})_solution[.]lean$")
_THEOREM_RE = re.compile(r"(?m)^theorem[ \t]+(?P<name>PBBasic[0-9]{3})\b")
_TERMINAL_SORRY_RE = re.compile(r":=[ \t]*by[ \t]+sorry[ \t\r\n]*$")
_DECLARATION_RE = re.compile(
    r"^(?:(?:private|protected|noncomputable)[ \t]+)*"
    r"(?P<kind>def|structure|inductive|abbrev|class|theorem|lemma)"
    r"[ \t]+(?P<name>[A-Za-z_][A-Za-z0-9_'.]*)\b"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _git_commit(root: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        handle.write(value)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _solution_identity(path: Path, upstream_root: Path) -> dict[str, Any]:
    match = _SOLUTION_RE.fullmatch(path.name)
    if match is None:
        raise ValueError(f"unexpected solution filename: {path.name}")
    return {
        "problem_id": f"PBBasic{match.group('number')}",
        "path": path.relative_to(upstream_root).as_posix(),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
        "line_count": len(path.read_text(encoding="utf-8").splitlines()),
    }


def _declaration_blocks(source: str) -> tuple[str, list[dict[str, Any]]]:
    lines = source.replace("\r\n", "\n").splitlines(keepends=True)
    starts: list[tuple[int, re.Match[str]]] = []
    for index, line in enumerate(lines):
        match = _DECLARATION_RE.match(line)
        if match is None:
            continue
        start = index
        if index > 0 and lines[index - 1].strip() == "noncomputable":
            start -= 1
        starts.append((start, match))
    if not starts:
        raise ValueError("solution source has no declarations")
    blocks = []
    for position, (start, match) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(lines)
        blocks.append(
            {
                "name": match.group("name"),
                "kind": match.group("kind"),
                "start_line": start + 1,
                "text": "".join(lines[start:end]).rstrip() + "\n",
            }
        )
    return "".join(lines[: starts[0][0]]), blocks


def _mentions(text: str, declaration_name: str) -> bool:
    full = re.compile(rf"(?<![A-Za-z0-9_']){re.escape(declaration_name)}(?![A-Za-z0-9_'])")
    if full.search(text):
        return True
    if "." in declaration_name:
        suffix = declaration_name.rsplit(".", 1)[1]
        return re.search(rf"[.]{re.escape(suffix)}(?![A-Za-z0-9_'])", text) is not None
    return False


def _statement_scaffolding(solution_path: Path, formal_statement: str, final_name: str) -> tuple[str, list[dict[str, Any]]]:
    preamble, blocks = _declaration_blocks(solution_path.read_text(encoding="utf-8"))
    candidates = {
        block["name"]: block
        for block in blocks
        if block["name"] != final_name and block["kind"] not in {"theorem", "lemma"}
    }
    selected: set[str] = set()
    frontier = formal_statement
    while True:
        added = [
            name for name in candidates
            if name not in selected and _mentions(frontier, name)
        ]
        if not added:
            break
        selected.update(added)
        frontier += "\n" + "\n".join(candidates[name]["text"] for name in added)
    ordered = [block for block in blocks if block["name"] in selected]
    preamble_lines = [
        line.rstrip()
        for line in preamble.splitlines()
        if line.strip() and not line.startswith("import ")
    ]
    header_parts = ["import Mathlib", *preamble_lines]
    if ordered:
        header_parts.extend(block["text"].rstrip() for block in ordered)
    return "\n".join(header_parts).rstrip(), ordered


def _proof_free_row(
    source: dict[str, str],
    expected_name: str,
    index: int,
    solution_path: Path,
) -> dict[str, Any]:
    lean_statement = source["Lean Statement"].replace("\r\n", "\n")
    theorem_matches = list(_THEOREM_RE.finditer(lean_statement))
    if len(theorem_matches) != 1 or theorem_matches[0].group("name") != expected_name:
        raise ValueError(f"{source['Problem ID']} has an unexpected Lean theorem declaration")
    theorem_start = theorem_matches[0].start()
    preamble = lean_statement[:theorem_start]
    import_lines = [line.rstrip() for line in preamble.splitlines() if line.startswith("import ")]
    if import_lines != ["import Mathlib"]:
        raise ValueError(f"{source['Problem ID']} must use the pinned 'import Mathlib' header")
    formal_statement = lean_statement[theorem_start:].strip() + "\n"
    if not _TERMINAL_SORRY_RE.search(formal_statement):
        raise ValueError(f"{source['Problem ID']} theorem does not end in ':= by sorry'")
    formal_statement = _TERMINAL_SORRY_RE.sub(":= sorry\n", formal_statement)
    if "sorry" not in formal_statement or formal_statement.count("sorry") != 1:
        raise ValueError(f"{source['Problem ID']} has an unexpected sorry count")
    header, scaffolding = _statement_scaffolding(solution_path, formal_statement, expected_name)
    return {
        "id": expected_name,
        "split": "test",
        "formal_statement": formal_statement,
        "header": header,
        "informal_stmt": source["Problem"].strip(),
        "category": source["Category"].strip(),
        "level": source["Level"].strip(),
        "source": source["Source"].strip(),
        "source_index": index,
        "upstream_problem_id": source["Problem ID"],
        "statement_scaffolding": [
            {
                "name": block["name"],
                "kind": block["kind"],
                "source_start_line": block["start_line"],
                "sha256": hashlib.sha256(block["text"].encode()).hexdigest(),
            }
            for block in scaffolding
        ],
    }


def prepare(upstream_root: Path, output_root: Path) -> dict[str, Any]:
    commit = _git_commit(upstream_root)
    if commit != PINNED_SUPERHUMAN_COMMIT:
        raise ValueError(f"superhuman commit {commit} != pinned {PINNED_SUPERHUMAN_COMMIT}")
    csv_path = upstream_root / "imobench" / "lean_proof_bench.csv"
    if _sha256(csv_path) != PINNED_CSV_SHA256:
        raise ValueError("lean_proof_bench.csv differs from the pinned source")
    solution_root = upstream_root / "leap" / "solutions" / "LEAN-IMO-Bench" / "Basic"
    identities = [
        _solution_identity(path, upstream_root)
        for path in sorted(solution_root.glob("*.lean"))
    ]
    if len(identities) != EXPECTED_SOLUTION_COUNT:
        raise ValueError(
            f"expected {EXPECTED_SOLUTION_COUNT} published Basic solutions, found {len(identities)}"
        )
    expected_names = [identity["problem_id"] for identity in identities]
    if len(expected_names) != len(set(expected_names)):
        raise ValueError("duplicate Basic solution problem ID")

    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        source_rows = list(csv.DictReader(handle))
    by_id = {row["Problem ID"]: row for row in source_rows}
    rows = []
    for index, name in enumerate(expected_names):
        upstream_id = f"PB-Basic-{name[-3:]}"
        if upstream_id not in by_id:
            raise ValueError(f"CSV lacks {upstream_id}")
        solution_path = solution_root / f"{name}_solution.lean"
        rows.append(_proof_free_row(by_id[upstream_id], name, index, solution_path))

    test_path = output_root / "test.jsonl"
    _atomic_jsonl(test_path, rows)
    preflight_path = output_root / "raw_csv_statements_preflight.lean"
    _atomic_text(
        preflight_path,
        "import Mathlib\n\n" + "\n".join(row["formal_statement"] for row in rows),
    )
    prepared_preflight_path = output_root / "prepared_statements_preflight.lean"
    prepared_sections = []
    for row in rows:
        header_body = "\n".join(
            line for line in row["header"].splitlines() if not line.startswith("import ")
        ).strip()
        pieces = [f"namespace Preflight.{row['id']}"]
        if header_body:
            pieces.append(header_body)
        unnamed_sections = sum(
            line.strip() in {"section", "noncomputable section"}
            for line in header_body.splitlines()
        )
        pieces.extend(
            [
                row["formal_statement"].rstrip(),
                *("end" for _ in range(unnamed_sections)),
                f"end Preflight.{row['id']}",
            ]
        )
        prepared_sections.append("\n\n".join(pieces))
    _atomic_text(
        prepared_preflight_path,
        "import Mathlib\n\n" + "\n\n".join(prepared_sections) + "\n",
    )
    manifest = {
        "schema_version": 1,
        "status": "PINNED_PROOF_FREE_DATASET",
        "dataset": "google-deepmind/superhuman LEAN-IMO-Bench published Basic solutions subset",
        "upstream_commit": commit,
        "upstream_csv": {
            "path": "imobench/lean_proof_bench.csv",
            "sha256": PINNED_CSV_SHA256,
            "total_rows": len(source_rows),
        },
        "inclusion_rule": (
            "exact PBBasicNNN_solution.lean filenames published in "
            "leap/solutions/LEAN-IMO-Bench/Basic at the pinned commit"
        ),
        "problem_count": len(rows),
        "problem_ids": expected_names,
        "problem_ids_sha256": _canonical_sha256(expected_names),
        "reference_solution_identities": identities,
        "reference_solution_proofs_in_test_jsonl": False,
        "statement_scaffolding_extracted_from_solution_source": True,
        "csv_solution_column_in_test_jsonl": False,
        "test_jsonl": {
            "path": "test.jsonl",
            "sha256": _sha256(test_path),
            "row_count": len(rows),
        },
        "raw_csv_statements_preflight": {
            "path": "raw_csv_statements_preflight.lean",
            "sha256": _sha256(preflight_path),
            "contains_only_import_statement_and_sorry_placeholders": True,
        },
        "prepared_statements_preflight": {
            "path": "prepared_statements_preflight.lean",
            "sha256": _sha256(prepared_preflight_path),
            "contains_statement_scaffolding_and_sorry_placeholders": True,
        },
        "levels": {level: sum(row["level"] == level for row in rows) for level in sorted({row["level"] for row in rows})},
        "categories": {
            category: sum(row["category"] == category for row in rows)
            for category in sorted({row["category"] for row in rows})
        },
    }
    _atomic_json(output_root / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    manifest = prepare(args.upstream_root.resolve(), args.output_root.resolve())
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

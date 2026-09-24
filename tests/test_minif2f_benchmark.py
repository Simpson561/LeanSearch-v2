from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from leansearchv2.minif2f_eval.benchmark import (
    dataset_manifest,
    load_minif2f,
    split_source_attestation,
    validation_manifest,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PINNED_DATASET = (
    REPO_ROOT / "data" / "minif2f" / "yangky11-5746-cat-informal-lean4"
)


def _row(problem_id: str, split: str, index: int) -> dict[str, str]:
    return {
        "id": problem_id,
        "split": split,
        "formal_statement": f"theorem p{index} : True := sorry\n",
        "header": "import Mathlib\n\n",
        "nl_statement": f"Problem {index}",
        "nl_proof": f"private proof {index}",
    }


def _cat_row(problem_id: str, split: str, index: int) -> dict[str, str]:
    row = _row(problem_id, split, index)
    row["informal_stmt"] = row.pop("nl_statement")
    row["informal_proof"] = row.pop("nl_proof")
    return row


def _write_jsonl(root: Path, source_split: str, rows: list[dict[str, str]]) -> Path:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{source_split}-00000-of-00001.jsonl"
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _id_hash(problem_ids: list[str]) -> str:
    payload = json.dumps(
        problem_ids,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class MiniF2FJsonlLoaderTests(unittest.TestCase):
    def test_task2_loader_interfaces_are_exported_from_the_package(self) -> None:
        from leansearchv2 import minif2f_eval

        self.assertIs(minif2f_eval.load_minif2f, load_minif2f)
        self.assertIs(minif2f_eval.dataset_manifest, dataset_manifest)

    def test_validation_is_normalized_and_source_order_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [_row("z_last", "validation", 0), _row("a_first", "validation", 1)]
            original_statement = rows[0]["formal_statement"]
            _write_jsonl(root, "validation", rows)

            from_validation = load_minif2f(root, "validation")
            from_valid = load_minif2f(root, "valid")

        self.assertEqual(from_validation, from_valid)
        self.assertEqual([problem.problem_id for problem in from_valid], ["z_last", "a_first"])
        self.assertEqual([problem.source_index for problem in from_valid], [0, 1])
        self.assertEqual([problem.split for problem in from_valid], ["valid", "valid"])
        self.assertEqual(from_valid[0].formal_statement, original_statement)
        self.assertEqual(from_valid[0].header, "import Mathlib\n\n")
        self.assertEqual(from_valid[0].informal_statement, "Problem 0")
        self.assertNotIn("nl_proof", from_valid[0].to_dict())
        self.assertNotIn("private proof", repr(from_valid))

    def test_duplicate_ids_are_rejected_within_each_split_but_not_globally(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            duplicate_root = Path(tmp) / "duplicate"
            _write_jsonl(
                duplicate_root,
                "validation",
                [_row("same", "validation", 0), _row("same", "validation", 1)],
            )
            with self.assertRaisesRegex(ValueError, "duplicate.*same.*valid"):
                load_minif2f(duplicate_root, "valid")

            cross_split_root = Path(tmp) / "cross_split"
            _write_jsonl(cross_split_root, "validation", [_row("same", "validation", 0)])
            _write_jsonl(cross_split_root, "test", [_row("same", "test", 0)])

            manifest = dataset_manifest(cross_split_root)

        self.assertEqual(manifest["splits"]["valid"]["problem_ids"], ["same"])
        self.assertEqual(manifest["splits"]["test"]["problem_ids"], ["same"])

    def test_wrong_split_missing_columns_and_unknown_split_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_jsonl(root, "validation", [_row("wrong", "test", 0)])
            with self.assertRaisesRegex(ValueError, "row 0.*test.*valid"):
                load_minif2f(root, "valid")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = _row("missing", "validation", 0)
            del row["header"]
            _write_jsonl(root, "validation", [row])
            with self.assertRaisesRegex(ValueError, "missing.*header"):
                load_minif2f(root, "valid")

        with self.assertRaisesRegex(ValueError, "split.*valid.*test"):
            load_minif2f(Path("unused"), "train")

    def test_jsonl_requires_the_pinned_schema_but_never_returns_nl_proof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = _row("missing-private-field", "validation", 0)
            del row["nl_proof"]
            _write_jsonl(root, "validation", [row])

            with self.assertRaisesRegex(ValueError, "missing.*nl_proof"):
                load_minif2f(root, "valid")

    def test_cat_searcher_aliases_are_normalized_without_exposing_proof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = _cat_row("cat_aliases", "valid", 7)
            _write_jsonl(root, "valid", [row])

            problems = load_minif2f(root, "valid")

        self.assertEqual(len(problems), 1)
        self.assertEqual(problems[0].informal_statement, "Problem 7")
        self.assertNotIn("informal_proof", problems[0].to_dict())
        self.assertNotIn("private proof", repr(problems))

    def test_conflicting_canonical_and_cat_aliases_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = _row("conflicting", "valid", 0)
            row["informal_stmt"] = "different statement"
            _write_jsonl(root, "valid", [row])

            with self.assertRaisesRegex(ValueError, "conflicting aliases.*nl_statement"):
                load_minif2f(root, "valid")

    def test_jsonl_source_attestation_counts_lines_without_parsing_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            data_dir.mkdir(parents=True)
            (data_dir / "test.jsonl").write_bytes(
                b"not JSON and must not be parsed\n\nprivate test content\n"
            )

            attestation = split_source_attestation(root, "test")

        self.assertFalse(attestation["rows_materialized"])
        source = attestation["source_files"][0]
        self.assertEqual(source["row_count_from_metadata"], 2)
        self.assertEqual(source["row_count_method"], "jsonl_nonempty_line_count")

    def test_manifest_hashes_safe_rows_and_records_deterministic_prefix_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            valid_rows = [_row(f"valid_{index:03d}", "validation", index) for index in range(55)]
            test_rows = [_row(f"test_{index:03d}", "test", index) for index in range(3)]
            _write_jsonl(root, "validation", valid_rows)
            _write_jsonl(root, "test", test_rows)

            first = dataset_manifest(root)
            second = dataset_manifest(root)

            reversed_keys = [{key: row[key] for key in reversed(row)} for row in valid_rows]
            _write_jsonl(root, "validation", reversed_keys)
            reordered_mapping_manifest = dataset_manifest(root)

        self.assertEqual(first, second)
        self.assertEqual(
            first["splits"]["valid"]["split_sha256"],
            reordered_mapping_manifest["splits"]["valid"]["split_sha256"],
        )
        self.assertIsNone(first["dataset_revision"])
        self.assertFalse(first["revision_attested"])
        self.assertEqual(
            first["expected_dataset_revision"],
            "cat-searcher/70a1249ce240667f6bcdd1ccd62f847f0e065d57"
            "+yangky11/5746b7d6c47855ce1294bed87329618ff7f1bc31-composite-v3",
        )
        self.assertEqual(first["splits"]["valid"]["count"], 55)
        self.assertEqual(first["splits"]["test"]["count"], 3)
        self.assertRegex(first["splits"]["valid"]["split_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(first["splits"]["valid"]["problem_ids_sha256"], r"^[0-9a-f]{64}$")

        prefixes = first["validation_subsets"]
        self.assertEqual(list(prefixes), ["5", "20", "50", "full"])
        for size in (5, 20, 50):
            with self.subTest(size=size):
                expected_ids = [f"valid_{index:03d}" for index in range(size)]
                subset = prefixes[str(size)]
                self.assertEqual(subset["count"], size)
                self.assertEqual(subset["problem_ids"], expected_ids)
                self.assertEqual(subset["problem_ids_sha256"], _id_hash(expected_ids))
        full_ids = [f"valid_{index:03d}" for index in range(55)]
        self.assertEqual(prefixes["full"]["problem_ids"], full_ids)
        self.assertEqual(prefixes["full"]["problem_ids_sha256"], _id_hash(full_ids))

    def test_import_is_lightweight_and_does_not_import_dataframe_engines(self) -> None:
        command = (
            "import sys; import leansearchv2.minif2f_eval.benchmark; "
            "assert 'pandas' not in sys.modules; assert 'pyarrow' not in sys.modules"
        )
        completed = subprocess.run(
            [sys.executable, "-c", command],
            cwd=REPO_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


class PinnedMiniF2FDatasetTests(unittest.TestCase):
    @unittest.skipUnless(PINNED_DATASET.exists(), "pinned MiniF2F checkout is unavailable")
    def test_pinned_jsonl_layout_is_attested_without_materializing_test_rows(self) -> None:
        valid = load_minif2f(PINNED_DATASET, "valid")
        manifest = validation_manifest(PINNED_DATASET)

        self.assertEqual(len(valid), 244)
        self.assertEqual(valid[0].source_index, 0)
        self.assertEqual(sum(problem.problem_id == "amc12a_2019_p21" for problem in valid), 1)
        self.assertTrue(
            all("informal_proof" not in problem.to_dict() for problem in valid)
        )
        self.assertTrue(manifest["revision_attested"])
        self.assertFalse(manifest["test_rows_materialized"])
        test_source = manifest["splits"]["test_source_attestation"]["source_files"][0]
        self.assertEqual(test_source["row_count_from_metadata"], 244)
        self.assertEqual(test_source["row_count_method"], "jsonl_nonempty_line_count")
        self.assertEqual(
            manifest["dataset_revision"],
            "cat-searcher/70a1249ce240667f6bcdd1ccd62f847f0e065d57"
            "+yangky11/5746b7d6c47855ce1294bed87329618ff7f1bc31-composite-v3",
        )
        self.assertEqual(
            manifest["splits"]["valid"]["source_files"][0]["sha256"],
            "c8ef00af217c29058c7eabdac9aa0e8234a44fdc91cd36758c055de670a7e9bb",
        )
        self.assertEqual(
            test_source["sha256"],
            "d961709d5e48efd6d55089c15cc49dee641509622420749c690424e6d6883f35",
        )


if __name__ == "__main__":
    unittest.main()

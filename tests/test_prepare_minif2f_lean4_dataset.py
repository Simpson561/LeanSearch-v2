from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "prepare_minif2f_lean4_dataset.py"
SPEC = importlib.util.spec_from_file_location("prepare_minif2f_lean4_dataset", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def _cat_row(problem_id: str, split: str, private_marker: str) -> dict[str, str]:
    return {
        "id": problem_id,
        "split": split,
        "formal_statement": "stale formal statement",
        "header": "import Mathlib.Data.Nat.Basic\n\nopen Nat",
        "informal_stmt": f"Informal statement for {problem_id}",
        "informal_proof": private_marker,
    }


def _yang_text(name: str) -> str:
    return (
        "import Mathlib\n\n"
        "set_option maxHeartbeats 0\n\n"
        "open BigOperators Real Nat Topology Rat\n\n"
        f"theorem {name} (n : ℕ) : n = n := by sorry"
    )


def _write_cat(root: Path, valid_rows: list[dict], test_rows: list[dict]) -> None:
    root.mkdir(parents=True)
    for split, rows in (("valid", valid_rows), ("test", test_rows)):
        (root / f"{split}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )


def _write_yang(root: Path, valid: dict[str, str], test: dict[str, str]) -> None:
    for split, values in (("Valid", valid), ("Test", test)):
        directory = root / "MiniF2F" / split
        directory.mkdir(parents=True)
        for name, text in values.items():
            (directory / f"{name}.lean").write_text(text, encoding="utf-8")


class PrepareMiniF2FLean4DatasetTests(unittest.TestCase):
    def test_combines_sources_preserves_order_and_emits_no_reference_proof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat = root / "cat"
            yang = root / "yang"
            output = root / "output"
            valid = [
                _cat_row("z_problem", "valid", "PRIVATE_VALID_PROOF_Z"),
                _cat_row("a_problem", "valid", "PRIVATE_VALID_PROOF_A"),
            ]
            test = [
                _cat_row("test_b", "test", "PRIVATE_TEST_PROOF_B"),
                _cat_row("test_a", "test", "PRIVATE_TEST_PROOF_A"),
            ]
            _write_cat(cat, valid, test)
            _write_yang(
                yang,
                {row["id"]: _yang_text(row["id"]) for row in valid},
                {row["id"]: _yang_text(row["id"]) for row in test},
            )

            manifest = MODULE.prepare_dataset(
                cat, yang, output, expected_split_count=2
            )

            valid_output = [
                json.loads(line)
                for line in (output / "valid.jsonl").read_text().splitlines()
            ]
            test_bytes = (output / "test.jsonl").read_bytes()
            test_output = [json.loads(line) for line in test_bytes.splitlines()]
            written_test_sha256 = MODULE._sha256_file(output / "test.jsonl")

        self.assertEqual([row["id"] for row in valid_output], ["z_problem", "a_problem"])
        self.assertEqual([row["id"] for row in test_output], ["test_b", "test_a"])
        self.assertEqual(valid_output[0]["informal_stmt"], "Informal statement for z_problem")
        self.assertTrue(all(row["informal_proof"] == "" for row in valid_output + test_output))
        self.assertNotIn(b"PRIVATE_TEST_PROOF", test_bytes)
        self.assertNotIn("stale formal statement", valid_output[0]["formal_statement"])
        self.assertTrue(
            valid_output[0]["formal_statement"].endswith(":= sorry\n")
        )
        self.assertNotIn(":= by sorry", valid_output[0]["formal_statement"])
        self.assertEqual(
            valid_output[0]["header"],
            "import Mathlib.Data.Nat.Basic\n"
            "import Mathlib.Analysis.SpecialFunctions.Log.Base\n"
            "import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic\n"
            "import Mathlib.Analysis.SpecialFunctions.Pow.Real\n"
            "import Mathlib.NumberTheory.Real.Irrational\n\n"
            "open Nat",
        )
        mapping = manifest["mappings"]["valid"][0]
        self.assertEqual(
            mapping["runtime_header_source"],
            "cat_searcher_plus_lean428_compat",
        )
        self.assertEqual(
            mapping["added_compatibility_imports"],
            list(MODULE.LEAN428_COMPAT_IMPORTS),
        )
        self.assertEqual(
            mapping["yang_header"],
            "import Mathlib\n\nset_option maxHeartbeats 0\n\n"
            "open BigOperators Real Nat Topology Rat\n",
        )
        self.assertNotEqual(
            mapping["yang_header_sha256"], mapping["cat_header_sha256"]
        )
        self.assertFalse(manifest["reference_proofs_emitted"])
        self.assertEqual(manifest["outputs"]["valid"]["row_count"], 2)
        self.assertEqual(
            manifest["outputs"]["test"]["sha256"],
            written_test_sha256,
        )

    def test_known_aliases_rewrite_declaration_to_cat_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat = root / "cat"
            yang = root / "yang"
            output = root / "output"
            valid_id = "imo_2006_p6"
            test_id = "numbertheory_notequiv2i2jasqbsqdiv8"
            _write_cat(
                cat,
                [_cat_row(valid_id, "valid", "VALID_PRIVATE")],
                [_cat_row(test_id, "test", "TEST_PRIVATE")],
            )
            _write_yang(
                yang,
                {"imo_2006_p3": _yang_text("imo_2006_p3")},
                {
                    "numbertheory_notEquiv2i2jasqbsqdiv8": _yang_text(
                        "numbertheory_notEquiv2i2jasqbsqdiv8"
                    )
                },
            )

            manifest = MODULE.prepare_dataset(
                cat, yang, output, expected_split_count=1
            )
            valid_row = json.loads((output / "valid.jsonl").read_text().splitlines()[0])
            test_row = json.loads((output / "test.jsonl").read_text().splitlines()[0])

        self.assertIn("theorem imo_2006_p6 ", valid_row["formal_statement"])
        self.assertNotIn("theorem imo_2006_p3 ", valid_row["formal_statement"])
        self.assertIn(
            "theorem numbertheory_notequiv2i2jasqbsqdiv8 ",
            test_row["formal_statement"],
        )
        self.assertTrue(manifest["mappings"]["valid"][0]["declaration_renamed"])
        self.assertTrue(manifest["mappings"]["test"][0]["declaration_renamed"])

    def test_accepts_tar_source_and_manifest_records_hash_mappings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat = root / "cat"
            yang = root / "yang"
            archive = root / "yang.tar.gz"
            output = root / "output"
            _write_cat(
                cat,
                [_cat_row("valid_one", "valid", "VALID_PRIVATE")],
                [_cat_row("test_one", "test", "TEST_PRIVATE")],
            )
            _write_yang(
                yang,
                {"valid_one": _yang_text("valid_one")},
                {"test_one": _yang_text("test_one")},
            )
            with tarfile.open(archive, "w:gz") as handle:
                handle.add(yang / "MiniF2F", arcname="snapshot/MiniF2F")

            manifest = MODULE.prepare_dataset(
                cat, archive, output, expected_split_count=1
            )
            archive_sha256 = MODULE._sha256_file(archive)

        self.assertEqual(
            manifest["sources"]["yangky11"]["archive_sha256"], archive_sha256
        )
        mapping = manifest["mappings"]["test"][0]
        self.assertRegex(mapping["cat_row_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(mapping["yang_source_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(mapping["yang_source_path"], "snapshot/MiniF2F/Test/test_one.lean")

    def test_rejects_wrong_counts_and_nonterminal_sorry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat = root / "cat"
            yang = root / "yang"
            _write_cat(
                cat,
                [_cat_row("valid_one", "valid", "V")],
                [_cat_row("test_one", "test", "T")],
            )
            _write_yang(
                yang,
                {"valid_one": _yang_text("valid_one")},
                {"test_one": _yang_text("test_one")},
            )
            with self.assertRaisesRegex(ValueError, "expected exactly 2"):
                MODULE.prepare_dataset(cat, yang, root / "out", expected_split_count=2)

            (yang / "MiniF2F" / "Valid" / "valid_one.lean").write_text(
                "import Mathlib\n\ntheorem valid_one : True := by trivial",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "does not end"):
                MODULE.prepare_dataset(cat, yang, root / "out", expected_split_count=1)

    def test_requires_a_nonempty_cat_runtime_header(self) -> None:
        for invalid_header in (None, "", "   "):
            with self.subTest(header=invalid_header):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    cat = root / "cat"
                    row = _cat_row("valid_one", "valid", "PRIVATE")
                    row["header"] = invalid_header
                    _write_cat(
                        cat,
                        [row],
                        [_cat_row("test_one", "test", "TEST_PRIVATE")],
                    )
                    with self.assertRaisesRegex(ValueError, "invalid header"):
                        MODULE.prepare_dataset(
                            cat,
                            root / "unused-yang",
                            root / "out",
                            expected_split_count=1,
                        )

    def test_compat_imports_are_placed_after_import_block_and_deduplicated(self) -> None:
        existing = MODULE.LEAN428_COMPAT_IMPORTS[0]
        header = (
            "import Mathlib.Data.Nat.Basic\n"
            f"import {existing}\n\n"
            "open Nat\n"
            "open scoped BigOperators"
        )

        runtime_header, added, replacements = MODULE._add_lean428_compat_imports(header)

        lines = runtime_header.splitlines()
        self.assertEqual(lines[0], "import Mathlib.Data.Nat.Basic")
        self.assertEqual(lines[1], f"import {existing}")
        self.assertEqual(
            lines[2:5],
            [f"import {module}" for module in MODULE.LEAN428_COMPAT_IMPORTS[1:]],
        )
        self.assertEqual(lines[5:], ["", "open Nat", "open scoped BigOperators"])
        self.assertEqual(runtime_header.count(f"import {existing}"), 1)
        self.assertEqual(added, list(MODULE.LEAN428_COMPAT_IMPORTS[1:]))
        self.assertEqual(replacements, [])

    def test_stale_imports_are_replaced_in_the_emitted_dataset_header(self) -> None:
        header = (
            "import Mathlib.Algebra.BigOperators.Basic\n"
            "import Mathlib.Data.Nat.Digits\n\n"
            "open BigOperators Nat"
        )

        runtime_header, added, replacements = MODULE._add_lean428_compat_imports(
            header
        )

        self.assertNotIn("Mathlib.Algebra.BigOperators.Basic", runtime_header)
        self.assertNotIn("import Mathlib.Data.Nat.Digits\n", runtime_header + "\n")
        self.assertIn("import Mathlib.Algebra.BigOperators.Fin", runtime_header)
        self.assertIn("import Mathlib.Data.Nat.Digits.Defs", runtime_header)
        self.assertEqual(added, list(MODULE.LEAN428_COMPAT_IMPORTS))
        self.assertEqual(
            replacements,
            [
                {
                    "from": "Mathlib.Algebra.BigOperators.Basic",
                    "to": "Mathlib.Algebra.BigOperators.Fin",
                },
                {
                    "from": "Mathlib.Data.Nat.Digits",
                    "to": "Mathlib.Data.Nat.Digits.Defs",
                },
            ],
        )

    def test_cli_stdout_never_contains_test_statement_or_proof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cat = root / "cat"
            yang = root / "yang"
            output = root / "output"
            _write_cat(
                cat,
                [_cat_row("valid_one", "valid", "VALID_PRIVATE")],
                [_cat_row("test_one", "test", "TEST_PRIVATE_SENTINEL")],
            )
            _write_yang(
                yang,
                {"valid_one": _yang_text("valid_one")},
                {"test_one": _yang_text("test_one")},
            )
            # The production CLI deliberately pins 244 rows, so invoke its
            # entrypoint with a patched constant through a tiny child script.
            command = (
                "import importlib.util, pathlib, sys; "
                f"p=pathlib.Path({str(SCRIPT)!r}); "
                "s=importlib.util.spec_from_file_location('prep_cli', p); "
                "m=importlib.util.module_from_spec(s); sys.modules[s.name]=m; "
                "s.loader.exec_module(m); m.EXPECTED_SPLIT_COUNT=1; "
                f"raise SystemExit(m.main(['--cat-root',{str(cat)!r},"
                f"'--yang-source',{str(yang)!r},'--output-dir',{str(output)!r}]))"
            )
            completed = subprocess.run(
                [sys.executable, "-c", command],
                check=True,
                capture_output=True,
                text=True,
                cwd=REPO_ROOT,
            )

        combined = completed.stdout + completed.stderr
        self.assertNotIn("TEST_PRIVATE_SENTINEL", combined)
        self.assertNotIn("Informal statement for test_one", combined)
        self.assertIn('"test_rows": 1', completed.stdout)


if __name__ == "__main__":
    unittest.main()

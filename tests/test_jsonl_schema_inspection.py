# SPDX-License-Identifier: MIT
from __future__ import annotations

import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from leansearchv2.graph.schema_inspection import inspect_record_sources


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "inspect_graph_data_sources.py"
SPEC = importlib.util.spec_from_file_location("inspect_graph_data_sources", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
inspect_graph_data_sources = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(inspect_graph_data_sources)


class JsonlSchemaInspectionTests(unittest.TestCase):
    def test_inspects_jsonl_and_gz_records_with_structured_ref_counts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jsonl_path = root / "records.jsonl"
            gz_path = root / "more.jsonl.gz"
            records = [
                {
                    "name": "Alpha",
                    "module": "M",
                    "kind": "theorem",
                    "typeReferences": ["Beta"],
                    "valueReferences": [],
                    "type": "Beta -> Prop",
                    "signature": "theorem Alpha",
                    "informal_name": "alpha",
                },
                {
                    "name": "Beta",
                    "module_name": "M",
                    "kind": "def",
                    "dependencies": [],
                    "references": "",
                    "value": "0",
                    "informal_description": "",
                },
            ]
            jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
            with gzip.open(gz_path, "wt", encoding="utf-8") as f:
                f.write(json.dumps({"name": ["Ns", "Gamma"], "deps": [["Alpha"]], "isProp": True}) + "\n")

            report = inspect_record_sources([jsonl_path, gz_path])

            self.assertEqual(report["total_rows"], 3)
            self.assertEqual(report["distinct_declaration_names"], 3)
            self.assertIn("typeReferences", report["fields_present"])
            self.assertEqual(report["field_presence_counts"]["name"], 3)
            self.assertEqual(report["nonempty_counts"]["typeReferences"], 1)
            self.assertEqual(report["nonempty_counts"]["deps"], 1)
            self.assertEqual(report["nonempty_counts"]["dependencies"], 0)
            self.assertTrue(report["official_jsonl_has_structured_refs"])
            self.assertFalse(report["released_final_jsonl_no_structured_refs"])

    def test_candidate_report_distinguishes_sym_json_from_merged_jixia_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sym_path = root / "Section.sym.json"
            sym_path.write_text(
                json.dumps(
                    [
                        {
                            "name": ["Alpha"],
                            "kind": "theorem",
                            "isProp": True,
                            "typeReferences": [["Beta"]],
                        }
                    ]
                )
            )

            sym_report = inspect_graph_data_sources.inspect_candidates([sym_path])

            self.assertEqual(sym_report["structured_reference_file_count"], 1)
            self.assertEqual(
                sym_report["real_jixia_dependency_graph_status"],
                "BLOCKED_MISSING_MERGED_JSONL",
            )
            self.assertEqual(
                sym_report["candidates"][0]["candidate_role"],
                "structured_refs_not_merged_jixia_jsonl",
            )

            merged_path = root / "merged.jsonl"
            merged_path.write_text(
                json.dumps(
                    {
                        "name": "Alpha",
                        "kind": "theorem",
                        "isProp": True,
                        "typeReferences": ["Beta"],
                    }
                )
                + "\n"
            )

            merged_report = inspect_graph_data_sources.inspect_candidates([merged_path])

            self.assertEqual(
                merged_report["real_jixia_dependency_graph_status"],
                "FOUND_MERGED_JSONL_WITH_STRUCTURED_REFS",
            )
            self.assertEqual(
                merged_report["candidates"][0]["candidate_role"],
                "merged_jixia_candidate_with_structured_refs",
            )

    def test_download_status_reuses_existing_success_when_not_downloading(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            report_path = root / "official.json"
            report_path.write_text(
                json.dumps(
                    {
                        "download_status": {
                            "status": "PASSED",
                            "method": "http_api",
                            "downloaded_files": ["records.jsonl"],
                        }
                    }
                )
            )

            status = inspect_graph_data_sources._download_status_without_download(
                "dataset/name", root, report_path, [root / "records.jsonl"]
            )

            self.assertEqual(status["status"], "PASSED")
            self.assertEqual(status["method"], "http_api")


if __name__ == "__main__":
    unittest.main()

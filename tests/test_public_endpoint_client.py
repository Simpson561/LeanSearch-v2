from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from leansearchv2.public_endpoint import PublicEndpointClient, PublicEndpointError


class _Response:
    def __init__(self, status_code: int, payload=None, text: str = "", headers=None) -> None:
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {"x-test": "yes"}

    def json(self):
        return self._payload


class _Session:
    def __init__(self, responses: list[_Response]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def post(self, url: str, headers: dict, json: dict, timeout: float):
        self.calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return self.responses.pop(0)


class PublicEndpointClientTests(unittest.TestCase):
    def test_requests_headers_body_and_cache_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cache_dir = Path(td) / "cache"
            session = _Session(
                [
                    _Response(
                        200,
                        [
                            [
                                {
                                    "result": {
                                        "name": ["Mathlib", "Alpha"],
                                        "kind": "theorem",
                                        "type": "alpha type",
                                        "module_name": ["Mathlib"],
                                    },
                                    "distance": 0.12,
                                }
                            ]
                        ],
                    )
                ]
            )
            client = PublicEndpointClient(cache_dir=cache_dir, session=session, rate_limit_s=0)

            first = client.search("alpha query", num_results=100)
            second = client.search("alpha query", num_results=100)
            manifest_path = Path(td) / "manifest.json"
            client.write_manifest(manifest_path)

            self.assertEqual(len(session.calls), 1)
            call = session.calls[0]
            self.assertEqual(call["url"], "https://leansearch.net/search")
            self.assertEqual(call["json"], {"query": ["alpha query"], "num_results": 100})
            self.assertNotIn("graph_augment", call["json"])
            self.assertEqual(call["headers"]["Content-Type"], "application/json")
            self.assertEqual(call["headers"]["Accept"], "application/json")
            self.assertEqual(
                call["headers"]["User-Agent"],
                "LeanGraphSearchEval/0.1 (+research eval; polite rate-limited)",
            )
            self.assertEqual(first[0].name, "Mathlib.Alpha")
            self.assertEqual(second[0].name, "Mathlib.Alpha")
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["endpoint_status"], "PUBLIC_ENDPOINT_AVAILABLE")
            self.assertEqual(manifest["entries"][0]["cache_hit"], False)

    def test_tolerates_flat_result_schema_and_extracts_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            session = _Session(
                [
                    _Response(
                        200,
                        {
                            "results": [
                                {
                                    "name": "Beta",
                                    "kind": "def",
                                    "score": 0.8,
                                    "statement": "beta statement",
                                    "extra": "kept",
                                }
                            ]
                        },
                    )
                ]
            )
            client = PublicEndpointClient(cache_dir=Path(td), session=session, rate_limit_s=0)

            results = client.search("beta", num_results=5)

            self.assertEqual(results[0].name, "Beta")
            self.assertEqual(results[0].kind, "def")
            self.assertEqual(results[0].score, 0.8)
            self.assertEqual(results[0].statement, "beta statement")
            self.assertEqual(results[0].metadata["extra"], "kept")

    def test_does_not_retry_403(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            session = _Session([_Response(403, {"error": "blocked"}, text="blocked body")])
            client = PublicEndpointClient(cache_dir=Path(td), session=session, rate_limit_s=0)

            with self.assertRaisesRegex(PublicEndpointError, "status=403"):
                client.search("blocked", num_results=5)

            self.assertEqual(len(session.calls), 1)


if __name__ == "__main__":
    unittest.main()

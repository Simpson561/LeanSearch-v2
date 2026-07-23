#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from leansearchv2.asset_bundle import (
    GRAPH_ARTIFACT_LICENSE_NOTICE,
    MATHLIB_VERSION,
    create_asset_manifest,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a LeanSearch deployment asset manifest and SHA256SUMS.")
    parser.add_argument("--cuvs-dir", required=True)
    parser.add_argument("--jsonl", required=True)
    parser.add_argument("--graph-dir", required=True)
    parser.add_argument("--model-dir", action="append", default=[])
    parser.add_argument("--bundle-root")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--version", default=MATHLIB_VERSION)
    parser.add_argument("--graph-source-url")
    parser.add_argument("--graph-license", default=GRAPH_ARTIFACT_LICENSE_NOTICE)
    parser.add_argument("--graph-archive-sha256")
    args = parser.parse_args()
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


if __name__ == "__main__":
    raise SystemExit(main())

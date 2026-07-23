#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from leansearchv2.asset_bundle import download_public_assets


def main() -> int:
    parser = argparse.ArgumentParser(description="Download public LeanSearch/Qwen deployment assets when explicitly invoked.")
    parser.add_argument("--local-dir", required=True)
    parser.add_argument("--hf-cache-dir")
    parser.add_argument("--models-only", action="store_true")
    parser.add_argument("--corpus-only", action="store_true")
    parser.add_argument("--skip-models", action="store_true")
    parser.add_argument("--skip-corpus", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--graph-url", help="HTTP(S) URL of a graph release archive")
    parser.add_argument("--graph-sha256", help="optional expected SHA-256 of the graph archive")
    args = parser.parse_args()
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


if __name__ == "__main__":
    raise SystemExit(main())

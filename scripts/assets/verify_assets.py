#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from leansearchv2.asset_bundle import AssetVerificationError, verify_asset_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify a LeanSearch deployment asset bundle.")
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--include-models", action="store_true")
    parser.add_argument(
        "--public-only",
        action="store_true",
        help="verify public corpus/models without requiring the separately released graph",
    )
    args = parser.parse_args()
    try:
        report = verify_asset_bundle(
            args.asset_root,
            manifest_path=args.manifest,
            include_models=args.include_models,
            require_graph=not args.public_only,
        )
    except AssetVerificationError as exc:
        print(json.dumps({"status": "FAILED", "error": str(exc)}, indent=2, sort_keys=True))
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from leansearchv2.asset_bundle import copy_upstream_metadata


def main() -> int:
    parser = argparse.ArgumentParser(description="Copy upstream repository cards and notices")
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    args = parser.parse_args()
    copied = copy_upstream_metadata(args.source, args.destination)
    print(json.dumps({"status": "PASSED", "copied": copied}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

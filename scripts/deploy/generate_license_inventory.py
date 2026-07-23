#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate an offline inventory of installed Python distributions and licenses."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path


def build_inventory() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for dist in importlib.metadata.distributions():
        metadata = dist.metadata
        rows.append(
            {
                "name": metadata.get("Name", dist.name or "unknown"),
                "version": dist.version,
                "license": metadata.get("License", "") or "not-declared",
                "homepage": metadata.get("Home-page", "") or metadata.get("Project-URL", ""),
            }
        )
    return sorted(rows, key=lambda row: (row["name"].lower(), row["version"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json-output", required=True)
    parser.add_argument("--markdown-output")
    args = parser.parse_args()
    inventory = build_inventory()
    payload = {
        "schema_version": 1,
        "scope": "installed-python-distributions",
        "disclaimer": "Informational inventory; preserve and review upstream license texts.",
        "packages": inventory,
    }
    json_path = Path(args.json_output)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_output:
        markdown_path = Path(args.markdown_output)
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Installed Python package license inventory\n",
            "This inventory is informational; retain and review upstream license texts.\n",
            "| Package | Version | Declared license | Homepage / project URL |\n",
            "|---|---:|---|---|\n",
        ]
        for row in inventory:
            escaped = {key: value.replace("|", "\\|").replace("\n", " ") for key, value in row.items()}
            lines.append(
                f"| {escaped['name']} | {escaped['version']} | {escaped['license']} | "
                f"{escaped['homepage']} |\n"
            )
        markdown_path.write_text("".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, "/app/src")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leansearchv2.asset_bundle import AssetVerificationError, verify_asset_bundle


def _check_models(models_root: Path) -> dict:
    required = {
        "Qwen3-Embedding-8B": ("config.json", "tokenizer.json"),
        "Qwen3-Reranker-8B": ("config.json", "tokenizer.json"),
    }
    reports = []
    for name, files in required.items():
        model = models_root / name
        missing = [str(model / file_name) for file_name in files if not (model / file_name).exists()]
        weight_files = sorted(model.glob("*.safetensors")) + sorted(model.glob("pytorch_model*.bin"))
        if not weight_files:
            missing.append(str(model / "*.safetensors (or pytorch_model*.bin)"))
        if missing:
            raise AssetVerificationError(f"model {name} missing required files: {', '.join(missing)}")
        reports.append(
            {
                "name": name,
                "path": str(model),
                "required_files": list(files),
                "weight_file_count": len(weight_files),
            }
        )
    return {"models_root": str(models_root), "models": reports}


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate mounted or in-image LeanSearch deployment assets.")
    parser.add_argument("--asset-root", default="/assets")
    parser.add_argument("--manifest")
    parser.add_argument("--models-root", default="/models")
    parser.add_argument("--include-models", action="store_true")
    args = parser.parse_args()
    try:
        report = verify_asset_bundle(args.asset_root, manifest_path=args.manifest, include_models=False)
        if args.include_models:
            report["model_verification"] = _check_models(Path(args.models_root))
    except AssetVerificationError as exc:
        print(json.dumps({"status": "FAILED", "error": str(exc)}, indent=2, sort_keys=True), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

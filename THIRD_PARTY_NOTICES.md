<!-- SPDX-License-Identifier: MIT -->
# Third-party notices

The source repository and deployment tooling do not change the licenses of
models, corpora, indexes, benchmark data, or generated artifacts.

| Component | Source | License / notice |
|---|---|---|
| LeanSearch v2 upstream | `frenzymath/LeanSearch-v2` | Apache-2.0; see `LICENSE` |
| Jixia | `external/jixia` | Apache-2.0; see the submodule license |
| Mathlib | `leanprover-community/mathlib4` | Apache-2.0 |
| Qwen3-Embedding-8B | `Qwen/Qwen3-Embedding-8B` | Preserve the model repository license and notices |
| Qwen3-Reranker-8B | `Qwen/Qwen3-Reranker-8B` | Preserve the model repository license and notices |
| LeanSearch Mathlib cuVS/JSONL corpus | `FrenzyMath/lsv2-mathlib-v4.28.0-rc1-*` | Preserve dataset-card license and metadata |
| Generated Jixia dependency graph | Built from Mathlib/Jixia outputs | Distributed as data; preserve Mathlib/Jixia attribution and bundle manifest |
| NVIDIA CUDA/cuDNN base image | `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04` | Preserve notices and terms shipped with the base image |
| Ubuntu and Python runtime packages | Runtime Docker image | Preserve the package-specific notices installed in the image |
| RAPIDS/cuVS and Python dependencies | `requirements.deploy.txt` | Preserve each upstream package license; generate the image inventory described below |

The optional MiniF2F and FATE-H evaluation datasets are not part of the graph
deployment bundle. If redistributed separately, retain their own license files
and attribution.

For redistributed Docker images, generate an installed-package inventory with
`scripts/deploy/generate_license_inventory.py`. See
`docker/BASE_IMAGE_NOTICES.md`. The inventory is an aid and does not replace
the upstream license texts shipped by the base image and installed packages.

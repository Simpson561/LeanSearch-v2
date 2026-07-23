<!-- SPDX-License-Identifier: MIT -->
# LeanSearch v2 Docker Files

This directory supports one unified server per GPU. One process loads one
copy of the embedder, reranker, cuVS index, and graph; standard and graph
requests share that process. Do not start two full servers on the same GPU.

Image flavors:
- `Dockerfile.runtime`: code and runtime dependencies only. Mount `/models` and `/assets`.
- `Dockerfile.assets`: starts from the runtime image and copies the canonical
  cuVS/JSONL/graph bundle supplied as the `leansearch_assets` BuildKit context
  into `/opt/leansearch/assets`.
- `Dockerfile.allin`: starts from the asset image and copies the model
  directory supplied as the `leansearch_models` BuildKit context into
  `/models`. Build only explicitly because it bakes model weights into the
  image.

The normal Docker build never downloads models or corpora. Use
`scripts/deploy/download_and_package_assets.sh --dry-run` to inspect public
download commands, and run it without `--dry-run` only when downloads are
explicitly approved.

Before starting a container, validate mounted or in-image assets:

```bash
python docker/validate_assets.py --asset-root /assets
```

The graph launch script selects a config whose `graph.graph_augment` is true,
so requests that omit the field really use graph retrieval. Clients may still
explicitly send `"graph_augment": false` to obtain standard results from the
same server. The standard launch script selects the graph-off config.

An 80 GiB GPU is recommended. The two 8B models, cuVS state, activations, and
runtime allocator headroom can exceed 40/48 GiB; those cards may OOM even with
BF16 embedding weights, a rerank microbatch of 8, and serialized requests.
Reduce `--max-rerank-batch-size` first, but treat a successful smoke as a
deployment prerequisite rather than assuming the card fits.

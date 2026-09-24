# AGENTS.md

Repository-specific instructions for Codex and other coding agents.

## Before Changing Code

Inspect the repository structure and identify the current standard-mode retrieval path before editing. At minimum, review:

- `README.md` for the documented modes, data layout, and reproduction commands.
- `config.yaml`, `config.example.yaml`, and `src/leansearchv2/config.py` for supported configuration patterns.
- `src/leansearchv2/pipeline.py` and `src/leansearchv2/server.py` for standard-mode embedding, cuVS retrieval, reranking, API request fields, and result ordering.
- `src/leansearchv2/standard_client.py` for the HTTP retriever interface consumed by reasoning/prove code.
- `src/leansearchv2/corpus/merge_to_jsonl.py`, `src/leansearchv2/corpus/informalize.py`, and `src/leansearchv2/corpus/build_cuvs.py` for corpus metadata fields and embedding-index layout.
- `src/leansearchv2/eval/` and `scripts/reproduce_*.py` for existing evaluation commands and output artifacts.

The standard-mode corpus/index format currently centers on `<cuvs_db>/metadata.pkl`, `<cuvs_db>/texts.pkl`, and `<cuvs_db>/cuvs_index.bin`. Do not assume extra graph metadata exists. If required metadata is missing, stop and report exactly which field or file is missing.

## Behavior Compatibility

Preserve existing behavior by default. Graph-augmented retrieval must be behind an explicit opt-in flag or config option, such as `graph_augment: true` or `--graph-augment`.

When graph augmentation is off:

- Standard-mode outputs must remain unchanged.
- Existing `/search` and `/search_with_profile` request defaults must remain unchanged.
- Existing reranker behavior, fallback ordering, result schema, and distance fields must remain unchanged.
- Reasoning and prove code that uses `StandardClient` must continue to work without requiring graph settings.

## Scope Boundaries

Do not fine-tune models. Do not recompute all Mathlib embeddings unless an existing script already supports the specific run cheaply and the user has agreed to it. Do not download large external assets, model checkpoints, or datasets without asking first.

Prefer small, reviewable changes in this order:

1. Graph schema and builder.
2. Personalized PageRank implementation.
3. Standard-mode integration.
4. CLI/config support.
5. Tests.
6. Evaluation script.
7. Docs.

Keep graph code isolated from the current embedding + cuVS + reranker path until the opt-in integration point is added.

## Validation Expectations

For graph-related work, validate with the smallest reliable commands available:

- Run unit tests for graph construction and personalized PageRank. If no test harness exists, add focused tests under `tests/` and document the command used.
- Run a smoke retrieval test on a tiny fixture.
- Verify no-graph mode gives the same results as before for the same fixture or request.
- Run the smallest available MathlibQR or retrieval eval subset, for example `python scripts/reproduce_search.py --url http://localhost:8000 --smoke`, when a compatible retriever endpoint is available.
- Save JSON metrics for any eval run, and name the artifact path in the final report.

Never claim a metric improvement unless the eval artifact exists and contains the metric being cited.

## Safety

Never auto-merge. Never push to `main`. Do not overwrite user changes. Do not broaden the task into large refactors unless the user asks for them.

If validation cannot run because dependencies, GPUs, a retriever endpoint, corpus files, or metadata are unavailable, report the exact blocker and the command that could not be run.

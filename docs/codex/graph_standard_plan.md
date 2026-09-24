# Graph Standard MVP Implementation Plan

> **For agentic workers:** Work checkpoint-by-checkpoint with tests first. This repository's requested execution environment is `conda run -n mtgraph`; use `python -m unittest` because pytest is not installed there.

**Goal:** Add an optional graph-augmented postprocessor for LeanSearch v2 standard mode while preserving default graph-off behavior.

**Architecture:** Keep graph logic in isolated CPU-only modules under `src/leansearchv2/graph/`. The GPU retrieval pipeline will call the graph postprocessor only when `graph_augment=true`; graph-off requests must follow the existing code path and result schema. Evaluation and artifact-building scripts will use tiny local fixtures when real corpus metadata or a running server is unavailable.

**Tech Stack:** Python 3.11, numpy, pydantic, FastAPI request bodies, pickle/json artifact files, standard-library unittest.

---

## Checkpoints

### 1. Graph Core Tests

**Files:**
- Create: `tests/test_graph_core.py`
- Create: `tests/test_standard_graph_integration.py`
- Create: `tests/__init__.py`

Steps:
- Write tests that import only CPU modules.
- Run: `conda run -n mtgraph python -m unittest tests.test_graph_core -v`
- Expected initial result: import failures for missing graph modules.

### 2. Graph Core Implementation

**Files:**
- Create: `src/leansearchv2/graph/config.py`
- Create: `src/leansearchv2/graph/artifact.py`
- Create: `src/leansearchv2/graph/ppr.py`
- Create: `src/leansearchv2/graph/augment.py`
- Create: `src/leansearchv2/graph/__init__.py`

Steps:
- Implement metadata-to-graph artifact building with configurable edge weights.
- Implement deterministic PPR with restart probability, max iterations, and tolerance.
- Implement candidate expansion and combined scoring.
- Run graph core unit tests.

### 3. Standard-Mode Integration

**Files:**
- Modify: `src/leansearchv2/standard_client.py`
- Modify: `src/leansearchv2/pipeline.py`
- Modify: `src/leansearchv2/server.py`
- Modify: `src/leansearchv2/config.py`
- Modify: `config.yaml`
- Modify: `config.example.yaml`

Steps:
- Extend `SearchResult` with optional graph metadata fields.
- Add graph config defaults and server/client request fields with `graph_augment=false`.
- Keep graph-off pipeline logic byte-for-byte equivalent in observable result order/fields.
- Run integration unit tests after each edit.

### 4. CLI, Eval, Docs

**Files:**
- Create: `src/leansearchv2/graph/build.py`
- Create: `scripts/reproduce_graph_standard.py`
- Create: `docs/graph_standard.md`
- Create fixture/eval artifacts under `artifacts/` as needed.

Steps:
- Add graph artifact builder CLI following existing `python -m leansearchv2...` style.
- Add baseline-vs-graph eval/smoke script that writes `artifacts/graph_standard_eval.json`.
- Document artifact building and graph-augmented search.
- Run acceptance-oriented fixture smoke commands in `mtgraph`.

# MiniF2F Qwen Tool-Use Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and execute a staged, resumable MiniF2F evaluation of Qwen3.6-27B with a Lean compiler and schema-identical standard/dep-graph retrieval tools, tuning only on validation before a frozen pass@128 test run.

**Architecture:** A new CPU-importable `leansearchv2.minif2f_eval` package owns benchmark normalization, safe exact-statement proof compilation, local retrieval tools, native OpenAI-compatible tool trajectories, durable artifacts, metrics, and stage gates. One CLI drives audit, tool smoke, smoke, validation, freeze, test, and analysis; mutable protocol input is allowed only before freeze, while test consumes a content-addressed frozen artifact. Existing standard retrieval behavior is not modified.

**Tech Stack:** Python 3.11, dataclasses/Pydantic-compatible JSON, `httpx`, OpenAI Async client, pandas/pyarrow for the pinned parquet snapshot, Lean 4.28.0-rc1 through a sandboxed `lake env lean`, local FastAPI LeanSearch, and Qwen3.6-27B through vLLM 0.19.1's OpenAI-compatible server. The verified single-GPU runtime uses online FP8 model-weight quantization, BF16 KV cache, Triton GDN prefill, native `qwen3_coder` tool parsing, and the `qwen3` reasoning parser; these choices are protocol inputs and must be logged and frozen.

## Global Constraints

- Never call the public LeanSearch endpoint; retrieval URLs must resolve to loopback or RFC1918/private addresses.
- Use only physical GPU 4. No command or service may address another GPU unless the user changes the allocation again.
- Use `Qwen/Qwen3.6-27B` revision `6a9e13bd6fc8f0983b9b99948120bc37f49c13e9`; log the local path, revision, backend, and hardware.
- Use MiniF2F Lean 4 snapshot `brando/minif2f-lean4` revision `f4fc25ce830b0ecadc9e626827e8730bf74610c2`, with 244 validation and 244 test rows; never use test outcomes to change protocol settings.
- Use the existing dep-only graph at `artifacts/graph_standard_real/jixia_merged_graph_dep_only`; semantic kNN, text-inferred edges, Jixia reruns, and PPR score fusion are disabled.
- Standard and graph tools expose the same model-visible tool name, description, `query: str -> top_k results` schema, and output keys so the backend is the only experimental difference. Standard uses `retrieve_k=50`. Graph uses `retrieve_k=50`, `graph_initial_top_n=50`, `graph_expand_m=200`, `graph_final_top_k=100`, `rank_fusion=none`, then slices to the common tool `query_top_k`.
- Systems are exactly `compiler_only`, `compiler_plus_standard_query`, and `compiler_plus_graph_query`; sampling and compiler budgets are identical across systems.
- Default per-attempt budgets are three query calls and eight compiler calls. One tool invocation containing one query counts as one query call; batching is not exposed to the model.
- A successful proof is created by replacing only the terminal `sorry` in the exact benchmark formal statement with a proof beginning with `by`; candidate text containing `sorry`, `admit`, `axiom`, or `unsafe` outside comments/strings is rejected before Lean runs.
- Infrastructure failures remain incomplete records and block stage completion; they are never counted as mathematical failures.
- `pass@k` means the fraction of problems with at least one compiler-verified success among deterministic sample indices `[0, k)`. Always execute all requested samples, even after an early success.
- Pair systems by `(split, theorem_id, sample_index)` and seed. Bootstrap confidence intervals resample theorem IDs, paired across systems, with frozen resample count and seed.
- Retrieved lemma usage is reported as the explicitly labeled heuristic `textual_identifier_match` against successful proof text; do not claim elaborated dependency usage.
- Smoke is 5 validation problems x 4 samples x A/B/C. Validation stages are `valid_20_pass16`, `valid_50_pass32`, and optional `valid_full_pass128`. Test is unavailable until a valid frozen config exists and then runs 244 x 128 x A/B/C.
- All artifacts live under `artifacts/minif2f_qwen_tool_eval/`; raw trajectory records are append-only and keyed by `(stage, split, theorem_id, system, sample_index, config_hash)`.
- Preserve existing `/search`, `/search_with_profile`, `StandardClient`, graph-off ordering, result schema, and distance behavior; this feature does not alter the retrieval server path.

---

### Task 1: Core schemas, metrics, and durable artifacts

**Files:**
- Create: `src/leansearchv2/minif2f_eval/__init__.py`
- Create: `src/leansearchv2/minif2f_eval/schema.py`
- Create: `src/leansearchv2/minif2f_eval/metrics.py`
- Create: `src/leansearchv2/minif2f_eval/artifacts.py`
- Create: `tests/test_minif2f_metrics.py`
- Create: `tests/test_minif2f_artifacts.py`

**Interfaces:**
- Produces `ProtocolConfig`, `MiniF2FProblem`, `CompilerResult`, `QueryToolResult`, `TrajectoryRecord`, and `record_key()`.
- Produces `pass_at_k()`, `aggregate_per_problem()`, `paired_rescue_loss()`, `paired_bootstrap_ci()`, `textual_retrieved_usage()`, `canonical_json_hash()`, `AtomicArtifactStore`, and `TrajectoryStore`.

- [ ] **Step 1: Write failing metric tests** covering prefix pass@1/8/16/32/64/128, first-success index, empty/incomplete records, standard-vs-graph rescue/loss, deterministic paired theorem bootstrap, and textual identifier matches that respect Lean identifier boundaries.
- [ ] **Step 2: Run `conda run -n mtgraph python -m unittest tests.test_minif2f_metrics -v`** and confirm import failures are caused only by the missing package.
- [ ] **Step 3: Implement the minimal typed schemas and pure metric functions.** `pass_at_k(records, k)` must require all indices `< k`; `aggregate_per_problem` must expose solved names, first-success index, call totals, timeout rate, and usage heuristic counts.
- [ ] **Step 4: Write failing artifact tests** proving canonical hashes ignore mapping insertion order, atomic JSON round-trips, duplicate trajectory keys are rejected when payloads differ, identical retries are idempotent, and a config-hash mismatch cannot resume.
- [ ] **Step 5: Run `conda run -n mtgraph python -m unittest tests.test_minif2f_artifacts -v`** and observe the expected missing implementation failures.
- [ ] **Step 6: Implement atomic JSON writes and an append-only JSONL store.** Use a lock, flush plus `os.fsync`, scan and validate existing records on open, and never silently overwrite a trajectory.
- [ ] **Step 7: Run both focused test modules and the full suite.** Expected: new tests pass and the pre-existing 125 tests remain green.
- [ ] **Step 8: Commit only Task 1 files** with `feat: add MiniF2F evaluation metrics and artifact store`.

### Task 2: Benchmark loader and safe Lean compiler tool

**Files:**
- Create: `src/leansearchv2/minif2f_eval/benchmark.py`
- Create: `src/leansearchv2/minif2f_eval/compiler.py`
- Create: `tests/test_minif2f_benchmark.py`
- Create: `tests/test_minif2f_compiler.py`

**Interfaces:**
- Consumes Task 1 `MiniF2FProblem` and `CompilerResult`.
- Produces `load_minif2f(root, split)`, `dataset_manifest(root)`, `replace_terminal_sorry(statement, proof)`, `find_forbidden_bypass(text)`, `parse_lean_diagnostics()`, async `SubprocessLeanCompiler.compile(problem, proof, timeout_s)`, and async `LeanInteractCompiler.compile(problem, proof, timeout_s)` with `close()`.

- [ ] **Step 1: Write failing benchmark tests** using temporary JSONL/parquet-like fixtures: normalize `validation` to `valid`, preserve source order, reject duplicate IDs/wrong split/missing columns, compute stable split hashes, and select deterministic first-N validation subsets with recorded ID hashes.
- [ ] **Step 2: Verify RED** with `conda run -n mtgraph python -m unittest tests.test_minif2f_benchmark -v`.
- [ ] **Step 3: Implement the loader** for the pinned parquet layout plus JSONL fixtures, without importing pandas at package import time.
- [ ] **Step 4: Write failing compiler/security tests** for exact terminal replacement, statement immutability, proof-must-start-with-`by`, nested Lean comments and strings, forbidden `sorry/admit/axiom/unsafe`, timeout/error parsing, nonzero exits with no standard diagnostics, and structured successful results.
- [ ] **Step 5: Verify RED** with `conda run -n mtgraph python -m unittest tests.test_minif2f_compiler -v`.
- [ ] **Step 6: Implement `SubprocessLeanCompiler`.** Build source as `header + exact replaced statement`, write it only under an isolated scratch directory, derive a validated minimal environment with the exact trusted Lake in the parent, and invoke the exact installed `lean` executable through a mandatory fail-closed Landlock/seccomp child wrapper. The project/toolchain are read-only, only scratch is writable, networking and cross-process/session operations are denied, process creation is disabled while Lean runtime threads remain available, output pipes are byte-capped, resource limits apply, and the captured process group is terminated then killed on timeout, overflow, cancellation, and residual cleanup. Include stdout/stderr/elapsed time/exit code/bypass reason and a structured failure kind in `CompilerResult`.
- [ ] **Step 7: Implement `LeanInteractCompiler` for staged runs.** Reuse one lazy `LeanServer` guarded by an async lock, launch the exact pinned REPL directly with the same validated environment and mandatory sandbox boundary, support a configured compatible local REPL or a versioned cache, cap framed response bytes before JSON accumulation, fail closed on malformed responses, normalize messages/sorries/timeouts/exceptions to the same `CompilerResult`, cover queue/setup/run with one deadline, allow at most one outstanding lazy creation/reaper, and close late-created or canceled processes deterministically. Never reuse the existing incompatible Lean 4.27 Kimina REPL for the Lean 4.28 benchmark.
- [ ] **Step 8: Add a real tiny Lean smoke test guarded by executable/project availability** that compiles `theorem smoke : True := by trivial` through the subprocess backend, plus a rejected `by sorry` case. Unit-test the persistent backend with a fake Lean response; its real process is exercised at the tool-smoke gate.
- [ ] **Step 9: Run focused tests, then all tests.**
- [ ] **Step 10: Commit only Task 2 files** with `feat: add safe MiniF2F benchmark compiler`.

### Task 3: Schema-identical local standard and graph query tools

**Files:**
- Modify: `config.yaml`
- Modify: `config.example.yaml`
- Modify: `src/leansearchv2/pipeline.py`
- Modify: `src/leansearchv2/server.py`
- Create: `tests/test_retrieval_resource_controls.py`
- Create: `src/leansearchv2/minif2f_eval/retrieval.py`
- Create: `tests/test_minif2f_retrieval.py`

**Interfaces:**
- Consumes `StandardClient`, `SearchResult`, and Task 1 `QueryToolResult`.
- Produces `validate_local_retriever_url()`, `LeanSearchQueryTool`, `tool_definition(system)`, and `format_retrieval_context()`.

- [ ] **Step 1: Write failing resource-control tests** proving defaults make the exact existing embedding constructor/reranker call, while opt-in BF16 embedding weights and a maximum reranker microbatch preserve score order and cardinality. Add a required-reranker mode that propagates failures instead of silently returning fallback order, plus an opt-in bounded request queue so concurrent evaluation workers cannot overlap memory-heavy reranks; keep all new behavior disabled by default.
- [ ] **Step 2: Implement and wire the opt-in controls** through YAML/environment -> server -> pipeline, including deterministic queue admission/overload behavior and health metadata. Defaults must leave graph-off and existing request behavior byte-for-byte unchanged.
- [ ] **Step 3: Write failing wrapper tests** that reject public/non-private URLs (including the public LeanSearch host), allow loopback/private literal hosts, assert identical input schemas/tool output keys, and capture exact StandardClient kwargs for the standard and graph modes.
- [ ] **Step 4: Implement the wrapper.** Standard passes `top_k=query_top_k`, `rerank=True`, `retrieve_k=50`, `graph_augment=False`. Graph passes the fixed 50/200/100 settings, disables fusion, preserves graph metadata, and slices returned rows to `query_top_k`.
- [ ] **Step 5: Add tests** for result formatting, graph-only non-semantic distance labeling, error normalization, name/signature metadata preservation, and default no-graph compatibility.
- [ ] **Step 6: Run focused and full suites, then a GPU-4 co-residency smoke that proves both standard and graph requests use the reranker without fallback.**
- [ ] **Step 7: Commit only Task 3 files** with `feat: add MiniF2F standard and graph tools`.

### Task 4: Native Qwen tool trajectory engine

**Files:**
- Create: `src/leansearchv2/minif2f_eval/prompts.py`
- Create: `src/leansearchv2/minif2f_eval/model.py`
- Create: `src/leansearchv2/minif2f_eval/trajectory.py`
- Create: `tests/test_minif2f_trajectory.py`

**Interfaces:**
- Consumes Task 1 schemas, Task 2 compiler, and Task 3 query tool.
- Produces `QwenToolClient.complete(messages, tools, sampling, seed)`, `AttemptRunner.run(problem, system, sample_index, seed)`, and deterministic `sample_seed(base_seed, problem_id, sample_index)`.

- [ ] **Step 1: Write failing tests with a scripted fake model** for compiler-only success, standard/graph query then compile, multiple tool calls, malformed arguments, disallowed tool names, query/compiler budget exhaustion, timeout/infrastructure exception classification, final text without verified compile, and complete trajectory logging including proof text and retrieved results.
- [ ] **Step 2: Verify RED** with `conda run -n mtgraph python -m unittest tests.test_minif2f_trajectory -v`.
- [ ] **Step 3: Implement the exact prompt.** Give the immutable formal statement and informal statement, require proof-only `by ...`, tell the model to use `compile_lean` before finishing, expose only system-appropriate tools, and never include `nl_proof`.
- [ ] **Step 4: Implement the OpenAI-compatible client** returning content, reasoning content when present, raw tool calls, finish reason, token usage, and latency. Send frozen temperature/top_p/max_tokens plus `seed`, `top_k`, and thinking template kwargs through the supported request fields.
- [ ] **Step 5: Implement the attempt state machine.** Execute tool calls one at a time, count calls before execution, append assistant/tool messages in OpenAI format, stop only on compiler success, budget exhaustion, model stop, or attempt timeout, and preserve every event in `TrajectoryRecord`.
- [ ] **Step 6: Add tests** proving A/B/C use identical compiler tool definitions and sampling/seed, and that B/C expose identical model-visible query definitions while only their hidden retrieval backend differs.
- [ ] **Step 7: Run focused and full suites.**
- [ ] **Step 8: Commit only Task 4 files** with `feat: add Qwen MiniF2F tool trajectories`.

### Task 5: Staged runner, freeze gate, aggregation, and analysis

**Files:**
- Create: `src/leansearchv2/minif2f_eval/runner.py`
- Create: `scripts/reproduce_minif2f_qwen_tool_eval.py`
- Create: `tests/test_minif2f_runner.py`

**Interfaces:**
- Consumes all earlier tasks.
- Produces CLI subcommands `audit`, `tool-smoke`, `write-protocol`, `run-stage`, `freeze`, and `analyze`.

- [ ] **Step 1: Write failing stage-contract tests** for exact stage split/problem/sample/system counts, validation-only tuning, required smoke predecessor, deterministic subset IDs, test refusal without frozen config, frozen hash drift refusal, exact-resume skipping, incomplete infrastructure blocking, and all required artifact paths.
- [ ] **Step 2: Verify RED** with `conda run -n mtgraph python -m unittest tests.test_minif2f_runner -v`.
- [ ] **Step 3: Implement `audit`.** Record dataset revision/files/hashes/counts, Lean/Mathlib versions and commits, model repository/revision/local file manifest, inference backend requirement, GPU snapshot, retrieval/graph manifests, and statement skeleton compilation results in `benchmark_model_audit.json`.
- [ ] **Step 4: Implement `tool-smoke` and `write-protocol`.** Tool smoke must exercise a successful proof, a compiler failure, all four bypass words, standard query, graph query, common schema/top-k, and fixed graph metadata before writing `tool_smoke.json`. Protocol must contain prompt, budgets, sampling, timeouts, seeds, tool definitions, retrieval settings, and pass@k/CI/usage definitions.
- [ ] **Step 5: Implement stage execution and resume.** Persist each completed trajectory immediately, retry infrastructure failures with the same key/seed up to the frozen retry count, require exact expected keys, and regenerate deterministic summaries from raw records. Use frozen, bounded model/attempt concurrency and a pool of independently sandboxed persistent Lean compiler workers; never share one serialized REPL across the entire benchmark or allow unbounded compiler process creation.
- [ ] **Step 6: Implement `freeze`.** Require completed smoke and `valid_50_pass32`, snapshot the selected protocol plus model/benchmark/Lean/retrieval/code/hardware identity, write its canonical hash, and make `test_pass128` accept no tuning overrides.
- [ ] **Step 7: Implement summaries and analysis.** Write `smoke_summary.json`, stage entries in `valid_summary.json`, `test_summary.json`, `test_per_problem.jsonl`, successful proofs, `error_analysis.json`, and `report.md`; include all requested pass@k, paired deltas/CIs, solved/rescued/lost lists, calls/timeouts, usage heuristic, and failure categories.
- [ ] **Step 8: Run focused and full suites plus compileall.**
- [ ] **Step 9: Commit only Task 5 files** with `feat: add staged MiniF2F evaluation runner`.

### Task 6: Runtime launchers and documentation

**Files:**
- Create: `configs/minif2f_qwen_tool_eval.yaml`
- Create: `scripts/serve_qwen36_27b.sh`
- Modify: `README.md`
- Create: `tests/test_minif2f_runtime_docs.py`

**Interfaces:**
- Provides an explicit vLLM 0.19.1 launch command on physical GPU 4 using the pinned local model, online FP8 model-weight quantization, BF16 KV cache, `--gdn-prefill-backend triton`, `--reasoning-parser qwen3`, `--enable-auto-tool-choice`, `--tool-call-parser qwen3_coder`, and `--language-model-only`. Startup must fail clearly when the tested backend/runtime or local checkpoint is unavailable.
- Documents the one-endpoint retrieval launch co-resident on physical GPU 4 with local offline model paths, opt-in BF16 embedding weights, bounded reranker batches, required-reranker error propagation, and the exact staged CLI commands. Runtime smoke must prove both standard and graph reranking complete without fallback or OOM before evaluation begins.

- [ ] **Step 1: Write failing static/runtime config tests** asserting the model revision/path, local API URLs, tool flags, 50/200/100 retrieval settings, dep-only graph path, semantic/PPR fusion disablement, budgets, and stage commands.
- [ ] **Step 2: Verify RED** with `conda run -n mtgraph python -m unittest tests.test_minif2f_runtime_docs -v`.
- [ ] **Step 3: Add the config and launcher.** The default launcher must create/use an isolated environment with a Qwen3.6-capable Transformers serving version, fail if the local model is absent, run offline, honor `CUDA_VISIBLE_DEVICES`, and bind to loopback. An explicitly selected vLLM backend must enforce vLLM >=0.19 and fail with an actionable CUDA-driver compatibility message rather than mutating the environment.
- [ ] **Step 4: Document audit -> tool smoke -> smoke -> validation -> freeze -> test -> analysis**, artifact meanings, resume behavior, test non-tuning rule, and GPU topology.
- [ ] **Step 5: Run focused, full, and compileall verification.**
- [ ] **Step 6: Commit only Task 6 files** with `docs: add MiniF2F Qwen evaluation workflow`.

### Task 7: Execute gates and complete the benchmark

**Files:**
- Create/update only under: `artifacts/minif2f_qwen_tool_eval/`

**Interfaces:**
- Consumes the pinned assets and implemented CLI.
- Produces every artifact required by `docs/codex/minif2f_qwen_tool_eval_goal.md`.

- [ ] **Step 1: Verify current GPU ownership and capacity** without killing or displacing any process. Require physical GPU 4 to be available and verify the frozen single-GPU co-residency budget for Qwen plus the retrieval server.
- [ ] **Step 2: Launch Qwen and retrieval locally**, verify `/v1/models`, retrieval `/health`, standard search, and warmed graph search.
- [ ] **Step 3: Run `audit`, inspect every statement result, and write `benchmark_model_audit.json`.** Stop on any incompatible statement rather than silently dropping it.
- [ ] **Step 4: Run `tool-smoke` and write `tool_smoke.json`; run the 5 x 4 x A/B/C smoke and inspect `smoke_summary.json` plus raw trajectories.**
- [ ] **Step 5: Run `valid_20_pass16`, inspect failures and artifacts, then run `valid_50_pass32`.** Make any protocol changes only through validation and record them; rerun affected validation stages after changes.
- [ ] **Step 6: Freeze settings** and verify `frozen_test_config.json` hash and completeness. Do not change prompt, budgets, sampling, retrieval, compiler, or seeds afterward.
- [ ] **Step 7: Run test pass@128** for all 244 problems and A/B/C, resuming only exact records until all `244 * 128 * 3 = 93,696` trajectories are complete.
- [ ] **Step 8: Run analysis** and verify `test_summary.json`, `test_per_problem.jsonl`, `successful_proofs/`, `error_analysis.json`, and `report.md` contain the requested metrics and lists.
- [ ] **Step 9: Run final verification:** `conda run -n mtgraph python -m unittest discover -s tests -v` and `conda run -n mtgraph python -m compileall src scripts tests`.
- [ ] **Step 10: Perform a requirement-by-requirement completion audit** against the goal document. Never cite a metric unless its saved JSON artifact contains it.

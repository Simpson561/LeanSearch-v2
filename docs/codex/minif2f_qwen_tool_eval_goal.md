# MiniF2F Qwen Tool-Use Downstream Evaluation Goal

## Objective

Evaluate whether LeanSearch standard retrieval and graph-augmented retrieval improve downstream Lean theorem proving on MiniF2F.

Main model:
- Qwen3.6-27B, exact local/API model path to be resolved and logged.

Tools:
1. Lean compiler tool
2. standard query tool
3. graph query tool

Main metric:
- MiniF2F pass@128

Also report:
- pass@1
- pass@8
- pass@16
- pass@32
- pass@64
- pass@128

## Hard constraints

1. Do not call public LeanSearch endpoint.
2. Do not download models unless explicitly approved.
3. Do not rerun Jixia extraction.
4. Do not use text-inferred graph artifacts for benchmark claims.
5. Do not use semantic kNN by default.
6. Use dep-only graph artifact:
   artifacts/graph_standard_real/jixia_merged_graph_dep_only
7. Use fixed graph settings:
   candidate_top_k_before_rerank=50
   graph_expand_m=200
   final_top_k=100
8. Do not tune on MiniF2F test split.
9. Use MiniF2F valid split for prompt/tool tuning.
10. Freeze all settings before test split.

## Phase 0: Resolve benchmark and model

1. Locate MiniF2F Lean benchmark files.
2. Identify:
   - Lean version
   - Mathlib version
   - split: valid/test
   - number of problems per split
   - whether this is original MiniF2F, Lean 4 port, or MiniF2F-v2
3. Verify all theorem statements compile with placeholder proof or expected skeleton.
4. Resolve Qwen3.6-27B:
   - local model path or API endpoint
   - exact model name
   - checkpoint hash if local
   - inference backend
   - GPU requirements
5. Save:
   artifacts/minif2f_qwen_tool_eval/benchmark_model_audit.json

## Phase 1: Tool wrappers

Implement or verify tool wrappers.

Lean compiler tool:
- compile candidate proof
- capture errors
- timeout
- reject sorry/admit/axiom/unsafe bypass
- return structured result

Standard query tool:
- local standard LeanSearch retrieval
- same query API as graph tool
- fixed top_k

Graph query tool:
- local graph-augmented retrieval
- dep-only graph
- graph_expand_m=200
- same top_k

Save:
artifacts/minif2f_qwen_tool_eval/tool_smoke.json

## Phase 2: Prompt and trajectory protocol

Define one attempt as:
- one model generation trajectory
- may call compiler tool
- may call at most N query tool calls
- may call at most M compiler calls
- ends when proof succeeds, budget exhausted, or timeout occurs

Default budgets:
- max_query_calls_per_attempt = 3
- max_compiler_calls_per_attempt = 8
- query_top_k = 10 or 20
- proof timeout = fixed
- model max tokens = fixed
- temperature/top_p fixed

Systems:
A. compiler_only
B. compiler_plus_standard_query
C. compiler_plus_graph_query

Optional:
D. compiler_plus_graph_query_plus_ppr_fusion
only if existing retrieval tool supports it and it is clearly marked experimental.

Ensure A/B/C use identical model sampling and compiler budgets.

Save:
artifacts/minif2f_qwen_tool_eval/protocol.json

## Phase 3: Smoke evaluation

Run:
- 5 problems
- 4 samples each
- A/B/C

Verify:
- model invocation works
- tool calls work
- compiler results are parsed
- no sorry/admit accepted
- artifacts are written

Save:
artifacts/minif2f_qwen_tool_eval/smoke_summary.json

## Phase 4: Staged validation

Run on valid split only.

Stages:
1. valid_20_pass16
2. valid_50_pass32
3. valid_full_pass128 if runtime permits

Report:
- pass@1/8/16/32/64/128 as applicable
- solved theorem names
- first success sample index
- compiler calls
- query calls
- timeout rate
- retrieved lemma usage
- standard vs graph rescued/lost

Use this phase to tune:
- prompt
- query_top_k
- max_query_calls
- max_compiler_calls
- decoding config

Do not use test split here.

Save:
artifacts/minif2f_qwen_tool_eval/valid_summary.json

## Phase 5: Freeze config

After validation, write:
artifacts/minif2f_qwen_tool_eval/frozen_test_config.json

Include:
- model
- decoding config
- prompt template
- tool budgets
- retrieval settings
- Lean/Mathlib version
- timeouts
- random seeds
- hardware

No further tuning after this point.

## Phase 6: Test pass@128

Run on test split.

Systems:
A. compiler_only
B. compiler_plus_standard_query
C. compiler_plus_graph_query

For each theorem:
- run 128 independent attempts
- success if any attempt compiles
- record all proof attempts or enough metadata to reproduce
- record first successful proof

Metrics:
- pass@1
- pass@8
- pass@16
- pass@32
- pass@64
- pass@128
- paired rescue/loss:
  graph vs standard
  standard vs compiler_only
- bootstrap CI
- compiler/query call statistics

Save:
artifacts/minif2f_qwen_tool_eval/test_summary.json
artifacts/minif2f_qwen_tool_eval/test_per_problem.jsonl
artifacts/minif2f_qwen_tool_eval/successful_proofs/

## Phase 7: Analysis

Analyze:
1. Does retrieval improve over compiler-only?
2. Does graph retrieval improve over standard retrieval?
3. Which problems are rescued by graph?
4. Which problems are lost by graph?
5. Are successful proofs actually using retrieved lemmas?
6. Does graph help more on algebra/number theory/inequality categories if labels exist?
7. Does query count correlate with success?
8. Are failures due to syntax, missing lemmas, tactic failure, timeout, or wrong proof plan?

Save:
artifacts/minif2f_qwen_tool_eval/error_analysis.json
artifacts/minif2f_qwen_tool_eval/report.md

## Tests

Add tests for:
- pass@k computation
- compiler result parsing
- sorry/admit rejection
- query tool schema
- trajectory logging
- per-problem aggregation
- paired rescue/loss computation

Run:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

## Success criteria

Minimum success:
- benchmark/model audit complete
- tool wrappers smoke pass
- 5-problem smoke complete

Strong success:
- valid_50_pass32 complete
- frozen test config written

Excellent success:
- test pass@128 complete for A/B/C
- graph vs standard comparison reported with CIs

## Final response requirements

Report:
1. MiniF2F version/split
2. Lean/Mathlib version
3. model identity
4. systems evaluated
5. tool budgets
6. pass@k metrics
7. graph vs standard delta
8. retrieval vs no-retrieval delta
9. solved/rescued/lost problem lists
10. successful proof artifact path
11. tests run
12. remaining blockers

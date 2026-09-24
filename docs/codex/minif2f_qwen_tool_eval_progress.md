# MiniF2F Qwen Tool Evaluation Progress

## 2026-07-23 - Runtime environments migrated to shared NFS

The paused evaluation's runtime environments were copied to shared storage for
cross-machine use:

- `/data2/Simpson/envs/lean_graph_search` for the evaluation runner and local
  retrieval service;
- `/data2/Simpson/envs/lean_graph_search_vllm` for Qwen3.6-27B vLLM;
- `/data2/Simpson/envs/elan_lean4_v4.28.0-rc1` for exact Lean 4.28.0-rc1 and
  Lake.

All three are expanded for direct NFS execution and also have compressed
archives. The Python environments passed `pip check`, critical imports, CUDA
visibility, CLI entry-point checks, and residual old-prefix audits. The Lean
and Lake binaries execute directly from NFS. No model server or evaluation was
started. Checksums, rebuild metadata, validation details, and use instructions
are recorded in `/data2/Simpson/envs/MINIF2F_ENV_MANIFEST_20260723.json` and
`/data2/Simpson/envs/README_MINIF2F_MIGRATION.md`.

## 2026-07-23 - Paused for machine migration

The active `valid_20_pass16` run was paused before completion so the work can
move to another machine. All evaluator, vLLM, and retrieval processes were
stopped, and physical GPUs 0--3 each reported 0 MiB allocated at the final
audit. The unrelated pre-existing tmux session named `0` was left untouched.

The resumable validation store contains 148 completed rows under protocol hash
`968298dcd90bcc9081c0ee6ce0a9141b9eb9583fc667f1c2b5f0fbeaee225dcd`:

- 57 compiler-only rows;
- 50 standard-query rows;
- 41 graph-query rows;
- 25 successful rows, 20 attempt timeouts, 76 stagnation terminations, and 27
  model-stopped-unsolved rows;
- no infrastructure failures;
- no completed validation summary, so partial prefix statistics are not final
  metrics.

The MiniF2F test split remains untouched. The full migration record, required
assets, path/fingerprint warning, and exact resume command are in
`artifacts/minif2f_qwen_tool_eval_top50_unlimited_ctx262k_stagnation3_20260723/PAUSE_CHECKPOINT_20260723.json`.

The worktree has substantial uncommitted implementation changes. Migration must
copy the exact dirty worktree in addition to the artifact directory; restoring
only Git HEAD is insufficient. Preserve the absolute path layout where
possible, because changing path-bearing protocol inputs or source fingerprints
will produce a different protocol hash and prevent exact reuse of the 148 rows.

## 2026-07-23 - Top-50 unlimited-loop stagnation checkpoint

Frozen runtime inputs for the current validation line:

- Qwen3.6-27B on physical GPUs `0,1` through vLLM.
- Local LeanSearch retrieval on physical GPUs `2,3`.
- Three systems: compiler-only, standard search, and graph search.
- Query results visible to the model: top 50 complete declaration records.
- `max_query_calls_per_attempt=null` and
  `max_compiler_calls_per_attempt=null`.
- `attempt_timeout_s=1200`, `compiler_timeout_s=60`, and model context
  `262144`.
- Structured dep-only graph, `graph_expand_m=200`, semantic kNN disabled,
  and rank fusion disabled.

The superseded validation root is
`artifacts/minif2f_qwen_tool_eval_top50_unlimited_ctx262k_t1200_final2_20260723`.
It was cancelled before any test-split access because repeated identical proof
repairs caused many attempts to consume the entire 1200-second wall-clock
budget.

The replacement protocol adds
`stagnation_repeat_limit=3`. An attempt now terminates as a normal unsolved
sample after three consecutive compiler calls have the same proof and the same
deterministic `proof` or `rejected` result. A different proof or diagnostic
resets the counter. Timeout, resource, configuration, and infrastructure
failures never count as stagnation. Tool-call count limits remain disabled.
Transient timeout/resource compiler outcomes are no longer memoized by the
per-attempt compiler cache.

Verification:

- Focused trajectory suite: 35 tests passed.
- Full suite: 384 tests passed, 17 environment-dependent tests skipped.
- `compileall` passed.
- `git diff --check` passed.
- Real compiler/standard-search/graph-search tool smoke passed.
- Replacement protocol hash:
  `968298dcd90bcc9081c0ee6ce0a9141b9eb9583fc667f1c2b5f0fbeaee225dcd`.

Counterfactual audit of the cancelled 88-row `valid_20_pass16` prefix:

- 57 rows reached the old attempt timeout.
- 41 rows would have reached the new stagnation threshold.
- 40 of the 57 old timeout rows would have terminated through stagnation.
- The affected rows consumed 48,884 seconds in the superseded run.
- Their average compiler-call position at the new threshold was 7.0 versus
  11.3 total compiler calls in the old trajectories.

Current artifact root:
`artifacts/minif2f_qwen_tool_eval_top50_unlimited_ctx262k_stagnation3_20260723`.
The new protocol, runtime attestation, and tool smoke are present. The
three-system smoke stage is running. Validation and test results from the old
fingerprint must not be reused. The MiniF2F test split remains untouched.

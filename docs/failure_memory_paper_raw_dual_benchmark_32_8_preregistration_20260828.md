# Failure Memory only: paper-raw dual-benchmark 32+8 preregistration

Date corrected and frozen: 2026-08-28.

## Valid comparison

This run is a one-factor ablation against the completed no-Memory 32+8
experiments:

- MathlibMPR-Prop baseline manifests: the 20260811 main cells plus the selected
  adaptive LeanSearch and Graph reasoning cells completed on 20260813/14;
- FATE-H baseline manifest: the full five-cell 20260819 experiment.

The baseline proof protocol is retained as `paper_raw`.  The original
`PROVER_INIT`/`PROVER_REFLECT` prompts are used and the compiler accepts the
same Lean-complete, sorry-free candidates as the baseline.  In particular,
there is no strict immutable-prefix/suffix gate and no pre-compiler rejection
of newly introduced declarations.  Such successes remain in the paper score
and are excluded only by the separately reported corrected audit.

## Sole mechanism change

Enable the earlier single-trajectory `free_failure_memory` controller with
repeat threshold 2, at most 3 states in its compact summary, exact deterministic
failure blocking, and duplicate-query reuse by formal state.  Its prompt
summary is part of the Memory treatment itself; no unrelated proof-integrity
prompt guidance is added.

All remaining fields match the baselines: Gemini 3.1 Pro Preview custom tools,
HIGH, 65,536 output tokens, provider-default temperature, no web; 40 total
proof-stage model calls, 8 query actions, 32 compiler attempts; five queries per
action, top-50 per query; adaptive reasoning with two branches, search/filter
50/50, output top-100 and big-loop 3; dep-only Graph Search with PPR z-score
weight 0.005; parallelism 3.

Run MathlibMPR-Prop 50 first and FATE-H 100 second, with five cells in the order
no retrieval, LeanSearch Standard, Graph Standard, LeanSearch Reasoning
Adaptive, Graph Reasoning Adaptive.  Use new empty output directories and do
not reuse the superseded strict run.

Report paper pass@8/16/32, independently corrected pass@8/16/32, exact API cost,
and Failure Memory event counts.  Raw/corrected differences are expected and
must not be treated as an audit failure.

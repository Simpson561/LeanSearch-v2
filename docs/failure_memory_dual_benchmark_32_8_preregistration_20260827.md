# Failure Memory dual-benchmark 32+8 preregistration

Date frozen: 2026-08-27.

## Change under test

The only proof-search mechanism added to the established 32+8 five-cell
protocol is the earlier single-trajectory `free_failure_memory` controller:

- deterministic Lean failure states are summarized from the normalized error,
  unresolved goals, local context, failed tactic/declarations and nearby code;
- after the same formal state occurs twice, the next reflection receives a
  compact `DEAD_END_REPEATED` summary and is told to change the failed action;
- an exact candidate with a cached deterministic failure is rejected without
  another Lean compiler call;
- identical normalized queries in the same proof/error state reuse cached
  retrieval results;
- the memory is advisory and never chooses a route or proof repair method;
  complete rewrites remain in one ordinary conversation trajectory.

The frozen parameters are the earlier values: repeat threshold 2, at most 3
states in the prompt summary, exact-failure blocking enabled and per-state query
deduplication enabled.

## Shared protocol

- Gemini 3.1 Pro Preview custom tools, HIGH thinking, 65,536 output tokens,
  provider-default temperature, no web search.
- Per problem: at most 40 proof-stage model calls, 8 query actions and 32 actual
  compiler calls. A memory-blocked exact duplicate consumes its prover model
  call but not compiler budget.
- A query action generates 5 queries and each non-duplicate query retrieves
  top-50. Query/retrieval calls do not consume pass@k.
- Benchmarks run sequentially: MathlibMPR-Prop (50), then FATE-H (100).
- Five cells run sequentially within each benchmark: no retrieval, LeanSearch
  Standard, Graph Standard, LeanSearch Reasoning Adaptive and Graph Reasoning
  Adaptive.
- Reasoning prefetch remains separate from the 40-call proof-stage budget and
  is fully included in API cost. Retrieval, graph and reasoning parameters are
  unchanged from the prior 32+8 run.

The corrected compiler/prompt contract is retained: MathlibMPR's unique target
`sorry` is represented as immutable prefix + generated proof body + immutable
suffix; FATE-H has an empty suffix. Proof escapes are rejected before Lean and
returned as tool feedback, so they cannot end a trajectory as successful.

## Metrics and audit

Report pass@8, pass@16 and pass@32 under both the compiler-success and corrected
independent-audit definitions, plus exact response-telemetry API cost at each
cutoff. Under the strict compiler gate the two scores must match; a difference
is an audit failure. Also report Failure Memory observations, repeated-state
prompts, exact actions blocked and duplicate queries suppressed.

All outputs use new empty directories. No result from the superseded query-31
run or any earlier 32+8 run is reused.

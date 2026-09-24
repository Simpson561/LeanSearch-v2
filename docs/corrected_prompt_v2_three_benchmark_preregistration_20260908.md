# Corrected Prompt v2: three-benchmark preregistration

Date frozen: 2026-09-08, before any paid call in this experiment.

## Research question

Under a sound proof contract that prevents statement rewriting and trusted-code
escapes before Lean compilation, how do No Retrieval, LeanSearch v2 Standard,
Graph Search Standard, LeanSearch v2 Reasoning, and Graph Search Reasoning
compare on FATE-H, MathlibMPR-Prop, and the two Lean-IMO-Bench sets?

The prompt/interface change was motivated by earlier benchmark trajectories,
so this is an iterative benchmark-engineering evaluation rather than an
untouched held-out estimate.  No prompt or configuration will be changed after
the new benchmark outcomes are observed.

## Frozen prompt treatment

- `strict_integrity=true` uses Corrected Prompt v2.
- The model returns only tactic commands belonging inside the existing
  `:= by`; the host assembles the immutable benchmark prefix and suffix.
- One redundant outer `by` wrapper is normalized.  No proof term, tactic, or
  declaration is otherwise rewritten by the host.
- Top-level helpers and proof escapes are rejected before Lean.  The prompt
  explicitly directs the model to express useful helpers as local `have`,
  `suffices`, or `let` statements.
- Reflection shows the failed tactic body, exact Lean/integrity feedback,
  retrieval evidence, and the immutable source contract once.
- The paper-raw prompt path is unchanged.  It is not part of this new matrix.

## Frozen benchmark matrix

Four data slices are run without Failure Memory so the corrected prompt is the
only proof-control treatment relative to the no-Memory system definitions:

- MathlibMPR-Prop: 50 problems;
- FATE-H: 100 problems;
- Lean-IMO-Bench Basic: 30 problems;
- Lean-IMO-Bench Advanced: 30 problems.

Each slice contains five systems: No Retrieval, LeanSearch v2 Standard, Graph
Search Standard, LeanSearch v2 Reasoning Adaptive, and Graph Search Reasoning
Adaptive.  This is 20 cells and 1,050 problem trajectories in total.

## Frozen budgets and retrieval

- At most 32 compiler candidates per problem: round 0 plus reflections 1..31.
- `max_query_calls=32`; dynamic-retrieval systems may query before every
  reflection attempt, hence at most 31 query actions are reachable.
- At most 63 proof-stage model calls: 32 prover calls plus 31 query-generator
  calls.  Retrieval and query generation do not consume pass@k.
- Each query action emits five queries; each query retrieves top-50.
- Reasoning prefetch is separately budgeted and fully costed: two branches,
  search/filter 50/50, output top-100, big loop 3. Adaptive reasoning may also
  use the per-reflection query schedule above.
- Graph uses the frozen dep-only graph, initial 50, expansion 200, final 100,
  Qwen reranking plus PPR z-score fusion at weight 0.005.
- Gemini 3.1 Pro Preview custom tools, HIGH thinking, 65,536 output tokens, no
  web search, and no explicit temperature override at the provider boundary.

## Execution and reporting

- Two identical two-GPU retrieval services cover GPUs 0-1 and 2-3 behind the
  byte-preserving least-active load balancer.
- Four benchmark runners execute concurrently at four problem trajectories per
  runner.  Paid calls are never silently discarded on a restart; drain files
  allow active trajectories to finish before admission stops.
- Report progress at each new 10-problem boundary within a cell, completion,
  retry/anomaly, or required intervention. Polling starts at 90 seconds and may
  grow to 30 minutes while authoritative state remains healthy.
- Primary metrics are sound pass@8, pass@16, and pass@32. Under the strict gate,
  raw compiler success and corrected success must be identical.
- Cost is reported at pass@32. Within each benchmark slice, system cost is also
  normalized to that slice's No Retrieval cost (`1.00x`) and shown as an
  absolute increment.
- Every successful record is recompiled in a fresh Lean audit before the final
  table. Any strict/raw disagreement, missing problem, budget violation,
  telemetry failure, or unexpected recompilation failure fails the audit.

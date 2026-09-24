# Proof transport and runner fixes

The invalidated Corrected Prompt v2 experiment remains stopped. No paid API
calls or benchmark restarts were used for these repairs.

## Repairs

- Strict code extraction preserves first-line indentation and trims only
  boundary newlines. The fenced-block regex no longer consumes indentation
  across blank lines after the opening fence.
- Assembly removes common indentation before any first-line stripping.
  Optional outer `by` normalization preserves nested tactic structure.
- Reflection-body extraction removes common indentation from all lines,
  preserving relative indentation and assembly round trips.
- Assembly adds a newline before a same-line immutable suffix, preventing a
  model's trailing line comment from swallowing the suffix.
- Compiler feedback reads LeanInteract's `start_pos` (with a legacy fallback)
  and reports line and column. These locations also make Failure Memory's
  existing source-context lookup usable instead of falling back to the tail.
- A runner drained before dispatch no longer calls `asyncio.wait` with an
  empty set of tasks.
- The experiment runner rejects an output root marked `INVALIDATED.md` before
  writing a manifest or creating model clients. The transport contract is
  versioned `host_assembled_tactic_body_v3_indent_preserved`; verifier source
  hashes are now included in manifests.

## Validation

Regression coverage includes unindented, two-space, and four-space bodies;
blank fence lines; optional outer `by`; branching bullets; local `have`;
multiline tactics; and reflection round trips. Real Lean tests use the existing
`external/Mathlib4` project and the production `_prove_call` path with fixed
local response fixtures. Six assembled proofs compile successfully; an
intentional unknown-identifier error verifies actual line/column feedback.

Related tests cover strict integrity, Failure Memory, call budgets, usage
telemetry, graph retrieval dispatch, reasoning budgets and filtering, draining,
and invalidated-run refusal. Test results are recorded at
`artifacts/bugfix_validation_20260908.xml`.

No prompt wording or benchmark scoring convention was changed by this repair.
The existing reflection cutoff includes round zero plus rounds through k;
retrieval does not consume k. The 32-compiler-call configuration has 31
reachable reflection queries after the initial proof. Memory's duplicate-proof
blocks consume model calls but not compiler calls, as in the existing protocol.
These are explicit current protocol choices, not silently changed here.

Passing these checks establishes the tested transport behavior, not an accuracy
improvement or the absence of every possible defect. All scores from the
invalidated run remain excluded from valid comparisons.

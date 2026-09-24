# FATE-H Failure Memory analyzer audit correction

## Observation

At the 30-row Graph checkpoint, the scoring analyzer reported two audit
failures even though both selected trajectories were marked normal and
telemetry-valid.  The affected rows were `Problem_13` and `Problem_28`.

## Cause

The old audit required the multiset of successful prover-call `proof_round`
values to equal the compiler-attempt rounds.  That invariant is correct for the
no-Memory baseline but not for the preregistered Failure Memory treatment.

With `block_exact_failed_proofs=true` and
`exact_block_does_not_consume_compiler_budget=true`, a prover response that is
an exact known failure is durably recorded as a model call and as a
`failure_memory_action_blocked` event, but it is intentionally not sent to the
compiler and therefore creates no compiler-attempt row.

The observed excess prover-call counts exactly matched the durable blocked
events:

- `Problem_13`: 32 prover calls, 31 compiler attempts, 1 blocked action.
- `Problem_28`: 33 prover calls, 7 compiler attempts, 26 blocked actions.

## Correction

The analyzer now checks the exact multiset identity

`prover rounds = compiler-attempt rounds + Failure Memory blocked-action rounds`

and separately requires `prevented_repeated_actions` to equal the number of
durable blocked-action events.  Cost accounting is unchanged: every paid prover
call remains included at its recorded proof round.

## Regression checks

- Current Failure Memory FATE-H checkpoint: all populated cells pass audit.
- Completed no-Memory FATE-H baseline: all five cells still pass audit.

This is an analysis/audit correction only.  No prompt, compiler tool, model,
retrieval method, budget, selected trajectory, success label, or API event was
changed.

# Corrected Prompt v2: confirmed indentation corruption

Status: REFINE. Stop scheduling new trajectories; drain existing trajectories.
All original results and costs are retained. Do not use this run to estimate
the effect of the new prompt, retrieval, or Failure Memory.

## Reproduced defect

`extract_lean_code()` strips the leading indentation of the first code line.
`assemble_generated_proof_body()` also calls `generated.strip()` before
`textwrap.dedent()`. Subsequent lines keep their indentation. Host assembly
then adds two spaces to every line, producing inconsistent tactic indentation.
`extract_generated_proof_body()` uses `.strip()` too, so the reflection prompt
can present a newly malformed body even when the previous full source was
correctly indented.

Local Lean REPL reproduction used the existing `external/Mathlib4` project,
`LeanInteractVerifier(auto_build_project=False)`, and no paid model calls.

The original candidate compiled successfully:

```lean
import Mathlib
example : True ∧ True := by
  constructor
  · trivial
  · trivial
```

Passing its indented tactic body through the production fenced-code extractor
and host assembler produced:

```lean
import Mathlib
example : True ∧ True := by
  constructor
    · trivial
    · trivial
```

The latter failed with unsolved goals and
`unexpected token '·'; expected command`.
Extracting and reassembling the original valid full source was also not an
identity operation.

## Observed footprint

Snapshot of the eight No Retrieval cells when the issue was investigated:
286 completed trajectories, 8,304 recorded attempts. 6,059 attempts (73.0%)
contained `expected command` in their error text. This is a symptom count,
not a causal attribution of every one of these failures to the host defect.
Provider telemetry stores usage but not the original unprocessed response,
so the saved assembled proof alone cannot establish original model whitespace
for every attempt. Actual run records exhibit the same malformed indentation.

The pre-launch tests did not cover the indented-body path end to end. A
reflection extraction assertion even expected first-line-only whitespace
removal. Passing those tests and a one-line Lean smoke test did not establish
multiline tactic fidelity.

## Operational response and next steps

Drain requests were written for all eight runners. Runners retain in-flight
trajectories and paid calls, but stop admitting new problems and subsequent
systems once the current trajectories finish. Services remain available while
draining. The goal is not complete.

Required repair: preserve indentation at fenced-code extraction, normalize
common indentation before stripping, and preserve relative indentation when
extracting reflection bodies. Verify unindented/indented bodies, local `have`,
bullets, optional `by`, and round-trip assembly using actual Lean compilation.
Record repaired runs separately from this incident run. Merely recompiling
final candidates cannot reconstruct reflection trajectories affected by wrong
compiler feedback.

The defect is confirmed, but the causal share of the score decline and the
effect of prompt wording alone remain unmeasured. Prior interpretations that
these results demonstrate model inability or a Memory effect are withdrawn.

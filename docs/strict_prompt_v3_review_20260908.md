# Strict prompt v3 review

Prompt version: `strict_v3_1_contextual_body_repair`.
This revision follows the indentation transport repair. No benchmark API calls
were made and the invalidated experiment remains stopped.

## Findings and changes

| Previous wording or omission | Revision |
| --- | --- |
| Broad prohibition on assuming anything that implies the goal | Distinguish unproved extra assumptions from legitimate binder introduction, cases, induction, contradiction, and proved local helpers |
| Repeated integrity prohibitions with little constructive guidance | Consolidate restrictions and explicitly allow local `have`, `suffices`, quantified helpers, `classical`, and existing automation |
| Reflection gives generic repair instructions | Prioritize causal syntax/scope errors, then distinguish argument/type/coercion issues, missing declarations, redundant tactics, and unsolved goals |
| Search results can anchor the route | Check result types and hypotheses; facts outside search results remain available; reasoning sketches may be revised |
| Memory can read as a ban on a tactic or lemma | Treat each record as evidence about a failed application; corrected uses remain legitimate; retain useful proof structure |
| Query prompt equates unknown identifiers with absent library declarations | Distinguish local names, namespaces, syntax fallout and library names; search for the precise mathematical obligation with actual assumptions |
| Body format leaves full replacement implicit | Require the whole replacement body, including helpers and branches, with consistent relative indentation |
| Integrity-tool feedback still requested a copied prefix and suffix | Make the tool and prover agree that the model returns only a replacement tactic body |
| Reflection query context repeated the entire assembled source | Keep the formal target once and show the failed tactic body separately |

These are clarity and consistency improvements inferred from the prompt and
tool contract. The invalidated benchmark scores do not establish their effects
on accuracy, nor a causal effect of Memory or retrieval.

## Scope and checks

The strict initial and reflection prover templates, strict Memory guidance,
and strict reflection query template are revised. All five systems share the
same strict prover templates, with Memory guidance present only when enabled.
The paper-raw templates and their routing are preserved. Compiler rules,
retrieval budgets, scoring, and Memory's blocking/cache algorithms are unchanged.

87 local tests passed, including real Lean transport tests and strict-versus-raw
prompt routing. Test output: `artifacts/strict_prompt_v3_validation_20260908.xml`.
The final wording clarification distinguishes host structural checks from
Lean's proof checking. Local tests establish integration and formatting;
model response quality needs a separately authorized evaluation. A comparison
of wording should use the repaired transport for both prompt versions.

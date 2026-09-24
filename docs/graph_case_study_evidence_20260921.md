# Graph Retrieval Case Studies: Evidence Audit

## Executive conclusion

The current experiments support one strong mechanistic claim and two weaker
end-to-end claims.

1. **MathlibQR provides direct evidence that dependency-graph expansion
   improves retrieval.** Every newly recalled gold declaration is a
   graph-only candidate reached from a semantically retrieved API declaration.
2. **MathlibMPR shows a small end-to-end Covered improvement, but the current
   data do not attribute it to graph expansion.** Under fixed-query replay,
   Standard and Graph produce identical evaluation metrics; the observed
   full-run difference is therefore confounded by stochastic query generation,
   filtering, and branch selection.
3. **Several proving trajectories are substantially faster, solve additional
   problems, and cost less with Graph retrieval.** These are valid outcome case
   studies. They are not yet causal retrieval case studies because exact-query
   replay usually recovers the same key lemmas in Standard search.

## 1. Retrieval case study

### 1.1 MathlibQR: direct graph-expansion mechanism

The 810-query MathlibQR evaluation compares the same embedding retriever and
reranker with and without dependency-graph expansion.

| Metric | Standard | Graph | Difference | Paired graph rescues | Paired losses |
|---|---:|---:|---:|---:|---:|
| Recall@10 | 76.54% | 79.38% | +2.84 pp | 23 | 0 |
| Recall@50 | 82.10% | 89.88% | +7.78 pp | 63 | 0 |
| Recall@100 | 82.72% | 94.69% | +11.98 pp | 97 | 0 |

The paired bootstrap 95% confidence intervals for the absolute recall gains are
[1.73, 4.07] pp at 10, [5.93, 9.63] pp at 50, and [9.75, 14.20] pp at 100.
All 23/63/97 rescued gold declarations at cutoffs 10/50/100 are labeled
`graph_only`; none belongs to the original semantic candidate pool.

This is not merely a larger-candidate-pool effect. With approximately matched
candidate budgets, `LG50_g200` reaches Recall@50/100 of 92.47%/95.19%, whereas
retrieving 200 semantic candidates without graph expansion (`L200`) reaches
84.69%/85.80%. The graph advantage is +7.78/+9.38 pp.

The recurring mechanism is **API-to-object recovery**. Natural-language
queries often retrieve constructors, projections, or characteristic theorems
of a concept, while missing the underlying structure itself. A dependency edge
from the API declaration to its defining type inserts that structure into the
candidate set; the reranker then places it near the top.

| Query | Gold declaration | Standard rank | Graph rank | One-hop dependency witness |
|---|---|---:|---:|---|
| “category equipped to do homotopy theory à la Quillen” | `HomotopicalAlgebra.ModelCategory` | >100 | 1 | `ModelCategory.mk' → ModelCategory` |
| ground set with bases/independents satisfying exchange and maximality | `Matroid` | >100 | 2 | `Matroid.mk → Matroid` |
| family of morphisms between functors commuting with morphism action | `CategoryTheory.NatTrans` | >100 | 3 | `NatTrans.mk → NatTrans` |
| “a structure-preserving map between categories” | `CategoryTheory.Functor` | >100 | 4 | `Functor.mk → Functor` |
| sigma-additive set function valued in a topological additive monoid | `MeasureTheory.VectorMeasure` | >100 | 2 | `VectorMeasure.mk → VectorMeasure` |

For example, the natural-transformation query retrieves `NatTrans.mk`,
`NatTrans.naturality`, and `NatTrans.naturality'` semantically. The dependency
graph exposes their common defining object, `CategoryTheory.NatTrans`, which is
absent from Standard's top 100 and becomes rank 3 after graph-aware reranking.
This example directly connects the added correct item to the expansion path.

This particular edge is a **type-reference edge**: `NatTrans.mk` has an empty
`valueReferences` field, while its elaborated type returns
`CategoryTheory.NatTrans`. This is useful because constructors and API members
usually have richer, query-matching descriptions than the terse parent
declaration. Type expansion converts an API hit into a candidate for the
underlying mathematical object. The base artifact is not entirely type-only:
its 4,528,330 dependency edges comprise 4,202,635 `typeReferences` edges and
325,695 non-theorem `valueReferences` edges, merged under the `dep` label.

The theorem-proof `valueReferences` channel was also evaluated separately. A
leak-safe `proof_dep` artifact adds 2,476,919 theorem/Prop proof-body edges. On
276 fixed MathlibMPR queries, adding these edges at weight 1 with graph-fusion
weight 0.005 leaves Recall and Covered unchanged at 5 and 10 and slightly
reduces the query-level metrics at larger cutoffs. Only one of 276 queries gains
a new graph-only gold premise in the top-100 candidate pool. Four-query RRF
Covered@100 increases by one problem (36.23% to 37.68%), but the effect is not
broad or present at smaller cutoffs. Thus value references remain promising for
proof search, but naive undifferentiated inclusion adds substantially more
noise than useful premises.

### 1.2 MathlibMPR: observed Covered gain, but no graph-expansion attribution

On the 69-problem Gemini 3.1 Pro (high), two-branch, filter-30 run, Graph has
higher Covered at every reported cutoff:

| Metric | Standard | Graph | Difference |
|---|---:|---:|---:|
| Covered@5 | 20.29% | 24.64% | +4.35 pp |
| Covered@10 | 28.99% | 31.88% | +2.90 pp |
| Covered@20/30/50 | 36.23% | 37.68% | +1.45 pp |

At cutoff 50, there are five Graph-only covered problems
(`006`, `027`, `046`, `049`, `073`) and four Standard-only covered problems
(`016`, `024`, `032`, `035`). Thus the aggregate gain is one problem.

However, a controlled replay freezes 1,295 queries from 35 problems and sends
each exact query to both retrievers. Standard and Graph have identical Recall
and Covered at every evaluated cutoff. Their top-5 and top-10 rankings are
exactly identical for all 1,295 queries; even at top 100, exact order agrees on
99.38% of queries and mean set overlap is 99.99%. The estimated retriever effect
on all replayed metrics is zero.

Accordingly, the defensible paper claim is:

> Graph improves MathlibQR through identifiable dependency expansion. On
> MathlibMPR, Graph obtains a small end-to-end Covered gain, but fixed-query
> replay indicates that the gain comes from different stochastic reasoning and
> query trajectories rather than a measurable change in retrieval for the same
> queries.

## 2. Proving case studies

### 2.1 Faster successful trajectory: `mathlibmpr_034`

Both systems prove the theorem, but Graph succeeds after 5 reflection rounds
and costs $2.52, compared with 16 rounds and $8.33 for Standard. The Graph
trajectory searches directly for the prime-ideal membership disjunction,
`IsPrime.ne_top`, membership in `minimalPrimes`, and `mul_smul`, then uses these
facts in the final proof.

An exact-query replay shows small head-rank improvements for two lemmas actually
used by the proof:

- `Ideal.IsPrime.mem_or_mem`: rank 3 to rank 2;
- `Ideal.IsPrime.ne_top`: rank 2 to rank 1.

The top-50 sets nevertheless overlap in 48--50 of 50 results for the five final
queries. This case therefore demonstrates a much better Graph proving
trajectory and slight promotion of useful premises, but it does not establish
that those one-position changes caused the eleven-round reduction.

### 2.2 Additional proving ability

Several no-memory trajectories are solved by Graph while Standard exhausts all
31 reflection rounds:

| Problem | Standard | Graph | Standard cost | Graph cost |
|---|---|---|---:|---:|
| `mathlibmpr_050` | fail at 31 | success at 20 | $16.73 | $11.91 |
| `mathlibmpr_051` | fail at 31 | success at 13 | $10.21 | $6.35 |
| `FATE-H Problem_88` | fail at 31 | success at 8 | $16.74 | $4.03 |
| `FATE-H Problem_100` | fail at 31 | success at 13 | $14.81 | $6.85 |
| `PB-Basic-006` | fail at 31 | success at 10 | $20.44 | $6.65 |

These examples establish **end-to-end ability gains**: under the same model and
proof budget, Graph reaches a compiler-accepted proof that Standard does not.
They should not be described as proofs of a graph-only-premise mechanism. For
`mathlibmpr_051` and `FATE-H Problem_88`, replaying the decisive queries shows
that the key lemmas have the same ranks in Standard and Graph. The different
proof strategies are therefore compatible with ordinary sampling variation or
trajectory amplification after small prompt differences.

## 3. Cost case study

Let one proof attempt denote the initial attempt or one subsequent
query--reflection--compile cycle. For a trajectory with final reflection index
`r`, the number of proof attempts is `r + 1`. Total API cost decomposes as

\[
C = A \times \bar c,
\]

where `A` is the number of proof attempts and `\bar c` is average API cost per
attempt, including the associated query-generation call where applicable.

The following paired successes show reductions in both factors:

| Problem | Attempts, Standard → Graph | Cost/attempt, Standard → Graph | Total cost, Standard → Graph |
|---|---:|---:|---:|
| `mathlibmpr_034` | 17 → 6 (-64.7%) | $0.490 → $0.420 (-14.2%) | $8.33 → $2.52 (-69.7%) |
| `FATE-H Problem_12` | 29 → 6 (-79.3%) | $0.510 → $0.417 (-18.2%) | $14.79 → $2.50 (-83.1%) |
| `mathlibmpr_037` (memory on) | 32 → 6 (-81.3%) | $0.470 → $0.465 (-1.0%) | $15.03 → $2.79 (-81.4%) |
| `PB-Basic-020` (memory on) | 16 → 2 (-87.5%) | $0.482 → $0.339 (-29.6%) | $7.71 → $0.68 (-91.2%) |

The reduction in average attempt cost is not an intrinsic property of graph
search. Retrieval runs locally and is not part of the model API bill; both
systems expose the same top-50-per-query premise budget to the prover. A lower
API price per attempt arises only when the induced model trajectory consumes
fewer input/output tokens. The single-run examples above observe that effect,
but they do not isolate graph evidence as its cause.

The aggregate results reinforce this qualification:

| Setting, 210 problems | Standard pass@32 | Graph pass@32 | Attempts change | Cost/attempt change | Total cost change |
|---|---:|---:|---:|---:|---:|
| Memory off | 64.76% | 65.71% | -1.24% | -0.72% | -1.95% ($1,525.68 → $1,495.96) |
| Memory on | 63.81% | 63.33% | +1.64% | -1.47% | +0.14% ($1,551.38 → $1,553.62) |

Thus, Graph reduces cost in the no-memory aggregate and in several striking
paired cases, but the effect is not universal under memory.

## Recommended paper wording

> Dependency-graph augmentation yields a clear retrieval mechanism on
> MathlibQR: semantic search often retrieves an object's constructor or API
> members while missing the object declaration itself, and one-hop dependency
> expansion recovers the missing declaration. All 97 Recall@100 rescues are
> graph-only candidates, increasing Recall@100 from 82.72% to 94.69%. In
> end-to-end proving, Graph also produces several substantially shorter and
> cheaper successful trajectories, including problems on which Standard
> exhausts the 32-attempt budget. These proving examples establish outcome
> gains rather than causal attribution: fixed-query audits show that many key
> premises remain available to both retrievers, so repeated controlled
> swap-and-ablate experiments are required to separate graph evidence from
> stochastic trajectory effects.

## Experiment needed for a causal proving claim

For each proposed proving case, freeze the theorem, current proof, compiler
error, and five queries. Compare Standard and Graph top-50 results under the
same prover seeds with multiple repetitions. Log each returned declaration's
source and graph path, then run a dropout intervention removing graph-only
declarations. A proving mechanism is supported only when a graph-only or
materially promoted declaration is used in the accepted proof and removing it
reduces success rate or increases rounds/cost.

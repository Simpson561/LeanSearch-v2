# MathlibQR Fair810 Benchmark Scores

Generated on 2026-06-27 from local artifact JSON files. This file focuses on
full MathlibQR fair810 benchmark scores, not stage_5 or stage_50 smoke runs.

Important interpretation notes:

- The LeanSearch v2 paper row is a reported reference row, not a rerun from this
  repository.
- The paper reports `nDCG@1`, `nDCG@5`, `nDCG@10`, `Recall@10`, `Recall@50`,
  and `Recall@100`; it does not report `nDCG@50`.
- The cached public endpoint was requested with `num_results=100`, but returned
  exactly 50 candidates per query. Endpoint-baseline `Recall@100` is therefore
  an available-depth metric capped at endpoint top50.
- Local runs used local cuVS, local Qwen3 models, physical GPU5, no local
  FastAPI server, and no public endpoint calls.

## Main Paper, Endpoint-Seed, And Local Systems

### Settings

| ID | System | Setting | Candidate seed | Graph setting | Reranker | Final depth | Source artifact |
|---|---|---|---|---|---|---:|---|
| Paper | LeanSearch v2 paper standard reference | Original paper Table-style standard retrieval reference | Paper-reported standard system | None | Paper system | N/A | `artifacts/mathlibqr_ndcg50_budget/ndcg50_summary.json` |
| A | `public_order_baseline` | Cached public endpoint order | Endpoint requested 100, actual 50 | None | Public endpoint order | 50 available | `artifacts/mathlibqr_standard_paper_aligned/summary.json` |
| B | `local_rerank_endpoint_top50` | Endpoint top50 reranked locally | Endpoint requested 100, actual 50 | None | `/data2/yihan/models/Qwen3-Reranker-8B` | 50 available | `artifacts/mathlibqr_standard_paper_aligned/summary.json` |
| C | `local_rerank_dep_only` | Endpoint top50 plus dep-only graph union | Endpoint actual top50 | dep-only Jixia, `graph_expand_m=200` | `/data2/yihan/models/Qwen3-Reranker-8B` | 100 | `artifacts/mathlibqr_standard_paper_aligned/summary.json` |
| D | `local_rerank_semantic_only` | Endpoint top50 plus semantic kNN graph union | Endpoint actual top50 | semantic kNN, `graph_expand_m=200` | `/data2/yihan/models/Qwen3-Reranker-8B` | 100 | `artifacts/mathlibqr_standard_paper_aligned/summary.json` |
| E | `local_rerank_dep_semantic` | Endpoint top50 plus dep-only and semantic kNN graph union | Endpoint actual top50 | dep-only + semantic kNN, `graph_expand_m=200` | `/data2/yihan/models/Qwen3-Reranker-8B` | 100 | `artifacts/mathlibqr_standard_paper_aligned/summary.json` |
| L | `local_paper_style_standard` | Local paper-style standard reproduction | local cuVS top100 from Qwen3 query embedding | None | `/data2/yihan/models/Qwen3-Reranker-8B` | 100 | `artifacts/mathlibqr_ndcg50_budget/ndcg50_summary.json` |
| LG | `local_paper_style_standard_dep_only_graph` | Local paper-style dep-only graph rerank | local cuVS top100 from Qwen3 query embedding | dep-only Jixia, `graph_expand_m=200` | `/data2/yihan/models/Qwen3-Reranker-8B` | 100 | `artifacts/mathlibqr_ndcg50_budget/ndcg50_summary.json` |

### Scores

| ID | nDCG@1 | nDCG@5 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paper | 0.470 | 0.601 | 0.623 | N/A | 0.780 | 0.847 | 0.858 |
| A | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.5786553455733076 | 0.7407407407407407 | 0.782716049382716 | 0.782716049382716 |
| B | 0.4691358024691358 | 0.5901852447517381 | 0.6062083443978155 | 0.6159396593946778 | 0.7432098765432099 | 0.782716049382716 | 0.782716049382716 |
| C | 0.47530864197530864 | 0.607976741844735 | 0.6309056774844872 | 0.6597074319557046 | 0.7950617283950617 | 0.9246913580246914 | 0.9543209876543209 |
| D | 0.47160493827160493 | 0.5960370315346449 | 0.6167923476761981 | 0.6357405903173907 | 0.7679012345679013 | 0.8493827160493828 | 0.8666666666666667 |
| E | 0.4728395061728395 | 0.6042949919198042 | 0.6279421026496855 | 0.6514041084284355 | 0.7925925925925926 | 0.8950617283950617 | 0.937037037037037 |
| L | 0.47160493827160493 | 0.5964465678902185 | 0.6164897740971484 | 0.6297177218349248 | 0.7654320987654321 | 0.8209876543209876 | 0.8271604938271605 |
| LG | 0.4728395061728395 | 0.6044420087670207 | 0.6288468980056123 | 0.6525717032174666 | 0.7938271604938272 | 0.8987654320987655 | 0.9469135802469136 |

### Main Deltas

| Delta | nDCG@1 | nDCG@5 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| C - B | 0.006172839506172867 | 0.01779149709299699 | 0.02469733308667177 | 0.04376777256102682 | 0.051851851851851816 | 0.14197530864197538 | 0.17160493827160495 |
| LG - L | 0.0012345679012345512 | 0.007995440876802151 | 0.012357123908463885 | 0.0228539813825418 | 0.02839506172839512 | 0.07777777777777783 | 0.11975308641975313 |
| E - C | -0.002469135802469158 | -0.003681749924930814 | -0.0029635748348016966 | -0.008303323527269096 | -0.0024691358024691024 | -0.029629629629629672 | -0.01728395061728394 |

## Candidate-Budget Fairness

Full fair810 artifact: `artifacts/mathlibqr_ndcg50_budget/candidate_budget_summary.json`.

| System | Candidate seed | Graph setting | Avg candidates before rerank | P95 candidates | Avg graph PPR s | Avg rerank s | nDCG@1 | nDCG@5 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L50 | local cuVS top50 | None | 50.0 | 50.0 | N/A | 4.075519931463548 | 0.4654320987654321 | 0.5891027912002439 | 0.6046726613752884 | 0.6144039763721507 | 0.7432098765432099 | 0.782716049382716 | 0.782716049382716 |
| L100 | local cuVS top100 | None | 100.0 | 100.0 | N/A | 0.6538448404382776 | 0.47160493827160493 | 0.5964465678902185 | 0.6164897740971484 | 0.6297177218349248 | 0.7654320987654321 | 0.8209876543209876 | 0.8271604938271605 |
| L200 | local cuVS top200 | None | 200.0 | 200.0 | N/A | 2.2959636131922405 | 0.47160493827160493 | 0.6017263153144861 | 0.6226417574313103 | 0.6385829805150165 | 0.7790123456790123 | 0.8469135802469135 | 0.8580246913580247 |
| LG50_g200 | local cuVS top50 | dep-only Jixia, `graph_expand_m=200` | 197.31604938271605 | 200.0 | 0.15475833857500995 | 4.075519931463548 | 0.47160493827160493 | 0.6074874200986632 | 0.6303734260477426 | 0.6588470709846844 | 0.7962962962962963 | 0.9246913580246914 | 0.9518518518518518 |
| LG100_g200 | local cuVS top100 | dep-only Jixia, `graph_expand_m=200` | 205.76296296296297 | 230.0 | 0.14975685160837054 | 0.6538448404382776 | 0.4728395061728395 | 0.6044420087670207 | 0.6288468980056123 | 0.6525717032174666 | 0.7938271604938272 | 0.8987654320987655 | 0.9469135802469136 |
| LG100_g500 | local cuVS top100 | dep-only Jixia, `graph_expand_m=500` | 489.4049382716049 | 500.0 | 0.16923173474676814 | 5.526103308171402 | 0.47160493827160493 | 0.6067619293558512 | 0.6302517673411191 | 0.6546066499958334 | 0.7975308641975308 | 0.9049382716049382 | 0.9530864197530864 |
| LG200_g200 | local cuVS top200 | dep-only Jixia, `graph_expand_m=200` | 293.1469135802469 | 333.0 | 0.15170360376805436 | 2.2959636131922405 | 0.4728395061728395 | 0.6050109553412807 | 0.6287188166027261 | 0.6516106829977147 | 0.7938271604938272 | 0.8938271604938272 | 0.9333333333333333 |

Candidate-budget decision: `LG50_g200` beats or matches `L200` on the primary
criteria while using comparable rerank depth.

| Delta | nDCG@10 | nDCG@50 | Recall@50 | Recall@100 |
|---|---:|---:|---:|---:|
| LG50_g200 - L50 | 0.02570076467245419 | 0.04444309461253371 | 0.14197530864197538 | 0.16913580246913584 |
| LG50_g200 - L200 | 0.0077316686164322634 | 0.020264090469667928 | 0.07777777777777783 | 0.09382716049382711 |
| LG100_g200 - L100 | 0.012357123908463885 | 0.0228539813825418 | 0.07777777777777783 | 0.11975308641975313 |
| LG100_g500 - L100 | 0.01376199324397065 | 0.024888928160908597 | 0.08395061728395059 | 0.12592592592592589 |

## Graph Expansion Sweep

Full fair810 artifact: `artifacts/mathlibqr_ndcg50_budget/graph_budget_sweep.json`.
The seed pool is local cuVS top50. Smaller sweep points were cache-hot, so use
the cache-miss column when reading runtime.

| graph_expand_m | Avg union | P95 union | Cache misses scored | Avg graph PPR s | Avg rerank s | nDCG@1 | nDCG@5 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 75.85185185185185 | 84.0 | 0 | 0.14754256584026196 | 0.00009381329571759259 | 0.4691358024691358 | 0.6047118572302912 | 0.6270782584434168 | 0.6538660843886017 | 0.7913580246913581 | 0.9123456790123456 | 0.9259259259259259 |
| 100 | 104.39506172839506 | 118.0 | 0 | 0.14811259581718916 | 0.00012610871114848571 | 0.4703703703703704 | 0.6055054076758438 | 0.6290400829742656 | 0.6572779533503657 | 0.7962962962962963 | 0.9246913580246914 | 0.9444444444444444 |
| 200 | 197.31604938271605 | 200.0 | 147079 | 0.15475833857500995 | 4.075519931463548 | 0.47160493827160493 | 0.6074874200986632 | 0.6303734260477426 | 0.6588470709846844 | 0.7962962962962963 | 0.9246913580246914 | 0.9518518518518518 |
| 500 | 455.7320987654321 | 500.0 | 68337 | 0.16036629882859596 | 1.8262913639162794 | 0.47160493827160493 | 0.6069388643680027 | 0.6298795227948789 | 0.6583534442109221 | 0.7962962962962963 | 0.9246913580246914 | 0.9543209876543209 |
| 1000 | 773.7864197530864 | 1000.0 | 250119 | 0.1730695515503118 | 6.6923070804572395 | 0.47160493827160493 | 0.6069388643680027 | 0.6298795227948789 | 0.6578517444784667 | 0.7962962962962963 | 0.9222222222222223 | 0.9530864197530864 |

Recommended local reranked default: local cuVS top50 seed,
`graph_expand_m=200`, dep-only Jixia graph, Qwen3 reranker, `final_top_k=100`.

## Cap-Aware Public Endpoint Graph Scores Without Local Reranking

These rows use cached public endpoint top50 responses and graph postprocessing
without local reranking. They are useful for interpreting endpoint cap effects,
not for the recommended local reranked configuration.

| Mode | Row | Setting | nDCG@1 | nDCG@5 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| replace_tail_preserve_top10 | baseline | endpoint requested 100, actual top50 | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.5786553455733076 | 0.7407407407407407 | 0.782716049382716 | 0.782716049382716 |
| replace_tail_preserve_top10 | graph_augment | preserve endpoint top10, graph can enter ranks 11-100 | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.6049316913467353 | 0.7407407407407407 | 0.9037037037037037 | 0.9320987654320988 |
| append_only_preserve_top50 | baseline | endpoint requested 100, actual top50 | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.5786553455733076 | 0.7407407407407407 | 0.782716049382716 | 0.782716049382716 |
| append_only_preserve_top50 | graph_augment | preserve endpoint top50, fill ranks 51-100 with graph-only candidates | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.5786553455733076 | 0.7407407407407407 | 0.782716049382716 | 0.9320987654320988 |

## No-Reranker Semantic kNN Ablation

Artifact: `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/summary.json`.
All rows preserve the endpoint top10 and use cap-aware endpoint-top50 seeds.

| System | Graph setting | nDCG@1 | nDCG@5 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dep_only | dep-only Jixia | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.579170685090293 | 0.7407407407407407 | 0.7876543209876543 | 0.8814814814814815 |
| dep_only_semantic_directed_w001 | dep-only + directed semantic kNN, weight 0.01 | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.5789735770057648 | 0.7407407407407407 | 0.7864197530864198 | 0.8567901234567902 |
| dep_only_semantic_directed_w005 | dep-only + directed semantic kNN, weight 0.05 | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.5788074527068975 | 0.7407407407407407 | 0.7851851851851852 | 0.8691358024691358 |
| dep_only_semantic_mutual_w001 | dep-only + mutual semantic kNN, weight 0.01 | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.5788140715203913 | 0.7407407407407407 | 0.7864197530864198 | 0.8481481481481481 |
| dep_only_semantic_mutual_w005 | dep-only + mutual semantic kNN, weight 0.05 | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.5788550367515106 | 0.7407407407407407 | 0.7864197530864198 | 0.8530864197530864 |
| semantic_knn_directed_k16 | directed semantic kNN only | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.5773341294637845 | 0.7407407407407407 | 0.782716049382716 | 0.8037037037037037 |
| semantic_knn_mutual_k16 | mutual semantic kNN only | 0.4012345679012346 | 0.5452435133415555 | 0.5681532094908057 | 0.5777228847539777 | 0.7407407407407407 | 0.782716049382716 | 0.8333333333333334 |

Semantic kNN is not recommended as the default. It did not improve over the
dep-only graph on the primary reranked or no-reranker criteria.


# Failure Memory ablation: corrected no-Memory reference

This reference freezes the no-Memory side of the ablation under the same
post-hoc corrected definition used by `scripts/analyze_query31_five_cells.py`:

1. the recorded attempt is a raw Lean success at or before the cutoff;
2. the current benchmark contract validator accepts the exact immutable prefix
   and suffix; and
3. the proof contains no forbidden proof escape hatch.

The old final report's `no_escape` field only applied condition 3 and therefore
must not be used as the corrected baseline for this experiment. All recorded
successful proofs in these old selected cells were independently recompiled in
the prior audit. Old rows do not contain per-call event telemetry, so only the
full selected-cell cost is comparable; no baseline cost-at-8/16 reconstruction
is claimed here.

## MathlibMPR-Prop, no Memory, 32+8

| Cell | raw @8/@16/@32 | corrected @8/@16/@32 | full API cost | requests |
|---|---:|---:|---:|---:|
| No Retrieval | 14 / 17 / 23 | 11 / 12 / 14 | $298.940028 | 1,127 |
| LeanSearch Standard | 29 / 35 / 37 | 24 / 28 / 30 | $224.382212 | 932 |
| Graph Standard | 33 / 38 / 39 | 25 / 30 / 30 | $182.818254 | 822 |
| LeanSearch Reasoning | 34 / 37 / 37 | 31 / 32 / 32 | $305.650888 | 2,916 |
| Graph Reasoning | 31 / 35 / 37 | 26 / 30 / 31 | $330.671170 | 3,121 |

## Provenance

- No Retrieval, LeanSearch Standard, Graph Standard:
  `artifacts/mathlibmpr_prop_gemini31pro_high_a2_table3_20260811`
- LeanSearch Reasoning:
  `artifacts/mathlibmpr_prop_gemini31pro_high_a2_table3_paper_reasoning_lean_corrected_20260814`
- Graph Reasoning:
  `artifacts/mathlibmpr_prop_gemini31pro_high_a2_table3_paper_reasoning_graph_20260814`
- Contract and forbidden-keyword implementation:
  `scripts/audit_fate_h_gemini31pro_table3.py`


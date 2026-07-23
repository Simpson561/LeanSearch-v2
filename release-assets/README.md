<!-- SPDX-License-Identifier: MIT -->
# Bundled graph artifact

`jixia_merged_graph_dep_only_mathlib-v4.28.0-rc1.tar.zst` contains the
dependency-only declaration graph used by the graph retrieval service.

- Mathlib alignment: `v4.28.0-rc1`
- Nodes: 310,579 declarations
- Forward edges: 4,528,330 Jixia `typeReferences`/`valueReferences`
- Retrieval profile: dependency edges only; semantic kNN disabled
- Archive SHA256: recorded in the adjacent `.sha256` file

The archive is intentionally separate from the public cuVS and JSONL corpus.
The deployment bootstrap downloads those public assets and extracts this graph
archive into the canonical bundle layout.

The graph is generated data derived from Mathlib and Jixia outputs. It is not
relicensed by `LICENSE-MIT`; preserve the Apache-2.0 attribution described in
`THIRD_PARTY_NOTICES.md` when redistributing it. The archive itself contains
`ARTIFACT_NOTICE.md`, `PROVENANCE.json`, and `LICENSE-APACHE-2.0.txt`, so those
notices remain present when the archive is distributed independently.

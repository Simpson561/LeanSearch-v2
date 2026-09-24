# Corrected Prompt v2 scope amendment

Date: 2026-09-08. This amendment was received after the no-Memory launcher
attempted startup but before any problem trajectory or paid model result was
recorded. The failed startup was a local argument-validation error and produced
0/1,050 no-Memory records.

## User-directed changes

1. Set `max_query_calls=32`. Round 0 is the initial proof and rounds 1..31 are
   reflections, so all 31 reachable reflection rounds may query once. The
   proof-stage model ceiling remains 63 = 32 prover + 31 reachable query calls.
2. Add the complete Failure Memory treatment. Both Memory-off and Memory-on
   use Corrected Prompt v2; Memory is not allowed to select a route or relax
   proof integrity.
3. Report both compiler-success (paper) and corrected pass@8/16/32. Because the
   strict gate rejects an invalid candidate before Lean, the two tables are
   required to match exactly; any mismatch fails the final audit.

The amended matrix is four benchmark slices x two Memory treatments x five
systems = 40 cells and 2,100 problem trajectories. Cost@32 is normalized within
each benchmark-slice/Memory block to its own No Retrieval cell.

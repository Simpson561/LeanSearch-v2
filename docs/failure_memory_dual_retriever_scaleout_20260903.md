# Failure Memory dual-retriever scale-out record

## Scope

This is an infrastructure-only throughput change during the preregistered
Failure Memory experiment.  It does not change prompts, model settings,
retrieval parameters, per-problem budgets, benchmark rows, or scoring.

## Before the switch

- Experiment runner: outer problem parallelism `3`.
- Retriever endpoint: `http://127.0.0.1:18003`.
- Retriever replica 0: `CUDA_VISIBLE_DEVICES=2,3`, one Qwen3-Embedding-8B
  instance and one Qwen3-Reranker-8B instance.
- The FATE-H Graph cell had 9 normally completed rows when the drain marker was
  created at `2026-09-03 22:33:12 PDT`.
- The drain protocol stopped admission of new problems and allowed all three
  active trajectories to finish normally before restart.
- All three drained trajectories were recorded, leaving 12 normally completed
  Graph rows.  The scale-out launcher started at `2026-09-03 23:31:13 PDT`.

## After the switch

- Retriever replica 0 remains unchanged at `http://127.0.0.1:18003` on GPUs
  `2,3`.
- Retriever replica 1 is identical at `http://127.0.0.1:18004` on GPUs `0,1`.
- A least-active, no-retry reverse proxy listens at
  `http://127.0.0.1:18005` and forwards raw request/response bodies.
- Experiment runner outer problem parallelism is `6`.
- Each retriever replica retains its original request semaphore of `2`.
- The live runner command was inspected after restart and contained the
  intended endpoint, parallelism, `40` model-call budget, `8` query-call
  budget, and `32` compiler-call budget.

## Equivalence checks before experiment traffic

- Both replica health endpoints reported the same loaded retrieval source
  fingerprint and graph configuration.
- One Standard request returned byte-identical JSON on both replicas:
  `12552ca5e801b4f862af871ab92ed4c25d54160d80f02f18bc16dc6c0bd98385`.
- One Graph request returned byte-identical JSON on both replicas:
  `3d07062a57974e021314e5602acf81fa5dcd1a125c1451b7c432ce779fee76cf`.
- Four simultaneous proxy requests were split two per replica and all returned
  byte-identical JSON:
  `e360eb924f393a28f1ea99247c4ad3f20588853ef64ee54ff0c17c7f5c31fa6b`.

## Recorded artifacts

- Experiment config SHA-256:
  `3f35e50f73601c2dcd4288d273e882575be2fe2c97aba2f2bc43b42970c7dd93`.
- Load balancer SHA-256:
  `e26717c6879fe2d28714950235bee39dd815adddb38b3a6f4b0fb05634559d64`.
- Updated launcher SHA-256:
  `875d6a374226622e34711a13bedcc31f90820e073ec55b4f7edac8c8632574db`.
- Validation responses:
  `/tmp/leansearch_dual_service_validation_20260903`.

The proxy does not retry a request after backend admission.  A backend timeout
or transport failure is surfaced to the existing query-tool retry policy, so
the infrastructure layer cannot silently duplicate a retrieval computation.

## Operational note

The old launcher emitted one shell parse error after its drained child had
already exited because the launcher file was edited in place while that old
shell still had it open.  This occurred after all active trajectories had been
recorded and did not start, alter, or discard an experiment trajectory.  The
new launcher was started from the complete updated file and its live child
arguments were verified.  Future live launcher updates should be staged under
a new filename and switched only after the old shell exits.

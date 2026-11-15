# GPU worker scaling

`queue_claim.py` is copied verbatim from ai-marketplace-ai protocol v1 and included in
the worker Docker image. It atomically claims a job and reserves resource capacity.
Completion cannot change an already terminal job. Worker completion includes its claim token.

Drain and stop old pullers before deploying both the AI gateway and worker update. Do not
mix old non-atomic queue consumers with protocol v1. Default `AIMX_RESOURCE_ID=legacy`
retains single-resource admission. After every consumer is upgraded, assign a stable unique
resource ID per physical GPU (shared by processes using the same GPU).

HTTP mode now limits active inference calls with `AIMX_HTTP_CONCURRENCY` (default 1).
Busy requests return 503 rather than loading more jobs into the GPU. Keep the worker
private/authenticated and do not run HTTP and queue runtimes concurrently on one GPU.

This version keeps existing job timeouts. Heartbeats, safe retry/DLQ, per-workload queue
namespaces and model-specific autoscaling still need a coordinated protocol migration.
The Lua protocol expects one Redis primary, not cross-slot Redis Cluster.

Run `python -m pytest tests/test_redis_contract.py tests/test_queue_claim_atomic.py -q`.
The broader worker suite needs Linux shell/symlink support and the optional model test
dependencies; local Windows-only failures are not a GPU-serving benchmark.

# Configurable inference performance

Approved plan: optimize sustained Redis → worker → Triton throughput. One image per client request; only Triton forms batches, on the inner fixed-shape inference model. Keep public singleton JPEG ensemble and per-image outputs. No client batch API or aggregation timer.

## Contract and architecture

Python 3.12+, root uv environment, existing strict checks and optional profile extras. Preserve runtime interfaces and existing defaults. Deployment tooling owns export, benchmarking and artifact effects; adapters own Redis effects; bootstrap owns configuration/composition. Reuse existing import contracts and negative architecture tests. See [architecture record](architecture.json).

All performance parameters are configurable. Reference: YOLO11s 640, first 500 COCO val2017 JPEGs by filename, FP32 baseline and FP16 candidate; p99 <=500 ms, target >=10% sustainable throughput improvement; 30 s warmup and 3 x 60 s measured repetitions. Triton batch sizes 1/2/4/8/16, delays 0/1/2/5 ms, preferred sizes empty; worker image concurrency 8/16/32 and inference concurrency 16/32/64; component instances 1/2; DALI threads 2/4/8 and prefetch 1/2. FP16 baseline-relative detection precision/recall >=99%, same-class IoU >=0.95, confidence difference <=0.02. Preserve preprocessing/NMS thresholds.

## Dependency-aware work

1. Parent: inspect, write/validate architecture plan; establish ownership and interfaces.
2. Serving agent: export/config/CLI settings, batch capacity and singleton contracts; focused tests.
3. Benchmark agent: sustained producer/collector and CLI configuration; timing/accounting/provenance tests. Independent of serving code after agreed configuration ownership.
4. Parent: bounded Redis telemetry pipeline, parity and tuning integration, reference profile, GPU tests, documentation.
5. Parent: inspect integrated diff; quality, integration, GPU/reference measurement, packaging/docs checks. Fresh independent read-only review follows verification; correct and recheck findings.
6. Reconcile architecture acceptance and evidence; task-scoped Conventional Commit only after required checks pass. No push, tags, release objects or deployment.

## Acceptance

Actual Triton statistics must demonstrate batches larger than one. Verify single-image request/result association, original coordinates, mixed JPEG sizes, empty detections, failures and retries. Sustain offered load with concurrent collection; include ingress wait and reject errors, missing results, growing backlog, SLO/memory violations. Record checkpoint/corpus hashes, effective configuration, versions and all unavailable checks. FP16 failing parity cannot be selected. No measured speedup is claimed without baseline/finalist evidence.

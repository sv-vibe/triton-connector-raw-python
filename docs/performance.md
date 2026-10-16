# Configurable inference performance

The worker sends one encoded image in every Triton request. Concurrent requests are bounded by `worker.max_images` and `worker.max_inferences`. The public ensemble remains unbatched (`max_batch_size: 0`, JPEG shape `[1,N]`); DALI produces one preprocessed image. Triton's built-in dynamic batcher combines compatible requests at the inner inference model and returns each result to its original ensemble invocation. Client aggregation, batch timers and multi-image wire formats are not used.

## Serving and precision

Export FP32 and FP16 as separately named variants from the same checkpoint. Keep image dimensions, classes, confidence threshold, NMS IoU and maximum detections fixed when comparing them. The existing converter accepts `--max-batch-size`, `--max-queue-delay-microseconds`, `--preferred-batch-sizes`, and `--instance-count`; see `triton-deploy-tools convert --help` for the full interface. An explicit empty preferred-size list leaves Triton free to choose; omitted API values retain legacy preferred-size defaults, bounded by the maximum.

Dynamic batching requires a dynamic leading model axis. TensorRT export receives an explicit batch capacity and the generated engine's actual I/O, dimensions and optimization profile are inspected before its Triton configuration is published. Ultralytics metadata is removed from the serialized plan passed to Triton. Unsupported or insufficient profiles fail instead of advertising unusable capacity. Inspection requires the optional TensorRT SDK in the export environment.

`build_worker_pipeline` and the `pipeline` CLI expose DALI thread count/prefetch depth and instance counts for preprocessing, NMS, rescaling and classification. Inference instances are configured at export. Instance counts apply to composing models; the ensemble has no instance group. DALI's sample batch remains one. The generator rejects dynamic batching on the ensemble itself.

## Sustained pipeline benchmark

Start your worker and model server with matching stream/model configuration, then run:

```bash
uv run --no-sync triton-deploy-tools benchmark --pipeline \
  --image-dir /path/to/val2017 --model yolo11s_fp32_worker \
  --performance-config examples/performance.yaml \
  --output /path/to/performance.json
```

The [reference configuration](../examples/performance.yaml) contains configurable workload, timing, latency, admission and memory settings. The default corpus is the first 500 image filenames in sorted order; the report records every file's SHA-256. Corrupt, changed or oversized inputs fail explicitly. Connection identity flags override corresponding YAML settings when supplied. The original finite benchmark remains available without `--performance-config`.

Producer and collector run concurrently on separate Redis connections. Latency starts at each scheduled offer, including capacity and ingress waiting, and ends when its correlated output is observed. Every scheduled offer is accounted for as successful, failed, missing or unsubmitted. Warmup is separate; results from previous phases cannot count toward later measurements. Measurements include latency percentiles, submission lateness, wall-time throughput, backlog slope, observed resource peaks and rejection reasons. Throughput is not inferred from the configured offered rate.

`run_performance_benchmark` accepts an async resource observer returning JSON-compatible snapshots. Numeric `rss_bytes` and `gpu_memory_bytes` drive optional memory budgets; a configured budget without its measurement fails acceptance. Nested snapshots can retain Triton statistics. Obtain before/after `batch_stats` for the inner inference model to prove that batches larger than one actually executed; configured batch sizes alone are not evidence.

## Parity and tuning

`compare_detection_parity` requires the exact expected image IDs. It matches detections one-to-one by descending same-class IoU with deterministic ties. The reference defaults require at least 99% baseline-relative precision and recall, matching IoU at least 0.95, and absolute confidence difference at most 0.02. Missing/duplicate images, failed inference and nonfinite detections cannot pass. Reports retain unmatched detection indices and confidence drift. This compares inference behavior against FP32; it is not accuracy against ground truth.

### Diagnosing and evaluating FP16

Use the reference runner with `--mode parity` to compare a fixed corpus without load probes or Redis. It starts an owned server for each precision, retains predictions, matched indices/IoU/coordinate and confidence differences, and records effective thresholds, artifact hashes and server identity. `--precision fp32` selects only the baseline; `--precision fp16` or `both` also runs the FP32 baseline required for comparison. `--image-offset` selects a later lexical slice, with the count taken from `performance.max_images`; missing population entries fail validation.

`parity_by_precision` is an optional mapping from `fp32` or `fp16` to complete `ParityThresholds` values. An absent entry uses the existing `parity` configuration. Both search and final confirmation use this same resolution rule. No permissive FP16 profile is enabled automatically. Keep matching IoU distinct from NMS IoU and inference confidence thresholds.

Add `--annotations /data/annotations/instances_val2017.json` to collect a separate low-threshold prediction set and run official COCO bounding-box evaluation. Install deployment tools with the `evaluation` extra for this mode; it is present in the root development environment. The AP pass uses confidence 0.001, class-agnostic NMS IoU 0.45 and at most 300 predictions per image; COCO evaluates standard maxDets `[1, 10, 100]`. Production pipeline defaults remain confidence 0.25, NMS IoU 0.45 and 300 predictions. `build_worker_pipeline(..., nms=NmsModelConfig(...))` supports explicit detection postprocessing settings for evaluation. Operating-threshold parity and AP have separate artifacts and predictions.

```bash
uv run --no-sync python scripts/benchmark_reference.py \
  --config /data/reference.json --mode parity \
  --annotations /data/annotations/instances_val2017.json \
  --image-offset 500 --output /data/heldout-report.json
```

Configure `performance.max_images: 4500` for this held-out invocation. The approved reference calibration uses the first 500 COCO val2017 images, three repetitions on each supported server profile. `freeze_calibration` in `triton_deploy_tools.benchmarks.calibration` validates the six reports and freezes minimum precision/recall and maximum confidence difference, keeping matching IoU 0.95. Supply the other 4,500 image identities explicitly; overlapping populations, inconsistent artifacts/checkpoints and incomplete evidence are rejected. Freeze limits before viewing held-out results. A failed held-out test remains a rejection, without recalibrating against those images.

An accepted opt-in profile requires complete held-out parity and `FP32 mAP@[0.50:0.95] - FP16 mAP@[0.50:0.95] <= 0.005` on each profile. This is 0.5 percentage points, not 0.5 percent relative loss. Record checkpoint, image and annotation hashes, canonical category mapping, effective postprocessing and evaluator versions. Successful empty predictions remain in the population; failed or missing images cannot be represented as successful empty output. A low AP difference alone does not establish numerical parity.

`accept_fp16_profiles` checks both supported profiles against the frozen calibration. AP evidence must identify the same model artifacts, server image and image bytes as operating parity; only the intentional NMS confidence configuration difference is allowed. Missing provenance and malformed digests fail acceptance. Older reports remain readable, but incomplete AP provenance cannot establish acceptance.

FP16 can change NMS survivors when nearby scores tie or box IoU crosses the suppression threshold. Consequently, matched final detection confidence differences can exceed the differences at corresponding raw model anchors. Diagnose preprocessing, raw outputs and suppression decisions before interpreting a failed final-detection gate or selecting precision-specific limits.

`coordinate_search` evaluates a baseline, then varies one coordinate at a time around the best eligible candidate within a configurable trial budget. Its evaluator owns deployment and measurement. Only complete successful accounting, finite positive throughput, acceptable p99, parity, memory, stable backlog and actual server batching evidence can qualify a candidate. The baseline is retained when no candidate reaches the configured improvement target. The [reference runner](../scripts/benchmark_reference.py) connects these operations with task-owned services and measured load search; see its `--help` and the [reference YAML example](../examples/reference-performance.yaml).

Run the owned-service reference workflow with exported model artifacts and a fixed corpus:

```bash
uv run --no-sync python scripts/benchmark_reference.py \
  --config /path/to/reference-performance.yaml --output /path/to/reference-report.json
```

The runner records hashes of the supplied checkpoint and model artifacts. These hashes identify inputs; linking both exported precisions to the checkpoint requires export evidence. The reference run must retain its export command/configuration and checkpoint hashes.

The command exits zero only when final confirmation meets the improvement target and every acceptance gate. An unmet target returns one and still writes the report, including rejected rates and their reasons.

The reference observer measures the benchmark/worker process and its owned Redis process for `rss_bytes`; it does not include Triton container/backend CPU RSS. GPU memory covers the visible device total, including unrelated GPU allocations. Interpret memory budgets within these recorded scopes.

The runner accepts Docker executable/context and Redis executable overrides. Use the client version matching the chosen Triton profile. It copies supplied artifacts into temporary repositories, uses ephemeral ports and a temporary Redis socket, and cleans up only its own services. Completed benchmark payloads are reclaimed only inside this isolated Redis instance. No production deployment or shared-stream cleanup is performed.

The search includes FP32/FP16, Triton maximum batch sizes and queue delays, worker concurrency, inference instances, and DALI threads/prefetch depth. All ranges and acceptance thresholds are configurable. Every fresh server runs the full fixed parity corpus before timed warmup, including final confirmation; unchanged artifacts do not skip initialization of a new instance pool. Short search probes identify finalists; full baseline/finalist repetitions establish the final comparison. Record unmet targets instead of relaxing thresholds after seeing results.

## Runtime telemetry

`metrics.pipeline_size` bounds the number of metric `XADD` commands per Redis round trip (default 256). This pipelines telemetry only. Each entry still has exactly `component`, `measure`, `ts`, `value`. Failures propagate to the existing bounded retry buffer; ambiguous partial writes may produce duplicate metrics, as with the previous sequential implementation.

## Verification

Use task-owned services and each supported profile's matching client environment. The GPU integration suite covers singleton FP32/FP16 requests, geometry, varied JPEG shapes, empty detections and per-image association under actual dynamic batching. Portable tests cover configuration, export capacity, benchmark accounting, parity and tuning rejection gates. Preserve dated measurements separately from this guide; fixture success alone establishes no YOLO throughput or precision claim.

The [implementation verification record](evidence/2026-10-16-performance-verification.md) contains the reference workload results, rejected configurations, provenance and measurement limits. The [FP16 follow-up](evidence/2026-10-16-metrics-fp16-verification.md) records the causal diagnosis, frozen calibration, held-out parity and annotated accuracy decisions.

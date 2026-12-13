# Redis–Triton workspace reference

Read on demand. Rules that bind every change are in [AGENTS.md](AGENTS.md); the Russian overview is [README.md](README.md).

## Architecture and data flow

- `triton-contracts` (`triton_contracts`): effect-free values, events (`RawMessage`, `ImageEvent`, `ModelTarget`, `RoutingSnapshot`, `StateUpdate`, `ModelResult`, `Metric`), errors and structural ports (`MetricsRecorder`, ...).
- `triton-connector-raw-python` (`triton_connector`), the worker, layered inward: `bootstrap` -> `adapters` -> `application` -> `policy` -> `triton_contracts`.
  - policy: scheduling, immutable routing state, bounded metric aggregation, metric catalog;
  - application: `Worker` orchestration through injected ports;
  - adapters: Redis, Triton gRPC, HTTP, filesystem and observability effects; untyped SDKs are narrowed here;
  - bootstrap: config validation (Pydantic), trusted extension loading, client lifecycle, signal handling, shutdown.
- `triton-deploy-tools` (`triton_deploy_tools`; CLIs `triton-deploy-tools` and alias `triton-model-tools`): export, conversion, model-repository generation, local/served inference, comparison, FiftyOne export, preprocessing verification, benchmarks, stream utilities. Depends only on contracts and the public outcome API (`triton_connector.api`); nothing in the worker depends on it.
- Flow: producer XADDs an image entry -> worker XREADGROUP -> event adapter -> scheduler queue (references only) -> router -> Triton ensemble per selected model (DALI decodes JPEG server-side; the worker never decodes) -> prediction decoders -> one MessagePack outcome per image published atomically with XACK -> metrics records to a separate stream.
- Enforcement: import-linter contracts in `pyproject.toml` (`runtime-layers`, `runtime-no-tools`, `inner-no-sdk`, `runtime-no-export-sdks`) plus `scripts/check_architecture.py` (type-only, literal-dynamic, aliased, relative and transitive forbidden imports, `nvidia.dali`, future annotations, filesystem effects in inner modules), with negative tests in `tests/architecture`. Runtime-computed plugin imports cannot be proven statically; configured factories are trusted bootstrap effects.

## Domain terms

- Alias: a configured model key; `ModelSpec.name` is the served Triton model it maps to.
- Ensemble / `<model>_worker`: generated public Triton model wrapping DALI preprocess + inner inference model + postprocess.
- Inner inference model: the composing model; the only place dynamic batching is configured.
- Side stream / state stream: Redis stream of routing state keyed per image (`state_key_field`); broadcast to every worker.
- Tombstone: side-stream entry whose value is MessagePack nil; deletes a key.
- High-water mark: last side-stream id captured at startup; replay must reach it before intake.
- Lease / session: renewable per-consumer ownership marker; recovery may claim pending work only when the owner's lease is absent.
- Outcome: the single output record for an image; status `completed | partial | error | skipped`.
- Profile: a supported Triton server/client pair (`25.03`, `26.09`).
- Parity: detection agreement of a candidate (FP16, tuned config) against a baseline (FP32) on a fixed corpus.

## Decisions

Current records cover [worker contracts, delivery, routing, telemetry, serving and evaluation](docs/adr/README.md). [Verification and migration plan](docs/current-plan.md)

## Interfaces and contracts

### Input stream

Binary Redis responses; `RawMessage.fields` maps bytes to bytes. Default `EventAdapter` fields (names configurable): `image_bytes` (JPEG bytes; exclusive with nonempty path), `image_path` (UTF-8 path on worker filesystem, read in a thread), `metadata` (MessagePack map, string keys), `timestamp_ms` (ASCII Unix ms; falls back to Redis entry time). All other fields, including non-UTF-8, are preserved. Custom events implement readonly `image_source`, `metadata`, `timestamp_ms`; no required base class.

### Output stream

Single field `data`, MessagePack with binary types: `schema_version: 1`, `source: {stream, entry_id, fields}`, `status`, `results: [{model, version, kind, predictions, error, elapsed_ms}]`, `reason`, `routing_versions: {side stream: last applied id}`, `completed_at_ms`. Detection predictions: `xyxy` (original pixels), `confidence`, `class_id`, `label`. Classification lists every class; optional stable softmax over logits (`classification_logits`). No worker confidence threshold. Success reports served name/version; failure keeps requested alias/version; sibling successes are retained. `triton-connector inspect-output <file>` renders JSON with base64 source fields.

### Routing and side streams

Order: `state_stream` entry for the image's `state_key_field` -> `metadata_routes` (by `metadata_key`) -> `default_targets`. Explicit empty list -> skipped outcome. Missing state falls back unless `require_state: true`. Invalid alias/state -> explicit error. Wire: `{b"key": b"entrance", b"value": msgpack.packb({"models": [...]}, use_bin_type=True)}`. Each worker replays retained entries to the high-water mark, then XREADs. Trimming a key's only update loses it on restart; republish a snapshot before starting workers.

### Extensions

Trusted `module:factory` strings, never chosen from Redis content:

| Key | Methods | Returns |
| --- | --- | --- |
| `plugins.event_adapter` | `decode(RawMessage)` | `ImageEvent` |
| `plugins.router` | `route(ImageEvent, RoutingSnapshot)` | `tuple[ModelTarget(alias, version), ...]` |
| `plugins.state_decoder` | `decode(RawMessage)` | `StateUpdate` |
| `plugins.prediction_decoders.<kind>` | `validate_metadata(spec, metadata)`, `decode(spec, target, output)` | `ModelResult` |

A custom `kind` needs a matching decoder. Router factories may take keyword-only `metrics: MetricsRecorder` (or `**kwargs`) and receive the shared recorder; zero-argument factories still work. Signature is bound before one invocation; a `TypeError` inside the factory propagates, no retry. `validate-config` builds extensions with a standalone recorder and no clients, so factories must be side-effect free. Raise `PermanentError` (terminal) or `RetryableError` (recoverable); other exceptions are reported, not retried. Public API `triton_connector.api`: `encode_outcome`, `decode_outcome`, `async run(config_path, stop=asyncio.Event())` (setting `stop` shuts down without signal handlers). For direct injection compose `Worker` with `triton_contracts.ports`.

### Worker config (YAML, `examples/worker.yaml`)

Top level: `redis_url` (env `TRITON_CONNECTOR_REDIS_URL` overrides, for credentials), `input_stream`, `output_stream`, `metrics_stream`, `group` (shared by copies), `consumer` (unique per copy), `component`, `lease_ttl_ms`, `side_streams`, `max_state_keys`, `models.<alias>` (`name`, `version`, `endpoint`, `kind`, `input_name`, `input_shape`, `output_name`, `output_shape`, `max_batch_size`, `labels`, `classification_logits`, `timeout_s` (default 30, > 0), `detection_coordinates` (only `original_xyxy`)), `routing` (`default_targets`, `metadata_key`, `metadata_routes`, `state_stream`, `state_key_field`, `state_targets_field`, `require_state`), `event` (`jpeg_field`, `path_field`, `metadata_field`, `timestamp_field`), `worker` (`recent_window_ms`, `max_wait_ms`, `max_pending`, `max_images`, `max_inferences`, read/heartbeat/recovery/retry knobs, `drain_timeout_s`), `metrics` (`interval_s`, `max_samples`, `max_series`, `max_buffer`, `pipeline_size`, `triton_metrics_urls`), `plugins`. Authoritative models: `bootstrap/config.py`, `application/worker.py` (`WorkerSettings`), `triton_contracts/models.py` (`ModelSpec`). CLI: `triton-connector validate-config|run --config <yaml>`, `inspect-output <file>`.

### Delivery and scheduling

Consumer group starts at `0-0`. Lua publication checks session and pending owner, writes the outcome, then XACKs; retries reuse the outcome; lost ownership aborts publication. Recent images (30 s) are FIFO; older dispatch newest first. Expiry uses Redis enqueue time (30 min). Capacity 100,000 references evicts expired, then oldest; each gets one skipped outcome with original fields. Priority is per process. Read batches and in-flight images still hold payloads: no total byte limit. Shutdown drains for `drain_timeout_s`; unfinished work stays pending. Input, output and lease keys must share a hash slot under Redis Cluster; shipped config targets standalone Redis. The worker never trims streams.

The deploy-tools E2E and pipeline benchmark collectors read outputs with a private Redis stream cursor positioned before submission. Each run correlates its own input IDs, even when other readers use the same stream. The E2E `--consumer-group` option remains accepted for existing scripts. In `e2e-test --populate-only`, the default is one pass over the sorted images. A positive `--count` writes exactly that many entries, cycling through the directory if needed. `--verify` reads back those entries before exit.


### Metrics

Record = Redis entry on `metrics_stream` (default `metrics`) with exactly `component`, `measure`, `ts` (UTC epoch ms), `value` (finite numeric text). Components: model alias for model metrics, configured `component` (default `triton-connector`) for app metrics, `worker` for process metrics, `metrics` for pipeline self-metrics. `MetricsRecorder`: `increment(component, measure, value=1.0)` (nonnegative lifetime counter), `gauge(...)`, `observe(...)` -> `_count`, `_sum`, `_p50`, `_p95`, `_p99` (nearest rank over last `metrics.max_samples`). Kind change, nonfinite value or negative increment -> `ValueError`. `metrics.max_series` caps pairs (overflow -> `metrics/dropped_series`); `metrics.max_buffer` drops oldest; sampler failures -> `metrics/sample_failures`. Delivery is best effort; partial pipeline retries may duplicate samples.

Built-in catalog source of truth: `packages/triton-connector/src/triton_connector/policy/metric_catalog.py`; emitters reference `catalog.NAME.measure` / `.resolve(value)`. Families: app counters (`received`, `duplicates`, `retries`, `drain_timeouts`, `state_capacity_errors`, `skipped_expired|capacity`, `completed|partial|error|skipped`), app gauges (`pending`, `in_flight`, `oldest_queue_wait_ms`, `state_keys`), app histograms (`state_bootstrap_ms`, `input_read_ms`, `input_fetch_ms`, `image_age_ms`, `redis_wait_ms`, `route_ms`, `image_load_ms`, `processing_ms`, `outcome_write_ms`), per alias (`inference_ms`, `errors`, `completed`), `worker` (`cpu_percent`, `rss_bytes`, `event_loop_delay_ms`), open `triton/{endpoint}/{model}/{version}` (source stats, `{value}_per_second`, `counter_resets`) and `prometheus/{url}/{sorted labels}`, plus `metrics/*` drop and failure counters. Custom metrics use the open API and need no catalog entry; avoid built-in names and histogram suffixes.

### Triton profiles and DALI ensemble

| Profile | Server | Client | Python | Workspace extra |
| --- | --- | --- | --- | --- |
| 25.03 | `25.03-py3` | `tritonclient[grpc]==2.56.*` (NumPy 1.x) | 3.12 | `triton-25-03` |
| 26.09 | `26.09-py3` | `tritonclient[grpc]==2.73.*` | 3.12, 3.13 | `triton-26-09` |

Migration. Replace `pipeline --half` with `--inference-input-dtype fp16 --inference-output-dtype fp16`. In Python pass `inference_input_dtype` and `inference_output_dtype` as `TritonDataType` values. Leave a side unspecified for FP32. The export precision flag on `convert` still controls engine construction. Call `plan_worker_pipeline(name, **options)` to validate and inspect the graph in memory, then `write_worker_pipeline(root, plan)` to write the repository. The convenience API `build_worker_pipeline(root, name, **options)` does both.

Use `build_worker_pipeline` instead of `build_dali_rescale_ensemble_config`, `build_dali_nms_rescale_ensemble_config` or the removed `build_ensemble_directory(rescale_model_name=...)` argument. Combined `convert --dali --rescale` uses the worker graph and the exported tensor names and dtypes. Select the matching `--profile` (default 26.09). Update clients from `*_dali_rescale_ensemble` or `*_dali_nms_rescale_ensemble` to `*_worker`, send only `INPUT_IMAGE` and use the emitted manifest. The graph computes scale and padding internally. Regenerate in a fresh directory to avoid loading stale variants. Standalone components and unscaled DALI pipelines are still available.

Generator: `uv run triton-deploy-tools pipeline --repository-root model_repository --model detector --kind detection --profile 26.09` (classification: `--kind classification --num-classes 1000`). Writes `<model>_worker`, `manifest.json` (matches `ModelSpec`) and `profile.json`; starts no server. Options: `--target-size`, `--inference-input|--inference-output` (defaults `images`/`output0` detection, `input`/`output` classification), `--end2end` (output already `[1,N,6]`; else raw YOLO `[1,4+C,N]` -> NMS), `--inference-input-dtype|--inference-output-dtype fp16|fp32` (each defaults independently to FP32), `--decoder-affine`. Wire: input `UINT8 INPUT_IMAGE` `[1,N]`; detection `FP32 OUTPUT_DETECTIONS` `[N,6]` = x1,y1,x2,y2,confidence,class_id in original pixels; classification `OUTPUT_CLASSIFICATION` `[C]` FP32; native geometry `[1]` on 25.03, `[1,1]` on 26.09. Geometry and public outputs stay FP32.

Copying the manifest into worker YAML: keep its tensor names; `max_batch_size` must match the Triton config; `output_shape` is the complete wire shape including any leading batch dimension (`-1` = dynamic); never infer tensor semantics from output shape. Instance counts apply only to composing models; the generator rejects dynamic batching on the ensemble itself.

DALI: classification decodes RGB, resizes short edge to 256, center-crops 224, CHW, ImageNet normalization; detection letterboxes with half-even resize dims and floored centered padding. Shape math in FLOAT64, antialias off (OpenCV linear parity); classification uses elementwise `dmath.min` (`fn.reductions.min` rejects DOUBLE). Legacy two/three/four-stage builders remain for tensor clients but do not meet the original-pixel contract. `convert` names auxiliaries `<inference>_nms_postprocess` and `<inference>_rescale_postprocess`; YOLO rescaling requires NMS; rescale-only needs an end-to-end export. Batching options on `convert`: `--max-batch-size`, `--max-queue-delay-microseconds`, `--preferred-batch-sizes`, `--instance-count`.

Deploy-tools extras: `export`, `onnx`, `inference`, `visualization`, `dali`, `pipeline`, `evaluation`, `tensorrt11` (`nvidia-modelopt[onnx]>=0.46,<0.47`). Base imports and `--help` load none of them.

### TensorRT 11 export

`convert --format tensorrt --half` with TensorRT 11+: FP32 ONNX -> ModelOpt AutoCast (FP32 I/O) -> strongly typed engine. Older TensorRT keeps the Ultralytics engine path. `--trt-calibration-data` (`.npz`, Polygraphy `.json`, or a directory of `.npz`) and repeatable `--trt-fp32-node <regex>` need TRT 11+, `--format tensorrt` and `--half`. Python: `TensorRTBuildOptions(calibration_data=..., fp32_nodes=(...))`, `triton_deploy_tools.export.tensorrt_build.build_tensorrt_from_onnx` (caller owns `config.pbtxt`). ModelOpt calibration keeps all activations: use a bounded subset (first 64 inputs). Retained per model dir: `source.onnx`, `converted.onnx`, `1/model.plan`, `tensorrt-layers.json`, optional `calibration-data.json`, `tensorrt-build.json`. Calibration tensors are not copied, only hashed: keep them separately to reproduce a build. The manifest binds hashes, SDK versions, precision policy, profile, tensor specs and inspector evidence of FP16 arithmetic kernels (excluding `kgen` casts), so an all-FP32 plan labelled FP16 is rejected; a legacy engine without it needs a rebuild. TensorRT Python SDK is installed separately to match the server.

## Performance and acceptance

- Sustained benchmark: `uv run --no-sync triton-deploy-tools benchmark --pipeline --image-dir <val2017> --model <name>_worker --performance-config examples/performance.yaml --output <report.json>`. Default corpus: first 500 sorted filenames, SHA-256 per image; latency from scheduled offer to correlated output.
- Reference runner: `uv run --no-sync python scripts/benchmark_reference.py --config <yaml> --output <json>` (see `examples/reference-performance.yaml`; also `--docker`, `--docker-context`, `--redis-server`, `--mode parity`, `--precision fp32|fp16|both`, `--image-offset`, `--annotations`). Starts owned Triton containers on ephemeral ports and Redis on a temp socket; replays the full parity corpus on every fresh server; exits 0 only if the >=10% improvement target and every gate pass.
- Confirmation: paired baseline/finalist, 30 s warmup + 3 x 60 s, p99 <= 500 ms, backlog slope <= 0.1 req/s, zero failed/missing/ignored results.
- `coordinate_search` varies one coordinate at a time (precision, max batch, queue delay, worker concurrency, instances, DALI threads/prefetch); candidates need complete accounting, positive throughput, p99, parity, memory, stable backlog and real server batching (before/after `batch_stats` on the inner model), else the baseline stays.
- Parity defaults (`ParityThresholds`): precision and recall >= 0.99, matching IoU >= 0.95, confidence diff <= 0.02. `examples/reference-tensorrt-fp16.yaml`: P/R >= 0.985, IoU 0.95, conf diff <= 0.29224520921707153, absolute COCO bbox mAP loss <= 0.005.
- FP16 acceptance: complete held-out parity and FP32 mAP@[0.50:0.95] - FP16 <= 0.005 on each profile. `freeze_calibration` uses six reports (first 500 val2017 x 3 repetitions x 2 profiles); held-out = remaining 4,500 (`performance.max_images: 4500`, `--image-offset 500`); `accept_fp16_profiles` checks both.
- COCO AP pass: confidence 0.001, class-agnostic NMS IoU 0.45, <= 300 predictions, maxDets [1,10,100], pycocotools (`evaluation` extra). Production NMS: confidence 0.25, IoU 0.45, 300 detections; override via `build_worker_pipeline(..., nms=NmsModelConfig(...))`. AP provenance may differ from operating artifacts only in NMS confidence.
- Memory: reference `rss_bytes` covers benchmark/worker and owned Redis, not Triton; `gpu_memory_bytes` is the whole visible device. A configured budget without its measurement fails.

## Operations

- Install: `uv sync --dev --extra triton-26-09` (or `--extra triton-25-03`); never both; never `triton-25-03` with `tensorrt11`.
- Run: `uv run triton-connector validate-config --config examples/worker.yaml`, then `run`. SIGINT/SIGTERM stops intake and drains.
- Recovery: pending entries are reclaimed after the owner lease expires; never trim or delete pending input payloads; retain full side-stream history or republish a snapshot before restart.
- Packaging: `uv build --all-packages`, then install the wheels in an isolated env outside the tree and check CLI help and bundled templates; a default worker install must not pull Torch, Ultralytics or FiftyOne.
- Tests with services: real-Redis tests (`-m integration`) start an owned `redis-server` on a temp Unix socket (`REDIS_SERVER` overrides the executable). GPU: `RUN_TRITON_GPU=1 uv run pytest tests/integration/test_triton_profiles.py -m gpu -k <25.03|26.09>` (Docker + NVIDIA). Run 25.03 checks with `uv run --no-sync --with 'tritonclient[grpc]==2.56.*' ...`. Deploy-tools service tests: `TRITON_DEPLOY_TEST_SERVICES=1`, `TRITON_DEPLOY_TEST_GRPC_URL`, `TRITON_DEPLOY_TEST_REDIS_URL`, `TRITON_DEPLOY_TEST_REPOSITORY`, `TRITON_DEPLOY_COCO_IMAGES`.
- Endpoint defaults (see the [current verification plan](docs/current-plan.md)): `bootstrap/config.py` Redis localhost, `triton_contracts/models.py` Triton `localhost:8001`, examples use Redis 6379 and Triton 8001/8002; test and benchmark launchers docker-create Triton with dynamic loopback ports.
- Migration provenance: deploy tools came from `triton_model_tools` and `triton_shared_models` (triton-redis-connector at `3aef6ea5a0e4067250fab670a1afea558f4561bb`); `packages/triton-deploy-tools/migration_inventory.json` records source SHA-256, destination and rationale per file; `shared/*` algorithms live in `triton_deploy_tools._algorithms`.

## History

Full pre-compression documents are in git at commit `0477fdf`: `git show 0477fdf:<path>` (list with `git ls-tree -r --name-only 0477fdf`). Removed top-level paths: `docs/` (architecture, deployment, metrics, migration, performance, protocols, quality, `agents/`, `plans/`, `evidence/`), `INFRA_MIGRATION.md`, `.pre-commit-config.yaml`, `scripts/check_metrics_catalog.py`, `tests/architecture/test_metrics_catalog.py`; `AGENTS.md` was rewritten.

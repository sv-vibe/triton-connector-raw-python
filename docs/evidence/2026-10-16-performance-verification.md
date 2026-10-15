# Performance implementation verification — 2026-10-16

This evidence covers the task in [the performance plan](../plans/performance/plan.md). The implementation preserves one JPEG per client inference request and an unbatched public ensemble. Triton alone combines inner-model inference requests. Redis pipelining applies only to telemetry commands.

## Sources and reproducibility

The real workload uses YOLO11s at 640 pixels and the first 500 COCO val2017 JPEG filenames in lexical order. Both ONNX precisions were exported from copies of the same checkpoint. [Export evidence](2026-10-16-performance-export.json) records checkpoint, artifact and configuration hashes and export versions. The source checkpoint and source repository were preserved. The COCO archive came from `https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip`; reference reports retain the selected filenames and every image hash.

Task scratch is `/tmp/triton-performance-20261016`. Raw reference reports, configurations and logs remain there. Tracked reference summaries retain configuration, checkpoint/corpus/artifact hashes, server identity, all rate outcomes, phase accounting, resource peaks, exact inner-model execution/batch counters and parity failures. Each summary identifies its complete raw report by path, byte size and SHA-256 and describes omitted repetitive fields.

Observed GPU: NVIDIA RTX 5090, 32 GB. Reference CPU RSS measures the benchmark/worker and owned Redis processes, excluding Triton container/backend CPU RSS. GPU memory measures the visible device total, including pre-existing allocations. Both limits are explicit in the recorded configuration; these results do not establish a full-container CPU memory budget.

Real model exports and serving measurements used ONNX. TensorRT engine metadata, I/O and optimization-profile inspection passed contract tests with SDK boundary doubles; a real TensorRT export was not run because the export environment lacked that optional SDK. These results therefore make no claim about measured TensorRT engine performance.

## Portable, service and packaging checks

- Final root quality: `uv run --no-sync python scripts/check_quality.py`, exit 0 after the cold-start correction and confirmation-parity serialization. Formatting, Ruff ALL, strict mypy (106 source files), Pyright (zero errors/warnings), Vulture, all four import-linter contracts, AST checks, 135 architecture tests, lock validation and documentation validation passed. The portable suite passed 599 cases with four existing optional DALI skips and 62 integration/GPU cases deselected. Log: `quality-final.log` in task scratch.
- Portable compatibility: `uv run --no-sync --with 'tritonclient[grpc]==2.56.*' python -m pytest -q` on Python 3.12 and `UV_PROJECT_ENVIRONMENT=/tmp/triton-performance-20261016/python313 uv run --no-sync python -m pytest -q` on Python 3.13/client 2.73 each passed 599 cases, with the same four optional skips and 62 deselections. Both exited 0. Logs: `portable-312-256.log` and `portable-313-273.log`. The separate Python 3.13 environment was prepared from the root locked workspace without replacing the root environment.
- Isolated Redis: `uv run --no-sync pytest tests/integration/test_adapters_redis.py -m integration -q`, exit 0, 11 passed. The new metric test verifies bounded pipeline writes, original four-field encoding, explicit wrong-type failure and recovery against a real owned Redis process.
- Composed sustained flow: `uv run --no-sync pytest tests/integration/test_sustained_benchmark.py -m integration -q`, exit 0, one passed. It exercises 24 individual image offers across warmup and two measured phases through a real owned Redis and the composed worker, with complete results and acknowledgments.
- `uv build --all-packages --out-dir /tmp/triton-performance-20261016/dist`, exit 0; all three wheels and source distributions built. Final wheels were installed into a separate environment. Isolated imports, both CLI help commands, bundled DALI templates, new performance/parity/tuning APIs and the binary outcome round trip passed. Torch, Ultralytics, ONNX and TensorRT were absent from the installed runtime environment. All 108 packaged source/resource files were subsequently compared byte-for-byte with the final workspace and matched. Logs: `build-final.log` and `install-final.log`.

The Redis executable and its library path were supplied explicitly from a task test installation. No shared Redis service was used. The four portable skips are optional DALI imports in the client environment; the separate actual GPU tests below executed.

## GPU fixture checks

Both profile runs used task-owned Docker containers and matching client versions. Commands used `RUN_TRITON_GPU=1`, explicit Docker executable/context, and `uv run --no-sync python -m pytest tests/integration/test_triton_profiles.py -m gpu -k PROFILE -q -x`; the 25.03 invocation additionally used `--with 'tritonclient[grpc]==2.56.*'`.

| Profile | Client | Result | Evidence |
| --- | --- | --- | --- |
| 25.03 | 2.56.0 | 15 passed, 15 other-profile cases deselected | [Server/model metadata](2026-10-16-performance-fixture-2503.json), scratch `gpu2503.log` |
| 26.09 | 2.73.0 | 15 passed, 15 other-profile cases deselected | [Server/model metadata](2026-10-16-performance-fixture-2609.json), scratch `gpu2609.log` |

These tests include FP32/FP16 singleton requests, original-image geometry, variable JPEG shapes, empty detections, classification, bytes/path input, metrics and 48 concurrent request/result associations. Inner-model statistics prove actual batches larger than one. Deterministic fixture success alone makes no claim about YOLO fidelity or throughput.

## Initial real-workload result

[Initial 26.09 report summary](2026-10-16-performance-reference-2609-initial.json) records six candidates and full baseline confirmation. The runner returned exit 1 because the improvement target was unmet; this is not recorded as a successful speedup check.

The FP32 baseline sustained 100 offered images/s for a 30-second warmup and three 60-second measured repetitions. All 18,000 measured offers succeeded, with no failed, missing, unsubmitted or ignored results. Aggregate measured throughput was 99.985 images/s and worst repetition p99 was 46.780 ms. Full confirmation was postvalidated with the final shared mandatory gates because this initial process had started before the confirmation-gate correction.

FP16 failed the unchanged parity limits: relative precision 0.988011, recall 0.988360 and maximum matched confidence difference 0.292245. It was rejected. FP32 batch limits 2 and 4 passed fidelity but did not produce larger-than-one batches at the selected sustainable rate. Batch limits 8 and 16 reduced the highest sustainable probed rate to 60 images/s.

Actual larger batches were observed under overload. For example, maximum batch 2 at 150 offered images/s recorded 750 inferences in 415 executions, including 335 multi-image executions. Its p99 of 5,562.62 ms failed the 500 ms limit. The batching mechanism therefore executed, but that configuration was unsuitable for the target workload.

[Initial 25.03 report summary](2026-10-16-performance-reference-2503-initial.json) also records a complete 18,000-request baseline: 99.967 measured images/s and worst repetition p99 123.301 ms. FP16 failed parity (precision 0.987667, recall 0.988713, maximum confidence difference 0.076172). Two component instances sustained a short 110 images/s probe, but measured improvement was 9.998680%, below the unchanged 10% target. At 125 images/s, p99 was 42.201 ms but backlog slope 0.199 requests/s exceeded the 0.1 limit. The runner correctly returned exit 1.

Real YOLO dynamic batching also executed on 25.03 during the 500-image FP32 parity pass with maximum batch 2: the first warmup observation records 500 inferences in 277 executions, including 223 batches of size 2 and 54 batches of size 1. That trial passed parity. This is server execution evidence independent of whether its subsequent offered-load probe qualified.

Initial 25.03 trials 4 and 5 are invalid for performance conclusions. Cached parity predictions skipped initialization on fresh servers, so cold startup entered short probes. Their failures remain in the original report and are explicitly excluded in the tracked summary. The reference runner now replays the full corpus on every fresh server and records fresh confirmation parity.

The [corrected 15-second probe](2026-10-16-performance-reference-2503-short.json) completed all 1,500 baseline requests at 100 images/s, with p99 85.05 ms, but rejected backlog slope 0.18355 requests/s against the unchanged 0.1 limit. Its exit 1 is retained. Earlier full baseline repetitions had passed backlog slopes of approximately -0.0023, 0.0051 and 0.0096 requests/s. The final bounded comparison therefore uses the planned 30-second warmup and 60-second measurement window for probes as well, with one/two instances and rates 100/125/150. Thresholds remain unchanged; full baseline/finalist confirmation still requires three 60-second repetitions. Final acceptance remains in progress, and no target is marked achieved by this checkpoint.

## Long-window 25.03 confirmation

The [corrected long-window report](2026-10-16-performance-reference-2503-final.json) returned exit 1. The three baseline repetitions passed at 100 offered images/s, with worst p99 73.476 ms. The two-instance candidate completed all 22,500 measured offers at 125 images/s, but its repetitions had backlog slopes 0.448, 1.429 and 1.964 requests/s and p99 latencies 300.9, 703.7 and 1,215.5 ms. The last repetition also exceeded the ingress-lateness limit. Its raw throughput increase of 23.6486% is **not an accepted gain**.

Fresh full-corpus parity passed exactly for both baseline and candidate (precision/recall 1, maximum confidence difference 0), and all required identity checks executed. This run demonstrates why a passing one-minute probe cannot replace three-repetition confirmation. The candidate remains rejected; no thresholds were relaxed. The completed 26.09 comparison follows below.

## Long-window 26.09 confirmation

The [corrected 26.09 report](2026-10-16-performance-reference-2609-final.json) returned exit 0 and met every final gate. Both configurations ran a fresh 500-image parity pass, a 30-second warmup and three 60-second measured repetitions. The FP32 baseline used one component instance; the candidate used two. Other candidate settings remained unchanged: inner maximum batch 1, queue delay 0, worker image/inference concurrency 8/16, DALI threads 4 and prefetch depth 2.

| Measurement | Baseline | Candidate |
| --- | ---: | ---: |
| Offered images/s | 100 | 125 |
| Measured images/s | 99.981069 | 124.970851 |
| Successful / offered images | 18,000 / 18,000 | 22,500 / 22,500 |
| Worst repetition p99 | 49.009 ms | 69.004 ms |
| Maximum repetition backlog slope | 0.009535 requests/s | 0.001805 requests/s |
| Observed CPU RSS peak | 207,552,512 bytes | 210,079,744 bytes |
| Observed GPU memory peak | 5,996,806,144 bytes | 6,453,985,280 bytes |

Confirmed throughput improvement was **24.9945%**. Every measured repetition had zero failed, missing, unsubmitted or ignored results; latency, ingress, backlog and resource limits passed. Fresh baseline and candidate parity each compared all 500 images with precision/recall 1 and maximum confidence difference 0. Each candidate repetition recorded 7,500 inner inferences and 7,500 executions. This accepted gain comes from instance concurrency, not larger server batches; actual dynamic batching is established separately by the fixture and initial real-workload evidence above. These results describe the recorded machine, artifacts and offered rates, not a universal optimum.

Raw report SHA-256: `f3435446ce287d61fb7310c2e587761bacd240e21639f49fd62b8bf032aed645`.

The exact 26.09 invocation from the repository root used Python 3.12/client 2.73:

```bash
LD_LIBRARY_PATH=/tmp/triton-adapter-redis/usr/lib/x86_64-linux-gnu \
uv run --no-sync python scripts/benchmark_reference.py \
  --config /tmp/triton-performance-20261016/reference-fixed60-26.09.yaml \
  --output /tmp/triton-performance-20261016/reference-fixed60-26.09.json \
  --docker '/mnt/c/Program Files/Docker/Docker/resources/bin/docker.exe' \
  --docker-context desktop-linux \
  --redis-server /tmp/triton-adapter-redis/usr/bin/redis-server
```

The earlier corrected 25.03 comparison used the corresponding `reference-fixed60-25.03` paths and `uv run --no-sync --with 'tritonclient[grpc]==2.56.*'`. Both summaries retain the full effective YAML configuration and immutable server image identity.

## Direct 25.03 confirmation at 115 images/s

The [direct confirmation report](2026-10-16-performance-reference-2503-direct115.json) returned exit 0. It compares the same two-instance FP32 configuration at 115 offered images/s against the immutable passing baseline from the corrected 25.03 report. There was no preliminary 115 images/s probe. The candidate ran a 30-second warmup and three 60-second measured repetitions.

| Measurement | Historical baseline | Fresh candidate |
| --- | ---: | ---: |
| Offered images/s | 100 | 115 |
| Measured images/s | 99.939862 | 114.971521 |
| Successful / offered images | 18,000 / 18,000 | 20,700 / 20,700 |
| Worst repetition p99 | 73.476 ms | 134.277 ms |
| Maximum repetition backlog slope | 0.012039 requests/s | 0.042243 requests/s |
| Observed CPU RSS peak | 212,463,616 bytes | 210,259,968 bytes |
| Observed GPU memory peak | 5,982,126,080 bytes | 6,267,338,752 bytes |

The shared confirmation gate accepted **15.0407%** improvement. Every candidate repetition completed all 6,900 requests with zero failed, missing, unsubmitted or ignored results and no rejection reasons. Each recorded 6,900 inner inferences and 6,900 executions. Full 500-image parity was freshly rerun for both configurations and passed exactly. The harness verified checkpoint/corpus, artifact hashes, immutable container image and server metadata against the prior report; it verified the baseline report SHA-256 both before and after measurement. No thresholds changed.

**The baseline throughput was not remeasured in this final invocation.** The baseline and candidate timing are time-separated; fresh parity and identity checks do not remove possible time-varying machine effects. This is a scoped comparison against the recorded historical baseline, with a weaker temporal control than the paired 26.09 run. The rejected 125 images/s result remains valid and is not replaced by this lower-rate result.

The tracked summary includes the exact scratch harness source, resolved invocation, client/Python versions, timestamps, configuration, source baseline identity and all retained phase evidence. The harness was executed from the repository root using `PYTHONPATH=.`, the same Redis library/executable overrides as above, and `uv run --no-sync --with 'tritonclient[grpc]==2.56.*'`. It called the unchanged reference runner and shared final acceptance gates. Raw direct report SHA-256: `060e129d874a7d8ed8941b27fa176245a069b676744ba086f6464461edba62b5`; reused baseline report SHA-256: `fb0036e07d5bac3a0ae7689f3754b886bcf59badcd13501c5e33fa808af4289c`.

## Independent review and acceptance

[Independent review](2026-10-16-performance-review.md) accepted the integrated code after reproducing and verifying two benchmark acceptance fixes. A fresh scoped reviewer also accepted the live-run startup correction after final quality checks and seven independently executed regression cases. A final read-only evidence audit accepted all six reference summaries, their transformations, arithmetic, provenance and stated limitations with no remaining findings.

Parent reconciled all 54 modified/added task-owned paths against the architecture record; no unrelated changes, renames or deletions were present. All required checks are recorded as passed. The command `python3 /mnt/wsl/data/nkt/.agents/skills/module-architecture-planning/scripts/validate_architecture.py --record docs/plans/performance/architecture.json --phase acceptance --repo-root .` exited 0. Final documentation links, report source hashes and `git diff --check` passed.

Cleanup confirmed zero containers carrying the task ownership label and no remaining owned benchmark or Redis processes. Shared services were left intact. Raw reports, configurations, logs, exported artifacts and the fixed corpus remain in task scratch as reproducibility material. No tag, push, package publication, release object or deployment is part of this task; its release step is a task-scoped Conventional Commit.

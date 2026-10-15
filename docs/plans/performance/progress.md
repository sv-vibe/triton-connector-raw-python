# Performance implementation ledger

- Repository inspected; initial branch feat/bootstrap clean.
- Approved implementation plan and architecture record created before code edits.
- Serving and benchmark changes are independent; parent owns telemetry, integration, verification and final review.
- Planning gate, implementation, verification, review and acceptance: pending.

## Implementation checkpoint — 2026-10-16

- Architecture planning validator passed before implementation; amended and revalidated when the reference runner was added.
- Serving agent completed export capacity inspection, server scheduler validation, DALI/component settings and CLI wiring. Parent inspected changes; actual FP32/FP16 YOLO ONNX exports succeeded.
- Benchmark agent completed sustained production/collection, complete offer accounting, corpus validation, resource observations and CLI configuration. Parent's isolated Redis/composed-worker check passed.
- Parity/tuning agent completed deterministic same-class comparisons and bounded coordinate search with required evidence gates. Reference service orchestration and real workload measurements remain in progress.
- Parent completed bounded metric pipelines, composition configuration, unit and isolated Redis regression checks, dynamic single-image GPU integration and initial documentation.
- Both matching-client GPU profiles passed 15 cases each. These are deterministic fixture results, not the real YOLO parity/throughput acceptance.
- Three packages built; clean installation outside the source tree passed CLI/import/template/configuration/binary-codec checks with heavy ML SDKs absent.
- Latest portable implementation checkpoint: 566 tests passed, four optional existing tests skipped. Final integrated quality, reference evidence, fresh independent review and architecture acceptance remain pending.

## Integrated review and live measurements — 2026-10-16

- Independent core and integrated reviews found two false-success paths in benchmark acceptance: partial/error-bearing outcomes and final confirmation bypassing accounting gates. Both were reproduced, corrected and regression checked. The integrated reviewer accepted the code after the 595-pass quality checkpoint; evidence is in [the review record](../../evidence/2026-10-16-performance-review.md).
- Initial 26.09 YOLO measurements established a complete 18,000-request FP32 baseline, actual server batches under overload, rejected FP16 fidelity and no eligible improvement in the six-trial batch sweep. [Verification evidence](../../evidence/2026-10-16-performance-verification.md) preserves this negative result.
- The 25.03 run exposed a separate reference startup bug: cached parity results skipped cold initialization on newly started servers. Two affected probes are excluded from performance conclusions. The cache was removed; every fresh server now runs the full fixed corpus, and confirmation rechecks parity before timing. A regression covers repeated identical artifacts and changed confirmation predictions.
- Final corrected instance-count comparisons, compatibility checks, review of the startup correction, architecture acceptance and the task commit remain pending. Acceptance thresholds were not relaxed.

## Final code verification — 2026-10-16

- Source frozen after removing prediction caching, requiring fresh confirmation parity and serializing its report.
- Parent root quality passed: 599 portable tests, 135 architecture cases, all strict static/import/lock/documentation checks. Separate Python 3.12/client 2.56 and Python 3.13/client 2.73 portable runs each passed 599 cases. The same four existing optional DALI skips remain explicit.
- A fresh independent scoped reviewer accepted the startup/confirmation correction, independently ran seven regression cases and found no actionable issue.
- Final wheel contents match all 108 current packaged source/resource files. Build and clean-install checks remain current; only development-script and documentation changes followed the build.
- The 15-second corrected 25.03 baseline probe rejected backlog slope despite complete accounting and acceptable latency. It is preserved as a negative result. The next bounded comparison uses the planned 30-second warmup and 60-second measurement window, unchanged gates, one/two instances and rates 100/125/150. No additional tuning axes or retries are scheduled.
- Live comparison evidence on both profiles, final documentation validation, architecture acceptance and commit remain pending.

## Confirmation findings and bounded follow-up — 2026-10-16

- The 25.03 long-window probes selected two instances at 125 images/s, but three-repetition confirmation rejected the candidate on growing backlog, latency and ingress lateness. All 22,500 requests completed; the raw 23.6486% rate increase is not an accepted speedup. Fresh baseline/candidate parity was exact. The original report is preserved.
- The 26.09 long-window sweep also selected 125 images/s and rejected 150 images/s; its full confirmation is in progress.
- New evidence supports one narrower 25.03 candidate at 115 images/s. A scratch-only direct-confirmation harness will reuse the immutable, passing 18,000-request baseline, verify hashes and server identity, rerun fresh 500-image baseline/candidate parity, and measure the candidate for 30 seconds plus three 60-second repetitions. Shared acceptance gates remain unchanged. The report explicitly labels the baseline as historical and time-separated; it does not claim a newly paired baseline run. Parent inspected the harness before execution. No further 25.03 candidate retry is scheduled.

## Accepted 26.09 measurement — 2026-10-16

- Corrected full confirmation passed on 26.09: one-instance baseline 99.981069 images/s, two-instance candidate 124.970851 images/s, a 24.9945% improvement. Baseline 18,000/18,000 and candidate 22,500/22,500 measured offers succeeded; all final gates passed, with worst candidate p99 69.004 ms. Fresh 500-image parity was exact on both sides. This accepted configuration retains inner maximum batch 1; the gain is from instance concurrency, while separate evidence proves actual Triton dynamic batching.
- Parent and independent read-only evidence reviewer verified raw report identity, summary transformations, arithmetic, exclusions and claim scope. The 25.03 direct 115 images/s confirmation, final evidence audit and architecture acceptance remain pending.

## Final acceptance — 2026-10-16

- The sole direct 25.03 follow-up passed at 114.971521 measured images/s: all 20,700 requests succeeded, worst p99 134.277 ms, all gates passed and fresh 500-image parity was exact. Its 15.0407% improvement is explicitly relative to the immutable earlier baseline; baseline throughput was not remeasured. The rejected 125 images/s result remains preserved. No further runs were performed.
- Independent final evidence review accepted all six reference summaries, raw identities, transformations, arithmetic and provenance. FP16 failures, invalid initial cold-start probes, memory scope, time-separated baseline reuse and unmeasured TensorRT export performance remain explicit.
- Parent reconciled all 54 task-owned paths, verified final documentation/report identities/diff hygiene, and passed the architecture acceptance validator. Required implementation, verification, documentation and review work is complete.
- All task-owned service containers and benchmark/Redis processes are stopped; reproducibility artifacts remain in task scratch. The task release consists of a Conventional Commit only, with no push, tag, release object, package publication or deployment.

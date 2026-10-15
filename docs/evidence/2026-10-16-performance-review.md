# Independent performance review — 2026-10-16

Two native read-only reviewers inspected the task-owned changes independently of implementation. The core review covered runtime telemetry, serving/export, sustained measurement, parity and tuning after parent integration checks. The fresh integrated review additionally covered the reference runner, configuration examples, documentation and executable architecture contracts.

## Findings and corrections

1. The sustained benchmark accepted a partial whole-image outcome when the requested model succeeded. Error checks also used truthiness, so `error=""` could become a successful sample. The reviewer reproduced a false `sustainable=True`. The implementation now requires a completed outcome, exactly one expected-model result and `error is None` for every selected model. Five failing regression scenarios were reproduced before correction, and a valid multi-model success case remains accepted. Existing finite benchmarking was preserved.
2. Final reference confirmation bypassed the accounting gate used during search. The reviewer reproduced `accounting_complete=False` with `confirmed_target_met=True` when ignored outputs were present. Search and confirmation now share `measurement_rejections`; both final measurements must pass all gates. Service-free regressions exercise ignored output and other mandatory gate failures. The independent reviewer reran the original failure path and confirmed rejection on either side of the comparison.

## Live-run correction and fresh scoped review

The actual 25.03 run exposed a separate cold-start issue after the initial code verdict: parity prediction caching skipped initialization of a fresh server when artifact hashes were unchanged. The affected probes are excluded from performance conclusions. Prediction caching was removed; every server runs the full fixed corpus before probes, and final confirmation reruns and records parity before timed warmup. A regression checks repeated identical artifacts, ordering of parity and measurement, and rejection of changed confirmation predictions.

A fresh independent read-only reviewer accepted this correction after the parent's final quality run (599 portable and 135 architecture cases, all strict checks). The reviewer independently ran seven startup/confirmation cases, with 16 unrelated cases deselected, and found no actionable issue. Artifact/corpus/server identity checks, shared final acceptance gates, explicit service ownership and the singleton JPEG wire contract were confirmed. The reviewer started no services and edited no files.

## Final code verdict

**Accepted code; no remaining findings.** The reviewer inspected the integrated changes and the successful parent quality log (595 passing portable tests at that checkpoint, four existing optional skips), reproduced the corrected failure path, and checked export lineage evidence and clarified memory observation scope.

The worker's singleton JPEG request contract and public ensemble outputs remain intact. Only Triton forms inference batches. Typed contracts remain effect-free; the runtime does not import deployment tooling. The reference runner uses the public runtime API and owns its isolated services.

## Explicit evidence limits

Caller-supplied checkpoint and artifact hashes identify inputs but do not independently prove export lineage. This task retains the actual same-checkpoint export evidence. The reference RSS observer covers the benchmark/worker and owned Redis processes, excluding Triton container/backend CPU RSS; GPU memory covers visible device totals. These scopes are explicit in the report and guide.

Code acceptance does not establish a measured YOLO speedup. Live measurements, packaging refresh and architecture acceptance are recorded separately in the task verification evidence.

## Final measurement evidence audit

A fresh read-only audit accepted the final scoped evidence with no remaining findings. It verified all six compact reference summaries against raw SHA-256 identities and their documented transformations, then independently recomputed throughput, latency, backlog, resource and batch-counter claims. The direct 25.03 harness source and reference-runner hashes, immutable historical baseline, checkpoint/corpus/artifact identities, server metadata and fresh 500-image parity were checked.

The reviewer confirmed the scoped 26.09 improvement of 24.9945% and the 25.03 improvement of 15.0407% against its explicitly historical baseline. Initial cold-start exclusions, FP16 fidelity failures, rejection of 25.03 at 125 images/s, memory scope and the lack of measured TensorRT export performance remain explicit. No unsupported general speedup or model-accuracy claim was found. This audit started no tests or services and changed no files.

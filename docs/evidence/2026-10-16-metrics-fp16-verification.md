# Router metrics and FP16 verification — 2026-10-16

This evidence follows the [approved plan](../plans/bootstrap/metrics-fp16/plan.md)
from revision `9403420`. Raw reports, predictions, tensor captures and command
logs are retained in the ignored task directory
`artifacts/metrics-fp16-20261016/`; they are not package assets.

## Implementation

Router factories accepting `metrics=` receive the same bounded recorder used by
the worker and publisher. Zero-argument factories remain supported. Signature
binding precedes a single factory invocation, so an internal `TypeError` is not
retried. The real Redis integration drives a composed custom router and checks
its counter, gauge and histogram records, including the four-field wire format.

Built-in emitters use effect-free metric definitions. The generated
[catalog](../metrics.md) covers finite and open external families. Its read-only
quality gate rejects stale documentation, uncatalogued emissions, wrong kinds
and component drift; explicit `--write` regenerates the catalog.

Precision overrides are opt-in and apply to search, confirmation and parity-only
execution. Strict defaults remain unchanged. COCO evaluation is an optional
deployment-tools dependency. Calibration and acceptance validate complete,
disjoint populations and retain numerical evidence.

## Reproduced FP16 failure and causal investigation

The verified YOLO11s checkpoint SHA256 is
`85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`.
Both exports use 640-pixel input and ONNX opset 17. The first 500 lexical COCO
val2017 image hashes match the earlier reference corpus. Initial Triton 26.09
FP16 parity reproduced precision `0.9880112834978844`, recall
`0.9883597883597883`, and maximum matched confidence difference
`0.29224520921707153`.

Direct stage captures on two worst cases and two controls establish:

- DALI FP16 input equals the FP32 input cast to FP16 exactly. Geometry is
  consistent, and feeding those tensors directly reproduces raw model outputs.
- The local stable, class-agnostic NMS reproduces served NMS exactly; rescaling
  reproduces the final ensemble exactly.
- On `000000002685.jpg`, FP32 anchor 8173 scores `0.928146243`, ahead of
  anchor 8115 at `0.927897990`. FP16 ties both at `0.927734375`; stable ordering
  changes the survivor and suppression of anchor 8134. Correct IoU matching
  then reports a `0.292245209` confidence difference, despite maximum
  same-anchor raw score difference `0.010849774`.
- On `000000039480.jpg`, the IoU between anchors 8271 and 7465 moves from
  `0.451705694` to `0.449857175`, crossing NMS IoU `0.45`. Changed survivors
  produce matched confidence difference `0.078238070`.
- Counterfactual score/box substitution isolates the respective causes.
  Quantizing FP32 raw outputs alone, or using rounded input with FP32 model
  arithmetic, preserves the original survivors on both cases.

These bounded experiments demonstrate discontinuous NMS outcomes following
FP16 model arithmetic. They do not demonstrate a preprocessing, NMS, rescaling
or comparator implementation defect. Those algorithms were preserved. A change
to suppress the observed differences would alter the measured contract.

The official annotation file SHA256 is
`e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f`.
AP inference uses confidence `0.001`, class-agnostic NMS IoU `0.45`, at most 300
predictions per image, and official COCO bbox maxDets `[1, 10, 100]`. Ordinary
parity retains serving confidence `0.25`. The evaluator is pycocotools `2.0.11`.

## Calibration and held-out evaluation

All three repetitions agreed within each server profile:

| Profile | Relative precision | Relative recall | Maximum matched confidence difference |
| --- | ---: | ---: | ---: |
| 26.09 | 0.9880112834978844 | 0.9883597883597883 | 0.29224520921707153 |
| 25.03 | 0.9876673713883016 | 0.9887125220458554 | 0.0761721134185791 |

The frozen limits use minimum precision `0.9876673713883016`, minimum recall
`0.9883597883597883`, maximum confidence difference `0.29224520921707153`,
and matching IoU `0.95`. The frozen evidence SHA256 is
`17144cb40010d3cb71aeaa561a0c2b3040473a29b50fd9ba7c4c69c407594ee5`.
It was written before either held-out run and is checked again during acceptance.
Calibration uses 500 images; the disjoint held-out population contains 4,500.

The 26.09 held-out run completed all 4,500 predictions in each of its four
passes without inference failures. Relative precision is `0.9889879591525682`,
recall `0.9882348461772769`, and maximum matched confidence difference
`0.14725691080093384`. Recall is below the frozen minimum, so parity fails.
FP32 bbox mAP is `0.43988363060383606`, FP16 mAP is `0.4392533901942409`,
and the absolute drop `0.0006302404095951397` passes the `0.005` accuracy gate.
Accuracy passing does not override failed parity.

The 25.03 run also completed all 4,500 predictions in each of its four passes
without inference failures. Relative precision is `0.9891035165923725`, recall
`0.9888397958406339`, and maximum matched confidence difference
`0.14608126878738403`: all frozen parity limits pass. FP32 bbox mAP is
`0.4399238429685933`, FP16 mAP is `0.43926062206993427`, and the absolute
drop `0.000663220898659056` passes the accuracy gate.

The [compact results and raw-artifact manifest](2026-10-16-metrics-fp16-results.json)
retain the calibration summaries, held-out measurements, artifact hashes and
server identities. Final `accept_fp16_profiles` output is `passed: false`,
`accepted_profiles: ["25.03"]`; profile 26.09 has `Held-out parity failed`.
The complete paired-evidence validation command exits zero after checking exact
populations, original image-byte identities, failed-request absence, frozen
limits and consistent acceptance decisions. This successful verification of the
experiment is distinct from FP16 passing on both profiles. No cross-profile
FP16 preset was qualified or enabled, and strict defaults were preserved.

Reproduction uses the retained `run_calibration.py`, `freeze_calibration.py`,
`run_heldout.py` and `accept_and_summarize.py` scripts. The parity CLI runs
`--mode parity` for calibration and adds `--annotations` for held-out scoring;
the 25.03 commands select the matching `tritonclient[grpc]==2.56.*` overlay.
Numerical gate rejection writes a complete report and exits one (26.09);
25.03 held-out execution exits zero. No held-out observation changed calibration.

## Verification status

| Check | Executed result |
| --- | --- |
| `uv run --no-sync python scripts/check_quality.py` | Exit 0; Ruff format/ALL, strict mypy/Pyright, Vulture, four import contracts, AST architecture checks, 154 architecture tests, lock, links and catalog checks pass; portable suite 694 passed, 4 skipped, 63 deselected. |
| Python 3.13.14 / client 2.73.0 full quality runner | Exit 0; 694 passed, 4 skipped, 63 deselected. |
| Python 3.12.13 / client 2.56.0 portable suite | Exit 0; 694 passed, 4 skipped, 63 deselected; NumPy 1.26.4. |
| `pytest tests/integration/test_adapters_redis.py -m integration -q` | 12 passed, no skips, including composed router metric publication. |
| `RUN_TRITON_GPU=1 ... pytest tests/integration/test_triton_profiles.py -m gpu -k 26.09 -q` | 15 passed, 15 other-profile cases deselected; no skips. |
| Matching client 2.56.0, same GPU command with `-k 25.03` | 15 passed, 15 other-profile cases deselected; no skips. |
| `uv build --all-packages` and isolated wheel smoke | All three distributions built; wheel APIs, three CLI help commands and generated model resources passed outside the checkout. Torch, Ultralytics, FiftyOne and pycocotools absent from base installed environment. |

The four portable skips are existing tests in
`test_pipeline_drift_vs_ultralytics.py`: their separate `test_fixtures/images`
directory is absent. They are not reported as passed. Both required owned GPU
profiles and this task's real-model corpus checks run separately. These results
do not establish the unexecuted legacy native-reference tests or a throughput
improvement.

Live tests used task-owned Redis Unix-socket servers and Docker containers with
ephemeral loopback ports. The server image IDs were
`sha256:350820308a0e62efbb22f9d4e5b29c970b7c7a54f7b275674e457e5fd8bab1a5`
(26.09, server 2.73.0) and
`sha256:517c069d37327883715bb548e5db52ebd5bead0faffb9add3f2eb8aa2b81a047`
(25.03, server 2.56.0). Calibration repeats and both precisions used the same
image ID within each profile. The source-model repository/environment and shared
services were preserved. Final ownership checks found no remaining benchmark or
GPU-test containers and no task runner/Redis processes. Temporary wheel and
Python compatibility environments were removed; raw evidence and model/corpus
inputs remain in the ignored artifact directory for reproduction.

## Independent review

The first fresh read-only review returned `fix-first`: AP evidence could identify
different model artifacts, and imported held-out digest values lacked SHA256
validation. Both findings were reproduced and fixed. Shared provenance now binds
all artifacts, server image, precision/profile and image bytes, permitting only
the generated NMS confidence change from `0.25` to `0.001`. Regression tests
cover changed weights, preprocessing, other NMS settings, server, corpus,
missing snapshots and malformed digests. Final parent checks above include these
corrections.

The second fresh read-only reviewer, `final_review` (requested
gpt-6.1-sol/high), returned **ship**, with no findings. It reviewed the complete
source/test/documentation change, final evidence and check logs, and independently
verified all 74 raw artifact sizes/hashes plus the frozen calibration hash. The
review explicitly distinguishes shipping the tooling from qualifying a
cross-profile FP16 preset and retains the four native-reference fixture skips.
The adjacent task architecture record reconciles module ownership, executable
contracts, actual changes and these executed checks before the task commit.
The shared architecture validator passed in acceptance mode, and the final quick
quality/documentation gate passed after reconciliation.

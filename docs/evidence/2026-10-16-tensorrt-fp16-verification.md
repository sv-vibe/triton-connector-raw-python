# Native TensorRT FP16 verification, 2026-10-16

Status: **accepted under the user-revised FP16 tolerance**. Native export and batching work. The original frozen recall gate failed; the user subsequently authorized less strict numerical checks. Rechecking the retained predictions passes the amended precision/recall floor of 0.985 and the unchanged COCO mAP-loss gate. This is a policy amendment after observing results, not a new blind evaluation. No throughput claim is made.

## Change and causal evidence

Triton 26.09 uses TensorRT 11.3.0.99. The legacy Ultralytics export helper depended on removed precision APIs. The new path exports FP32 ONNX, converts its typed graph with ModelOpt, builds a native TensorRT engine and validates retained precision evidence. It keeps the legacy exporter for older TensorRT versions. Worker input/output tensor types are independent of computational precision, and the reference runner accepts FP32 I/O for a manifest-backed FP16 engine.

TensorRT 11 changed inspector tensor fields and compiler layer types. The first native engine compiled successfully but the initial validator rejected its new schema. The corrected parser was verified against the retained report without replacing engine bytes. It recognizes 85 FP16 convolution/correlation kernels and two FP16 matrix-multiplication kernels; generic `kgen` casts are excluded. The regression fixture retains three representative layers. See NVIDIA's [inspector migration guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-IEngineInspector.html) and [engine inspection documentation](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-tools.html).

## Fixed inputs and policy

- Source checkpoint: `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`.
- Retained FP32 ONNX: `fdb6ff6cb3fcec58798444bb9d0f2af6f814ea2d0e24bd45d6d039f22f952538`.
- Frozen historical limits: `17144cb40010d3cb71aeaa561a0c2b3040473a29b50fd9ba7c4c69c407594ee5`.
- Calibration/screening: original first 500 lexical COCO val2017 images. ModelOpt range statistics use the fixed first 64 DALI-preprocessed tensors, selected before screening results. ModelOpt retains all intermediate activations until aggregation, so the original 500-input conversion was stopped to bound host memory. All 500 images remain in each screening run.
- Holdout: remaining 4,500 images, excluded from conversion and policy selection.
- Policy 1: ModelOpt 0.46.0 AutoCast FP16, FP32 I/O, no explicit node exclusions. ModelOpt converted 547/575 graph nodes; the compiled engine contains 87 recognized FP16 arithmetic kernels.
- Actual tensors: FP32 `images[-1,3,640,640]` → FP32 `output0[-1,84,8400]`; batch profile minimum/optimum/maximum 1/8/16.
- Engine: `de3df5e0749a950c8770a5de78b39b54edb490f3fd0c9be04a2e75005e685cfe`.

The original frozen detection limits were precision ≥0.9876673713883016, recall ≥0.9883597883597883, matching IoU ≥0.95 and maximum matched confidence difference ≤0.29224520921707153. COCO bbox mAP loss must be ≤0.005 absolute. Historical ONNX results, calibration and the original native decision are preserved.

## Calibration and native batching

All three unchanged-engine 500-image runs passed with identical precision 0.9883679943602397, recall 0.9890652557319224 and maximum matched confidence difference 0.29224520921707153. Policy 1 was frozen before held-out evaluation; policies 2 and 3 were not needed for screening and were not built.

Native FP32-I/O requests at batches 1, 2 and 16 produced exactly equal corresponding raw outputs for 16 distinct calibration images. Three shuffled concurrent JPEG rounds passed final-detection association using the same frozen limits. Six additional batch>1 executions occurred specifically during worker concurrency, excluding explicit raw-batch requests from that proof. An initial diagnostic-harness metadata assertion compared protobuf JSON string dimensions to integers; normalization fixed the harness and the complete rerun passed. No serving code or engine changed for that correction.

## Original frozen held-out result

The complete paired 4,500-image evaluation used the frozen engine and limits, with no failed images or operating/AP provenance drift. The [machine-readable summary](2026-10-16-tensorrt-fp16-summary.json) binds retained reports and selection by SHA-256.

| Measure | Observed | Required | Result |
| --- | ---: | ---: | --- |
| Relative detection precision | 0.9884208120667327 | ≥0.9876673713883016 | Pass |
| Relative detection recall | 0.9880444715199512 | ≥0.9883597883597883 | **Fail** |
| Maximum matched confidence difference | 0.03660988807678223 | ≤0.29224520921707153 | Pass |
| Absolute bbox mAP loss | 0.0008008993486273708 | ≤0.005 | Pass |

COCO mAP@[0.50:0.95] is 0.43988363060383606 for FP32 and 0.4390827312552087 for native FP16. At the frozen 0.95 matching IoU, 25,950 detections match out of 26,264 baseline and 26,254 candidate detections. Recall needs at least 25,959 matches: the candidate is nine short. The qualification validator independently recomputed parity and checked corpus, source, engine, manifest, environment and operating/AP identities; it exited 1 for the expected numerical rejection.

The predeclared process selected the first passing calibration policy and then froze it for the holdout. Policies 2/3 were not selected using the revealed holdout. No threshold was relaxed during this experiment, which left qualification unresolved under the original criterion. Further policy selection would require a new independent final-evaluation population to support an unbiased acceptance claim.

## User-authorized acceptance amendment

The user then requested: "Seems like performance drop is normal. Assume problem resolved and make checks less strict". The dedicated [26.09 FP16 configuration](../../examples/reference-tensorrt-fp16.yaml) lowers only baseline-relative precision and recall to 0.985. FP32 defaults, matching IoU, confidence differences, mAP loss, complete image coverage, artifact/provenance and tensor/precision evidence remain unchanged. The general reference configuration does not enable this tolerance automatically.

The [revised acceptance result](2026-10-16-tensorrt-fp16-revised-acceptance.json) records successful recomputation of all three calibration comparisons and the complete retained 4,500-image comparison. Observed precision 0.9884208120667327 and recall 0.9880444715199512 both exceed 0.985. The mAP loss remains 0.0008008993486273708, below 0.005. Validation rechecked report and selection hashes, actual manifest/engine/source artifacts, checkpoint and image identities, disjoint populations, complete operating/AP predictions, annotation identity and serving provenance. Official COCO scores were retained and their comparison rechecked; inference and the COCO evaluator were not rerun.

The original failed [summary](2026-10-16-tensorrt-fp16-summary.json), frozen calibration, selection and full reports retain their bytes. The new record binds that historical summary and the amended example by hash. These data support operational acceptance of the existing engine under the user's revised tolerance; the criterion was chosen after results were observed.

## Verification and retained evidence

The task-owned raw evidence is retained under `artifacts/tensorrt-2609-fp16-20261016/` (ignored): build/environment logs, original and converted ONNX, engine, inspector/manifest, calibration-input identities, full prediction reports and qualification scripts. Generated calibration inventories bind input hashes; tensor files are retained separately.

- Root quality runner: 803 passed, four existing missing native-reference fixture skips, 63 integration/GPU deselections. Formatting, Ruff, strict mypy/Pyright, Vulture, import contracts, architecture negatives, lock, documentation and metric-catalog checks passed.
- Real 26.09 profile: 14 cases passed initially; the missing task-local Redis runtime caused one skip. The Redis case then passed with its local executable and library path. All 15 cases therefore executed successfully.
- Real 25.03 profile with matching client: 15 passed, no skips.
- All three packages built, with isolated wheel API/resource/CLI checks; heavy optional SDKs remain absent from the base installation.
- Initial independent review found no blocking code defect; minor calibration documentation/help corrections were applied. The second review accepted the actual inspector-schema correction with no findings; 70 focused checks passed and its fixture was compared directly with the real report. Numerical acceptance is separate from code review.
- After the user amendment, the root quality runner passed again: 809 tests passed, the same four pre-existing fixture skips and 63 integration/GPU deselections. An initial formatting/keyword-only test-argument lint failure was corrected before the successful full rerun. Logs: `quality-revised-final.log` and `revised-acceptance.log` in the retained task evidence directory. Prior GPU and packaging evidence remains applicable because the amendment changes only the example, tests and documentation.
- Fresh independent amendment review: ship, no findings. The reviewer independently checked all four report hashes and recomputed original/revised parity, confirmed the original rejection remains preserved, and passed 42 reference-runner tests, 159 architecture tests and four import contracts. See the [review record](../plans/bootstrap/tensorrt-2609-fp16/review.md).

Shared services were preserved. Builder dependency repairs were confined to the disposable task-owned build container; serving used the unchanged cached server image. No performance comparison is claimed while other workloads share the GPU.

At the original experiment checkpoint, the required numerical gate failed and correctly blocked architecture acceptance and the commit. The explicit user amendment above supersedes that acceptance criterion, preserving its failure as historical evidence. The task-owned builder and all evaluation servers were cleaned up; raw evidence remains retained.

After fresh independent review, final architecture acceptance exited 0 under the amended criterion. The native FP16 issue is accepted as resolved within this tolerance; completion is delivered in a task-scoped Conventional Commit.

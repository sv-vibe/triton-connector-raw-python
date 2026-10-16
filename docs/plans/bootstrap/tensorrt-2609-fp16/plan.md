# TensorRT FP16 on Triton 26.09

Implement the user-approved native TensorRT qualification plan. The reference is the retained YOLO11s ONNX FP32 export at 640 pixels. Mixed precision, including FP32 I/O and sensitive operations, is permitted. Preserve frozen precision >=0.9876673713883016, recall >=0.9883597883597883, matching IoU >=0.95, confidence difference <=0.29224520921707153 and absolute COCO bbox mAP loss <=0.005. Preserve all historical ONNX evidence.

## Implementation and interfaces

1. Add a TensorRT 11 export branch: FP32 ONNX -> ModelOpt AutoCast with FP32 I/O -> strongly typed engine. Preserve the older TensorRT branch. `TensorRTBuildOptions` carries optional calibration data and FP32 node exclusions, with corresponding convert CLI options. An ONNX-to-engine helper also accepts the retained FP32 export directly.
2. Save a validated build manifest binding source/converted ONNX, engine, SDK versions, build options, optimization shapes, actual tensor specifications and engine-inspector evidence of FP16 computation. A pure-FP32 engine must not qualify as FP16. Keep SDK loading in deployment export boundaries.
3. Add independent optional inference input/output dtype arguments to the worker builder; explicit arguments override legacy `half` fallback. Preserve FP32 public outputs, geometry, NMS and existing callers.
4. Update the reference runner to derive actual tensor I/O from the supplied model config. Mixed-precision TensorRT candidates require the matching build manifest. Keep ONNX precision mismatch rejection. The manifest joins the existing operating/AP artifact hashes.
5. Build and evaluate three bounded policies on the original first 500 lexical COCO images: AutoCast FP16 with FP32 I/O; additionally FP32 score activation/box decoding; additionally the complete FP32 detection head. Select the first passing policy, repeat it three times, then freeze its artifact/settings before paired 4,500-image operating/AP evaluation. Never tune against final evaluation results or relax limits. Execution adjustment recorded before screening: use the first 64 calibration inputs for ModelOpt range statistics to bound its retained-activation memory; all 500 images remain in every screening/repeat run.

## Architecture and execution

The adjacent [architecture record](architecture.json) governs deployment export/build effects, worker repository generation and reference orchestration. Reuse existing inward import contracts and negative tests; add ModelOpt to forbidden runtime SDKs. Runtime contracts/policy/application remain unchanged. Build tooling owns CUDA/SDK/filesystem effects; reference orchestration owns only task-created services through the public runtime API.

Exporter and worker tasks may run independently after their interfaces are fixed. The parent owns reference integration, infrastructure and documentation. GPU builds/evaluations are sequential, followed by parent verification and fresh independent review. Preserve shared services and source repositories.

## Acceptance

Run focused regression tests, the root quality runner, real 25.03 and 26.09 pipeline checks, native TensorRT load/batching checks, full paired numerical qualification, package build and isolated wheel smoke. Record actual results and limitations in dated evidence. Validate architecture before implementation and after diff/check/review reconciliation. Update public documentation. Finish with a task-scoped Conventional Commit only; no tags, pushes, deployment or throughput claims.

## User-authorized acceptance amendment, 2026-10-16

After reviewing the frozen experiment, the user requested: "Seems like performance drop is normal. Assume problem resolved and make checks less strict". This supersedes the original prohibition on changing numerical limits for this task. Accept baseline-relative FP16 precision and recall at least 0.985; retain matching IoU 0.95, confidence difference at most 0.29224520921707153 and absolute COCO bbox mAP loss at most 0.005. These are numerical fidelity limits, not throughput claims.

Expose the amended limits in a dedicated portable `examples/reference-tensorrt-fp16.yaml`, using the existing `ReferenceConfig.parity_by_precision` interface. General defaults, FP32 limits, provenance, coverage, tensor contracts and manifest validation remain unchanged. No new module or dependency is needed. Recompute all three calibration comparisons and the complete retained 4,500-image comparison, recording a separate acceptance result and preserving the original reports and failed frozen decision. The new criterion was chosen after those results were known; this establishes operational acceptance under the user's revised tolerance, not a new blind evaluation.

Verify the example through the existing configuration/parity APIs, including numerical rejection below the new limit and missing-image rejection. Reuse completed GPU and packaging evidence because this amendment changes only configuration, tests and documentation. Parent verification precedes a fresh independent review of the integrated task and architecture acceptance, then the authorized task-scoped commit.

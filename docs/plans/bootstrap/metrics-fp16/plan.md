# Router metrics and FP16 evaluation implementation plan

Approved in conversation on 2026-10-16. This follow-up preserves completed bootstrap and performance history.

## Contract

Expose the shared bounded `MetricsRecorder` to custom router factories accepting a `metrics` keyword, retaining zero-argument factories, the routing interface and four-field Redis metric wire format. Generate a complete runtime metric catalog from effect-free definitions used by emitters, with automated checks for stale documentation and uncatalogued emissions.

Reproduce the recorded FP16 failures using the verified YOLO11s checkpoint and both supported Triton profiles. Compare preprocessing, raw output, filtering, NMS and original-image geometry before correcting demonstrated defects. Preserve strict parity defaults; add explicit precision-specific overrides used by both search and confirmation. Provide parity-only execution and annotation-backed COCO evaluation with optional tool-only SDKs.

Calibration uses the original first 500 lexically ordered COCO val2017 images, three repetitions on each profile. Freeze minimum precision/recall and maximum confidence difference across those runs after corrections, retaining matching IoU 0.95. Validation uses the other 4,500 images without further calibration. FP16 acceptance requires complete held-out parity and an absolute COCO bbox mAP@[0.50:0.95] drop no greater than 0.005 on each profile. Missing data or required execution is an acceptance gap. Preserve operating-threshold parity separately from AP evaluation with confidence 0.001, class-agnostic NMS IoU 0.45, 300 predictions and standard COCO maxDets 100. No unsupported precision or accuracy claim is permitted.

## Ownership and dependencies

1. Parent records architecture and validates the planning gate before implementation.
2. Metrics implementer owns runtime policy/application/adapters/bootstrap metric changes, catalog checker, metric documentation and relevant unit tests.
3. Evaluation implementer owns parity/reporting and COCO evaluation modules, reference runner changes, optional NMS configuration and relevant tests. Report dependency changes to the parent.
4. Parent owns dependency/configuration/import-boundary integration, real Redis custom-router verification, GPU/model/corpus preparation, live diagnostics and evidence. Coordinate any model pipeline corrections with the evaluation implementer.
5. Parent verifies integrated code, builds/installs packages and obtains fresh independent review. Resolve findings, reconcile actual diff/check evidence, and validate architecture acceptance before the task-scoped Conventional Commit.

Tasks 2 and 3 run independently after task 1. Shared configuration and source edits require explicit ownership handoff. Bounded agents must not delegate. No push, tag, deployment, package publication or GitHub Release is authorized.

## Architecture and acceptance

The adjacent [architecture record](architecture.json) defines responsibilities, dependency/effect ownership and acceptance checks. Runtime dependencies remain inward; model/evaluation SDKs remain tool-only. Keep strict checks and add negative forbidden-dependency cases.

Required evidence: router factory compatibility/errors, shared recorder publication through real owned Redis, bounded recording, catalog drift detection, precision override selection in search/confirmation, malformed/incomplete numerical evidence, COCO category/empty-result handling and exact accuracy boundary. Run root quality, supported compatibility checks, both owned GPU profiles and real-checkpoint evaluation, wheel/build installation and documentation checks. Record results in dated evidence, not evergreen prose.

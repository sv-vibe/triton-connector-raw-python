# Independent deployment tools review — 2026-10-15

Initial verdict: changes requested. This is a fresh, independent review of the
integrated deployment package, migration inventory/documentation, packaging
configuration, and worker/tool protocol integration. The repository has no HEAD;
the reviewed scope is its untracked bootstrap implementation. Runtime and CI are
assigned to a separate reviewer. No implementation or source repository files
were changed by this reviewer. This document records the initial review; later
fixes require a separate recheck.

## Blocking findings

### T1 — P1: preserve an ONNX artifact exported directly to its final destination

Location: `packages/triton-deploy-tools/src/triton_deploy_tools/export/exporter.py:171`.

`build_model_directory` now correctly accepts identical source and target paths,
but `_export_onnx` still unconditionally unlinks the exported path afterward.
For a supplied checkpoint at `repo/detector/1/model.pt`, an exporter returning
`repo/detector/1/model.onnx` causes the successful conversion to delete the final
model artifact and return an unusable repository entry. The cleanup should only
remove a separately owned intermediate artifact. Audit the analogous TensorRT
cleanup as part of the same fix.

Reproduction: mocked the SDK export and repository builder, intercepted
`Path.unlink`, and called `_export_onnx` with that layout. The intercepted unlink
target was exactly the final `model.onnx`; the function returned the model
directory normally. No filesystem artifact was created or removed.

### T2 — P1: make preserved legacy DALI ensemble tensor ranks agree

Locations: `packages/triton-deploy-tools/src/triton_deploy_tools/export/dali.py`
(`build_dali_nms_ensemble_config`, `build_dali_rescale_ensemble_config`,
`build_dali_nms_rescale_ensemble_config`, `_build_ensemble_for_variant`) and
`packages/triton-deploy-tools/src/triton_deploy_tools/export/rescale.py:37`.

The preserved `convert --dali` paths generate incompatible connected tensor
contracts. Executing the pure builders produces:

- NMS `OUTPUT_0` is `[1,-1,6]`, but its mapped ensemble output is `[-1]`.
- Four-stage NMS output `[1,-1,6]` maps to rescale input `[-1,-1]`.
- Rescale output `[1,-1,6]` maps to ensemble output `[-1]`.
- The two-stage directory builder never supplies `inference_output_dims`, so
  its ensemble output also defaults to rank one for a rank-three YOLO output.

All these models have `max_batch_size=0`, and no reshape reconciles the ranks.
These generated legacy repositories cannot provide the advertised connected
tensor interface. Propagate actual inference/output shapes through the legacy
builders and match NMS/rescale edges. Cover generated two-, three-, and four-stage
contracts, including the inference dtype. The separate worker builder has
consistent explicit ranks; it does not fix these preserved CLI paths.

### T3 — P2: require E2E results to belong to the submitted input set

Location: `packages/triton-deploy-tools/src/triton_deploy_tools/testing/e2e_test.py:199`.

`run_through_connector` discards the IDs returned by `push_test_images` and collects
the first matching-model output count. Its consumer group starts at `0`, so old
results can satisfy a new run before the new inputs have been processed. A mocked
run submitting `new-0/new.jpg` successfully returned `old-0/old.jpg` instead.
Retain expected source stream/IDs, filter and deduplicate the decoded outcomes,
and require the complete submitted set before declaring the full E2E run
successful. The low-level collector may retain its documented partial-results
API, but the full runner currently also returns a normal result after timeout;
that must not report successful end-to-end completion.

### T4 — P2: correlate pipeline benchmark results with stream and requested model

Location: `packages/triton-deploy-tools/src/triton_deploy_tools/benchmarks/pipeline_benchmark.py:111`.

The collector checks only the entry ID and whether some successful model result
exists. It does not check the originating stream or that the configured model
ran. Redis IDs are scoped to streams, and worker side-state routing may select a
different model than producer metadata. A mocked outcome for
`another-stream/123-0`, containing only classification from `not-requested`, was
accepted for expected ID `123-0`. Pass the configured stream and model to the
collector, require their successful result, and deduplicate complete source
identities before recording latency.

### T5 — P2: execute the selected DALI benchmark mode

Location: `packages/triton-deploy-tools/src/triton_deploy_tools/benchmarks/benchmark.py:176`.

`run_benchmark` ignores `BenchmarkConfig.preprocess_mode` and always performs local
letterboxing, `infer_raw`, and local postprocessing. A mocked run configured with
`preprocess_mode='dali'` reported DALI mode while calling `infer_raw` once and
`infer_dali` zero times. Against a worker ensemble, this also sends `images`/FP32
instead of `INPUT_IMAGE`/UINT8. Route both warmups and measured requests through
the selected input/preprocessing contract, and avoid reprocessing coordinates
already transformed by a server ensemble. This bug was carried from the source,
but remains relevant to the requested capability-preserving migration.

## Architecture and preservation assessment

- All 96 tracked files in the two source packages have inventory entries, and
  every recorded SHA-256 matches revision
  `3aef6ea5a0e4067250fab670a1afea558f4561bb`. All mapped destinations exist.
  Source HEAD matches that revision and its working tree is clean.
- Every source Python function/class name remains represented in its destination
  except the two explicitly replaced legacy E2E JSON parsing helpers.
- Tools depend on shared value contracts and use only `triton_connector.api` for
  optional pipeline decoding. No runtime-to-tools or legacy-framework dependency
  was found in the inspected source.
- Optional SDK loading is lazy through the explicit vendor boundary. The base
  package does not require export, ONNX Runtime, FiftyOne, or DALI SDKs. Standalone
  Triton Python backend scripts intentionally import server-provided utilities.
- Root strict type-checker configuration includes the package; reviewed static
  exceptions are localized SDK/NumPy boundaries and existing generic variance,
  rather than whole-file exclusions.
- DALI/worker classification and detection geometry, FP16 declarations, standalone
  NMS/rescaling, local bridge serialization, and packaging resource paths were
  inspected. The new worker builder has explicit byte-vector input and FP32
  worker output contracts. The findings above block capability acceptance.
- Architecture acceptance record and progress ledger were still pending at review
  time. Final reconciliation must incorporate fixes, executed checks, this review
  and the later recheck. A passing structural validator alone is not acceptance.

## Checks executed by this reviewer

- `PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest packages/triton-deploy-tools/tests -p no:cacheprovider`:
  222 passed, 4 skipped, 20 deselected in 3.39 seconds.
- `PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python scripts/check_architecture.py`:
  exit 0.
- `PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python scripts/check_docs.py docs/migration.md`:
  exit 0.
- Read-only source inventory/hash/status comparison and in-memory reproductions
  described under T1–T5.

The four skipped cases require local checkpoint fixtures; deselected tests cover
GPU/integration paths. This reviewer did not run GPU/DALI services, real model
export, FiftyOne, or wheel installation. The ongoing profile-validation work is
not claimed as passing by this review. No network calls, service operations,
or edits outside this evidence file were performed.

## Post-integration recheck — 2026-10-15

Recheck verdict: changes still requested for one T2 edge case. T1, T3, T4 and
T5 are resolved in the inspected implementation. The initial history above is
preserved; this section records the subsequent integrated code.

- T1: ONNX and TensorRT cleanup compare resolved artifact and destination paths.
  Regression tests perform the repository write with an artifact already at its
  destination, then verify both artifact and checkpoint bytes survive.
- T2: physical output ranks are corrected, including standard unbatched TensorRT.
  The new `export.model_io` boundary reads generated inference configuration and
  carries physical names/shapes/dtypes through the legacy ensemble builders.
  The 16-case edge matrix covers two-/three-/four-stage combinations, FP16/FP32,
  and batch limits 0/8. Simultaneous mixed-precision exports use distinct auxiliary
  names. Separate conversion invocations still collide, as detailed below.
- T3: the full E2E runner retains submitted IDs, filters source stream and model,
  deduplicates source identities, and raises on incomplete collection. The
  low-level collector preserves its explicit partial-results contract.
- T4: pipeline benchmarks require the configured source stream, submitted IDs,
  and requested successful model result; duplicate identities do not overwrite
  timestamps. A successful requested model remains measurable when a different
  model in the combined outcome fails.
- T5: API and CLI DALI selection now call encoded-image inference for warmup and
  measurement, without local letterboxing or duplicate postprocessing.

### Remaining T2 edge — P2: isolate auxiliary names across separate conversions

Location: `packages/triton-deploy-tools/src/triton_deploy_tools/cli/convert.py:173`.

The per-model prefix is applied only when `len(exported_dirs) > 1` within one
conversion. Two separate ordinary conversions into the same repository each
contain one model and both write `nms_postprocess`. If the first model is FP32
and the second FP16, the second conversion overwrites the first auxiliary
configuration while the first ensemble still refers to it. Its inference output
then has a dtype mismatch. End-to-end models using rescale have the analogous
typed auxiliary collision.

Independent in-memory reproduction called `_generate_postprocess_models` twice,
once for `first` with FP32 and once for `second` with FP16. With only effect
boundaries mocked, captured NMS writes were:

```text
('/virtual/repo/nms_postprocess', 'TYPE_FP32')
('/virtual/repo/nms_postprocess', 'TYPE_FP16')
```

Both generated ensembles referenced `nms_postprocess`. Use per-inference names
for every conversion, or reuse an existing auxiliary only after checking its
complete contract. Add a regression for separate conversions into one repository;
the existing mixed-precision test covers only a single multi-export call.

The architectural placement remains sound: configuration parsing/filesystem
effects remain in deployment tools, and the optional runtime integration still
uses only its public API. Tools acceptance remains blocked by the collision.
GPU/server execution and whole-workspace acceptance remain separate gates.

Recheck commands executed independently:

- `PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest packages/triton-deploy-tools/tests -p no:cacheprovider`:
  249 passed, 4 skipped, 20 deselected in 3.91 seconds.
- `PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python scripts/check_architecture.py`:
  exit 0.
- `PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python scripts/check_docs.py docs/migration.md docs/evidence/2026-10-15-tools-review.md`:
  exit 0 before this append; all paths in the appended section are inline code.
- Source repository status remains clean. No network/services or source edits
  were performed. Current GPU profile results are not asserted by this recheck.

## Final tools recheck — 2026-10-15

Verdict: accepted for the reviewed deployment-tool code and architecture scope.
T1–T5, including the separate-conversion T2 collision, are resolved. There are no
remaining actionable findings from this review. This verdict does not certify
GPU execution, full-workspace acceptance, or release readiness.

The integrated final CLI change always prefixes NMS/rescale auxiliary names with
the owning inference model. Standalone builder defaults remain compatible.
Migration documentation records the CLI naming change. The regression now
checks both simultaneous and separate FP32/FP16 conversions into one repository,
reads each ensemble's actual auxiliary target, and verifies its dtype and name.
No new dependency direction or effect-ownership exception was introduced.

After inspecting that final patch, the reviewer independently ran:

```text
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest packages/triton-deploy-tools/tests/test_legacy_tensor_contracts.py packages/triton-deploy-tools/tests/test_exporter.py packages/triton-deploy-tools/tests/test_benchmark.py packages/triton-deploy-tools/tests/test_review_correlation.py packages/triton-deploy-tools/tests/test_pipeline_benchmark_wire.py -p no:cacheprovider
```

Result: 53 passed in 0.55 seconds, including all 18 legacy tensor-contract cases.
`scripts/check_architecture.py` and the migration/review documentation link check
also exited 0 on the final implementation. The earlier full tools recheck had
249 passing tests; the final auxiliary fix adds one parametrized case. The
implementation agent separately reported root portable verification of 448
passed, 4 skipped, and 40 deselected plus scoped static checks; these are agent
reports, not additional full-suite executions by this reviewer.

An independent base import probe loaded `triton_deploy_tools.api` and its CLI
module without importing Torch, Torchvision, Ultralytics, ONNX, ONNX Runtime,
FiftyOne, DALI, Triton client, or the worker package. The source repository remains
clean. No network/services or source edits were performed by the reviewer.

Reviewed final auxiliary patch fingerprints (SHA-256):

| Path | SHA-256 |
| --- | --- |
| `packages/triton-deploy-tools/src/triton_deploy_tools/cli/convert.py` | `171b93eb24d7b304bc26e58104d92453c72129fe71495a550545e81933c50c66` |
| `packages/triton-deploy-tools/tests/test_legacy_tensor_contracts.py` | `236ee170f4aa1cf2e100a05f94a282283305561c0881539429db80e4a7bb0587` |

## Live-derived DALI change review — 2026-10-15

Verdict on the subsequent DALI delta: changes requested for T6 below. The
previous T1–T5 corrections remain accepted; the later production template changes
require this additional review. Scope includes DALI source/builders, encoded
client requests, CLI affinity options, affected tests/documentation, and the CI
Python/profile exclusion. Runtime `ModelSpec.input_shape` changes are covered by
the independent runtime reviewer.

### T6 — P2: preserve reference half-even geometry before FP32 conversion

Location: `packages/triton-deploy-tools/src/triton_deploy_tools/export/templates/dali_preprocess.py.j2:21`.

The template computes scale and resized dimensions in FP32 before applying its
half-even rule. FP32 error can move an exact halfway value above the tie, so the
rule does not preserve the existing Python reference geometry. For an image of
height 909 and width 2304 with target 640, the reference computes
`round(909 * (640 / 2304)) == round(252.5) == 252`, with top padding 194. Executing
the actual generated detection script through the existing DALI arithmetic test
fixture returns resized height 253 and top padding 193. This changes image
sampling and shifts restored vertical coordinates by 3.6 original-image pixels
for an otherwise identical detector box. The transposed image exercises the
corresponding horizontal case. Height 45/width 2304 is another reproduced case
(reference 12/314 versus generated 13/313).

This is an independently reproduced generated-math discrepancy, not a new real
GPU execution by this reviewer. The current live corpus's four image dimensions
do not cover this tie. Preserve the reference rounding decision before casting
the resize arguments/geometry wire to FP32, and add the 909×2304 case and its
transpose to portable and live parity coverage. Do not increase pixel or
coordinate tolerances to hide the changed geometry.

### Accepted parts and verification boundaries

- Worker and legacy DALI builders now agree with the tool client on physical
  encoded shape `[1,N]`, with `max_batch_size=0`. Per-sample CHW output avoids an
  extra batch dimension; generated manifest `input_shape` is explicit.
- Native geometry declarations match at both ends of the generated graph:
  `[1]` for 25.03 and `[1,1]` for 26.09. Legacy external geometry stays `[1]`.
- Dynamic resize arguments are explicitly FLOAT, integer placement uses explicit
  floor, and antialiasing is explicitly disabled. Decoder affinity is optional
  and consistently forwarded by both CLIs and Python builders. No optional SDK
  moves into the runtime dependency graph.
- The live-test implementation compares nonuniform grayscale preprocessing
  tensors, shape/dtype-sensitive fixture inference, restored geometry, combined
  Redis outcomes and metrics. Detection pixel tolerance is one uint8 intensity
  after normalization; classification uses the same intensity tolerance scaled
  by the smallest ImageNet standard deviation. These establish bounded serving
  and preprocessing checks, not model-weight accuracy or real-checkpoint parity.
- CI explicitly excludes Python 3.13 with client 2.56/25.03. The lock selects
  NumPy 1.26.4 for that profile; dated parent evidence records failed binary-only
  resolution on 3.13 and success on 3.12. Deployment and migration documentation
  consistently state 25.03/Python 3.12 and 26.09/Python 3.12–3.13. The exclusion is
  a documented supported-matrix decision, not a skipped check claimed as passing.
- Parent reports final quality checks and nine real 26.09 cases passed, with
  matching-client 25.03 verification still running at dispatch. This review does
  not independently assert those server results or replace their final dated
  environment/provenance record.

Reviewer checks executed on this delta:

```text
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest packages/triton-deploy-tools/tests/test_dali_wire_contract.py packages/triton-deploy-tools/tests/test_dali.py packages/triton-deploy-tools/tests/test_worker_pipelines.py packages/triton-deploy-tools/tests/test_legacy_tensor_contracts.py packages/triton-deploy-tools/tests/test_benchmark.py packages/triton-deploy-tools/tests/test_convert.py -p no:cacheprovider
```

Result: 78 passed, 13 GPU/integration cases deselected in 0.51 seconds. Architecture
AST checking and deployment/migration link checks exited 0. Source repository
status remains clean. No services, network operations, or source edits were made.

## Final precision and overall tooling recheck — 2026-10-15

Code-review verdict: accepted. T6 is resolved, T1–T5 remain resolved, and there
are no outstanding findings in the reviewed tooling/migration scope. This is a
code and architecture ruling; the expanded real-profile suites are a separate
acceptance gate and were still pending at this recheck's dispatch.

The final detection template computes scale and pre-rounding dimensions in
FLOAT64, preserving the Python reference's half-even decision. Classification
shape arithmetic also uses FLOAT64 before its explicit floor. Both paths still
cast dynamic resize arguments to FLOAT. Detection scale/padding outputs remain
FP32, preprocessing remains per-sample CHW, and the encoded/geometry wire ranks
remain the explicitly reviewed profile contracts. The correction changes no
module dependencies or effect ownership.

Independent execution of the generated source through the existing DALI math
fixture confirmed:

| Input height × width | Detection resized height × width | Padding left, top |
| --- | --- | --- |
| 909 × 2304 | 252 × 640 | 0, 194 |
| 2304 × 909 | 640 × 252 | 194, 0 |
| 45 × 2304 | 12 × 640 | 0, 314 |
| 2304 × 45 | 640 × 12 | 314, 0 |

All resize arguments and emitted scale/padding arrays were float32. The
classification shape-only boundary checks for 129×66113 and its transpose also
matched Python floor (256×131200 and its transpose) without allocating source
images. The 24 portable DALI contract regressions pass. The tracked live corpus
now includes 909×2304 and its transpose in both end-to-end and nonuniform-pixel
checks; no numerical tolerance was relaxed for this fix.

Reviewer commands on the final implementation:

- `PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest packages/triton-deploy-tools/tests -p no:cacheprovider`:
  274 passed, 4 optional local-weight cases skipped, 20 service/GPU cases
  deselected in 3.41 seconds.
- `PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python scripts/check_architecture.py`:
  exit 0.
- `PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python scripts/check_docs.py docs/deployment.md docs/migration.md docs/evidence/2026-10-15-tools-review.md`:
  exit 0 before this append.
- Rechecked all 96 source inventory paths and SHA-256 values; all match the
  pinned source and all destinations exist. The source checkout remains clean.

Deployment/migration documentation accurately describes FLOAT64 internal
arithmetic, FLOAT/FP32 boundaries, singleton encoded shapes, per-profile geometry,
legacy external geometry and auxiliary names, and supported Python/client
combinations. Earlier accepted migration capabilities and optional SDK placement
remain coherent. Parent reports complete quality gates and 477 portable tests
passed across the supported interpreter/client runs; those broader executions
are parent evidence, not additional runs by this reviewer. Actual expanded
GPU/profile results must be recorded independently before full acceptance.

Final precision patch SHA-256 fingerprints:

| Path | SHA-256 |
| --- | --- |
| `packages/triton-deploy-tools/src/triton_deploy_tools/export/templates/dali_preprocess.py.j2` | `2aa0f17c3fceca18353fa3851bc59e141b3b601b11e4eb064f62fa004207bb91` |
| `packages/triton-deploy-tools/src/triton_deploy_tools/export/worker.py` | `27b3c97b96950003abb602ec235e4a29d43f36b7e7b69f7a6b2ce3c00f46889c` |
| `packages/triton-deploy-tools/tests/test_dali_wire_contract.py` | `4407222355524f839a2e4fdc0766dfacdbba9fc62c0f95b7cd27d2dae598861a` |

### Subsequent live restriction checkpoint

After the code-only precision ruling above, the parent reported that real DALI
execution rejects FLOAT64 input to classification's `fn.reductions.min` on both
25.03 and 26.09. Final ruling is therefore held for the small follow-up replacing
that two-value reduction with `dmath.min(height, width)`. The portable fixture
models NumPy arithmetic, not every vendor operator's supported dtypes; its passing
results do not establish that unsupported reduction's runtime compatibility.
The failed live evidence is retained by the profile-validation owner. The next
recheck must identify the revised generated-source fingerprint and distinguish
its evidence from the preceding revision.

### Final precision-v2 ruling

Code and architecture review accepted on the final precision-v2 source. All
findings T1–T6 and the subsequent classification reduction restriction are
resolved in the reviewed implementation; no additional actionable findings remain.
The final change replaces the two-value FLOAT64 reduction with elementwise
`dmath.min(height, width)`, retaining the same shape arithmetic and explicit
FLOAT/FP32 output boundaries. Deployment/migration documentation remains accurate,
and no dependency or effect-ownership exception was introduced.

The portable fixture now rejects FLOAT64 input to `fn.reductions.min`, matching
the observed live restriction. The reviewer independently substituted the old
expression into the generated script in memory and confirmed that it raises
`TypeError: Unsupported input type: double`; the final expression passes and
matches reference classification dimensions for both orientations of 909×2304
and 129×66113. No source mutation was used for this negative check.

Final independent command:

```text
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync pytest packages/triton-deploy-tools/tests/test_dali_wire_contract.py packages/triton-deploy-tools/tests/test_worker_pipelines.py packages/triton-deploy-tools/tests/test_legacy_tensor_contracts.py -p no:cacheprovider
```

Result: 53 passed in 0.45 seconds, including all 24 DALI code-generation cases.
Architecture AST and affected documentation checks also exited 0. The full
274-pass tools run above preceded only this small reduction/fixture change;
its broader coverage is retained without representing it as another full-suite
execution. The source checkout remains clean.

Final revised fingerprints (detection template fingerprint is unchanged):

| Path | SHA-256 |
| --- | --- |
| `packages/triton-deploy-tools/src/triton_deploy_tools/export/worker.py` | `c48e0ce6456fb1939517aff4426ff6576119f44705f3b66ddfa4765f6fdd89cb` |
| `packages/triton-deploy-tools/tests/test_dali_wire_contract.py` | `28d5cddb515eeff985d3f26b6dbac3f608143cd9032913003fcd08ada8142fb7` |

The matching-client expanded live suites are still a separate gate. This final
review does not assert their results; their owner must record the corresponding
source hashes, operator/runtime results and final profile acceptance separately.

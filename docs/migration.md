# Deployment tooling migration

The tooling in `triton-deploy-tools` comes from the `triton_model_tools` and
`triton_shared_models` packages at source revision
`3aef6ea5a0e4067250fab670a1afea558f4561bb`. The source repositories remain unchanged.
The import name is `triton_deploy_tools`; both `triton-deploy-tools` and the
compatibility command `triton-model-tools` run the same CLI. The former import
names are intentionally replaced, as listed below.

## Preserved capabilities

| Capability | New implementation |
| --- | --- |
| YOLO ONNX/TensorRT export, FP16, dynamic batching and TRT acceleration | `export.converter`, `export.exporter`, `cli.convert` |
| Repository creation, discovery, config rendering and validation | `export.repository`, `export.validate`, `models.registry`, `triton_config` |
| DALI letterboxing, NMS, coordinate rescaling, two/three/four-step ensembles | `export.dali`, `export.nms`, `export.rescale` and standalone backend scripts |
| ImageNet ResNet18 ONNX export and server preprocessing | `export.classification_exporter`, `export.worker` |
| Local ONNX and Triton folder inference; Ultralytics prediction; text result IO | `inference` modules and original CLI subcommands |
| Detection/classification comparisons and detailed probability/score vectors | `benchmarks.comparison`, `_algorithms`, standalone bridges |
| FiftyOne datasets, comparison visualization and interactive sessions | `benchmarks.fiftyone_export`, `cli.compare_visual` |
| Inference/pipeline benchmarks, statistics, parameter matrices and reports | `benchmarks` and `cli.benchmark` |
| Binary stream population, inspection/camera generators, E2E harness | `testing` and `cli.e2e_test` |
| Source test cases and numerical thresholds | Every source test file is mapped below; unavailable SDK/data/GPU cases explicitly skip |

Heavy dependencies are optional: `export` (Ultralytics/ONNX), `onnx` (ONNX
Runtime), `inference` (Triton gRPC), `visualization` (FiftyOne), `dali` (local
DALI), and `pipeline` (the worker public testing API). Base package imports and
CLI help do not import these SDKs. Base dependencies provide NumPy/OpenCV/Pillow,
configuration, diagnostics, Redis stream utilities and template rendering.
No worker package depends on deployment tools. No `typed_flow` or legacy
`triton_redis_connector` imports remain.

## Worker-compatible model repositories

Export an inference model using the existing `convert` command or classification
export API. Then generate its encoded-image ensemble locally:

```sh
uv run triton-deploy-tools pipeline --repository-root model_repository --model detector --profile 26.09
uv run triton-deploy-tools pipeline --repository-root model_repository --model classifier --kind classification --profile 25.03
```

`--profile` selects the target Triton server image and client compatibility
metadata; it starts no server. The supported targets are `25.03`/client `2.56.*`
(Python 3.12) and `26.09`/client `2.73.*` (Python 3.12 or 3.13). Both generated
ensembles use `UINT8 INPUT_IMAGE` with physical shape `[1,N]` and
`max_batch_size=0`; the manifest declares `input_shape: [1,-1]`. The singleton
axis supplies one encoded sample to DALI without enabling Triton batching. Detection results have
`FP32 OUTPUT_DETECTIONS` shape `[N,6]`, ordered
`x1,y1,x2,y2,confidence,class_id` in original image pixels. Letterbox scale and
padding travel inside the ensemble. Standard YOLO `[1,4+C,N]` outputs pass through
NMS; `--end2end` accepts `[1,N,6]` directly before rescaling.

Classification DALI performs RGB decode, short-edge resize to 256, center crop
to 224, CHW conversion and ImageNet normalization. Its default inference tensor
names are `input`/`output`; detection defaults to `images`/`output0`.
`--inference-input` and `--inference-output` override those names.
Classification returns `OUTPUT_CLASSIFICATION` `[C]` after a server-side singleton
batch squeeze and FP32 conversion; configure `--num-classes`
when the classifier differs from ImageNet's 1000 classes. `--half` selects FP16
inference tensors for a half-precision export; worker outputs stay FP32. Each ensemble has a
`manifest.json` matching the public `ModelSpec` and a `profile.json`.

The original DALI builders remain available for legacy tensor clients and
externally supplied geometry. Generated legacy two-, three- and four-stage
ensembles now preserve physical batch dimensions and the exported inference
dtype. Their raw/NMS-only outputs do not satisfy the
worker's original-pixel output contract; use `pipeline` for the worker.

## Intentional replacements and corrected failures

- `TimeMetric` is a local float unit tag. Standalone postprocessor bridges use
  local Pydantic value models instead of old worker/framework event classes.
  Detailed classification probability vectors survive Pydantic serialization.
- Stream generators preserve arbitrary producer metadata and publish encoded
  images under `image_bytes`. The E2E harness decodes the public MessagePack
  outcome API, selects the requested model, preserves source identity, and
  rejects failed/skipped model outputs. Full runs retain newly submitted Redis
  IDs, require the configured source stream and model, ignore duplicate/stale
  outcomes, and raise `TimeoutError` for an incomplete submitted set. The
  low-level collector can still return partial results after its timeout.
  Historical JSON detection-list import
  remains available for result files; JSON worker envelopes are replaced.
- Test-image pushes now consume exactly the supplied paths, including an empty
  list, instead of resampling every file in their first parent directory.
- The DALI client now uses the actual `INPUT_IMAGE`/`OUTPUT_DETECTIONS` names and
  the declared physical singleton encoded-image shape `[1,N]`.
- DALI shape/scale calculations use FLOAT64 before rounding, avoiding FP32
  half-pixel drift; resize arguments and geometry retain their FLOAT/FP32 wire
  contracts. DALI source uses half-even detection resize dimensions and floored centered
  padding; classification floors its resize dimensions and crop anchors. Dynamic
  resize arguments are FLOAT and antialiasing is disabled to match OpenCV linear
  interpolation. Per-sample CHW tensors retain only the backend-provided batch
  axis. Native geometry is `[1]` on 25.03 and `[1,1]` on 26.09; legacy external
  geometry stays `[1]`.
  Mixed-decoder CPU affinity defaults to false; `--decoder-affine` opts in.
  This avoids requiring NVML CPU-affinity support.
  Detection padding also replaces the old common-ratio paste, which enlarged
  both canvas axes, then cropped real
  image content when the image was rectangular. GPU tests execute the generated
  source itself instead of maintaining a second independently written pipeline.
- Standard YOLO backend NMS explicitly transposes the `[4+C,N]` feature layout;
  the old heuristic interpreted the common `[84,8400]` output as 84 predictions.
  Continuous-coordinate float32 IoU/NMS use NumPy and retain existing confidence,
  overlap and class-agnostic suppression criteria.
- Model export preserves user-supplied checkpoints. Repository creation accepts
  a model already exported to its destination, correcting classification export's
  `SameFileError`. ONNX/TensorRT cleanup removes only distinct intermediate
  paths and preserves an artifact exported directly to its final destination.
- Legacy conversion reads tensor contracts from this package's generated
  single-input/output `config.pbtxt` format. Batch-enabled models gain their
  physical singleton batch axis at ensemble edges; FP16 input/output types
  propagate through DALI and postprocessing. CLI conversion always names
  auxiliary models `<inference>_nms_postprocess` and
  `<inference>_rescale_postprocess`, including single-model calls, so later
  conversions cannot overwrite another inference model's tensor contract.
  Public standalone builders retain their generic default names for explicit
  compatibility use. Standard YOLO rescaling requires NMS;
  rescale-only conversion requires an end-to-end detection export.
- Direct Triton benchmarks honor `BenchmarkConfig.preprocess_mode` and CLI
  `--preprocess-mode`: DALI warmups and measurements send encoded bytes to the
  explicitly named ensemble and leave server-transformed coordinates intact.
  Local `cv2`/`raw` mode retains local preprocessing and postprocessing.
- Pipeline benchmark samples now correlate source Redis IDs with individual
  monotonic push/collection timestamps; percentiles measure those latencies and
  throughput uses measured wall time. Source stream and requested-model
  success are checked before recording a deduplicated sample. Failed or missing outcomes fail the run
  instead of contributing successful samples.
- Personal dataset paths are replaced by portable paths and explicit environment
  configuration. Local model-parity tests never download weights automatically.
  Service tests require opt-in and explicitly configured task-owned endpoints.

## Verification boundaries

Run `uv run pytest packages/triton-deploy-tools/tests` for portable tests. GPU
and integration tests remain explicit markers. Set
`TRITON_DEPLOY_TEST_SERVICES=1` only with task-owned infrastructure; supply
`TRITON_DEPLOY_TEST_GRPC_URL`, `TRITON_DEPLOY_TEST_REDIS_URL`, and where needed
`TRITON_DEPLOY_TEST_REPOSITORY`. `TRITON_DEPLOY_COCO_IMAGES` identifies optional
COCO images. Optional local checkpoint/reference tensor fixtures are required
for the unchanged numerical drift assertions.

Configuration generation, standalone NumPy algorithms and mocked SDK behavior
are covered by portable tests. Actual GPU/DALI execution, ONNX/TensorRT export,
FiftyOne execution, local model parity and real served inference require their
SDKs/data/services. A skip or deselection is an acceptance gap for that path.
The two profile targets are generated compatibility contracts; real server
verification must be recorded separately for each profile.

## Complete file inventory

The [machine-readable inventory](../packages/triton-deploy-tools/migration_inventory.json)
records the SHA-256 of every tracked file in both source packages, its destination
and replacement rationale. The table below maps all source files, including all
26 test/fixture files and both package configurations. Paths beginning with
`tools/` refer to source `packages/triton_model_tools/`; `shared/` refers to source
`packages/triton_shared_models/`.

| Source file | Destination or explicit replacement |
| --- | --- |
| `tools/README.md` | [docs/migration.md](../docs/migration.md) |
| `tools/pyproject.toml` | [pyproject.toml](../packages/triton-deploy-tools/pyproject.toml) |
| `tools/tests/conftest.py` | [tests/conftest.py](../packages/triton-deploy-tools/tests/conftest.py) |
| `tools/tests/integration/__init__.py` | [tests/integration/__init__.py](../packages/triton-deploy-tools/tests/integration/__init__.py) |
| `tools/tests/integration/conftest.py` | [tests/integration/conftest.py](../packages/triton-deploy-tools/tests/integration/conftest.py) |
| `tools/tests/integration/test_generated_config.py` | [tests/integration/test_generated_config.py](../packages/triton-deploy-tools/tests/integration/test_generated_config.py) |
| `tools/tests/test_benchmark.py` | [tests/test_benchmark.py](../packages/triton-deploy-tools/tests/test_benchmark.py) |
| `tools/tests/test_cli.py` | [tests/test_cli.py](../packages/triton-deploy-tools/tests/test_cli.py) |
| `tools/tests/test_comparison.py` | [tests/test_comparison.py](../packages/triton-deploy-tools/tests/test_comparison.py) |
| `tools/tests/test_convert.py` | [tests/test_convert.py](../packages/triton-deploy-tools/tests/test_convert.py) |
| `tools/tests/test_dali.py` | [tests/test_dali.py](../packages/triton-deploy-tools/tests/test_dali.py) |
| `tools/tests/test_detailed_postprocessing.py` | [tests/test_detailed_postprocessing.py](../packages/triton-deploy-tools/tests/test_detailed_postprocessing.py) |
| `tools/tests/test_detection_io.py` | [tests/test_detection_io.py](../packages/triton-deploy-tools/tests/test_detection_io.py) |
| `tools/tests/test_dynamic_batching_drift.py` | [tests/test_dynamic_batching_drift.py](../packages/triton-deploy-tools/tests/test_dynamic_batching_drift.py) |
| `tools/tests/test_e2e_test.py` | [tests/test_e2e_test.py](../packages/triton-deploy-tools/tests/test_e2e_test.py) |
| `tools/tests/test_error_paths.py` | [tests/test_error_paths.py](../packages/triton-deploy-tools/tests/test_error_paths.py) |
| `tools/tests/test_exporter.py` | [tests/test_exporter.py](../packages/triton-deploy-tools/tests/test_exporter.py) |
| `tools/tests/test_fiftyone_export.py` | [tests/test_fiftyone_export.py](../packages/triton-deploy-tools/tests/test_fiftyone_export.py) |
| `tools/tests/test_folder_inference.py` | [tests/test_folder_inference.py](../packages/triton-deploy-tools/tests/test_folder_inference.py) |
| `tools/tests/test_inference.py` | [tests/test_inference.py](../packages/triton-deploy-tools/tests/test_inference.py) |
| `tools/tests/test_model_drift.py` | [tests/test_model_drift.py](../packages/triton-deploy-tools/tests/test_model_drift.py) |
| `tools/tests/test_nms.py` | [tests/test_nms.py](../packages/triton-deploy-tools/tests/test_nms.py) |
| `tools/tests/test_pipeline_drift_vs_ultralytics.py` | [tests/test_pipeline_drift_vs_ultralytics.py](../packages/triton-deploy-tools/tests/test_pipeline_drift_vs_ultralytics.py) |
| `tools/tests/test_pipeline_perf.py` | [tests/test_pipeline_perf.py](../packages/triton-deploy-tools/tests/test_pipeline_perf.py) |
| `tools/tests/test_preprocessing_verify.py` | [tests/test_preprocessing_verify.py](../packages/triton-deploy-tools/tests/test_preprocessing_verify.py) |
| `tools/tests/test_repository.py` | [tests/test_repository.py](../packages/triton-deploy-tools/tests/test_repository.py) |
| `tools/tests/test_stream_populator.py` | [tests/test_stream_populator.py](../packages/triton-deploy-tools/tests/test_stream_populator.py) |
| `tools/triton_model_tools/__init__.py` | [src/triton_deploy_tools/__init__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/__init__.py) |
| `tools/triton_model_tools/__main__.py` | [src/triton_deploy_tools/__main__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/__main__.py) |
| `tools/triton_model_tools/api.py` | [src/triton_deploy_tools/api.py](../packages/triton-deploy-tools/src/triton_deploy_tools/api.py) |
| `tools/triton_model_tools/benchmarks/__init__.py` | [src/triton_deploy_tools/benchmarks/__init__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/benchmarks/__init__.py) |
| `tools/triton_model_tools/benchmarks/benchmark.py` | [src/triton_deploy_tools/benchmarks/benchmark.py](../packages/triton-deploy-tools/src/triton_deploy_tools/benchmarks/benchmark.py) |
| `tools/triton_model_tools/benchmarks/comparison.py` | [src/triton_deploy_tools/benchmarks/comparison.py](../packages/triton-deploy-tools/src/triton_deploy_tools/benchmarks/comparison.py) |
| `tools/triton_model_tools/benchmarks/fiftyone_export.py` | [src/triton_deploy_tools/benchmarks/fiftyone_export.py](../packages/triton-deploy-tools/src/triton_deploy_tools/benchmarks/fiftyone_export.py) |
| `tools/triton_model_tools/benchmarks/pipeline_benchmark.py` | [src/triton_deploy_tools/benchmarks/pipeline_benchmark.py](../packages/triton-deploy-tools/src/triton_deploy_tools/benchmarks/pipeline_benchmark.py) |
| `tools/triton_model_tools/benchmarks/stats.py` | [src/triton_deploy_tools/benchmarks/stats.py](../packages/triton-deploy-tools/src/triton_deploy_tools/benchmarks/stats.py) |
| `tools/triton_model_tools/cli/__init__.py` | [src/triton_deploy_tools/cli/__init__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/cli/__init__.py) |
| `tools/triton_model_tools/cli/_types.py` | [src/triton_deploy_tools/cli/_types.py](../packages/triton-deploy-tools/src/triton_deploy_tools/cli/_types.py) |
| `tools/triton_model_tools/cli/benchmark.py` | [src/triton_deploy_tools/cli/benchmark.py](../packages/triton-deploy-tools/src/triton_deploy_tools/cli/benchmark.py) |
| `tools/triton_model_tools/cli/compare_folders.py` | [src/triton_deploy_tools/cli/compare_folders.py](../packages/triton-deploy-tools/src/triton_deploy_tools/cli/compare_folders.py) |
| `tools/triton_model_tools/cli/compare_visual.py` | [src/triton_deploy_tools/cli/compare_visual.py](../packages/triton-deploy-tools/src/triton_deploy_tools/cli/compare_visual.py) |
| `tools/triton_model_tools/cli/convert.py` | [src/triton_deploy_tools/cli/convert.py](../packages/triton-deploy-tools/src/triton_deploy_tools/cli/convert.py) |
| `tools/triton_model_tools/cli/e2e_test.py` | [src/triton_deploy_tools/cli/e2e_test.py](../packages/triton-deploy-tools/src/triton_deploy_tools/cli/e2e_test.py) |
| `tools/triton_model_tools/cli/infer.py` | [src/triton_deploy_tools/cli/infer.py](../packages/triton-deploy-tools/src/triton_deploy_tools/cli/infer.py) |
| `tools/triton_model_tools/cli/predict.py` | [src/triton_deploy_tools/cli/predict.py](../packages/triton-deploy-tools/src/triton_deploy_tools/cli/predict.py) |
| `tools/triton_model_tools/export/__init__.py` | [src/triton_deploy_tools/export/__init__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/__init__.py) |
| `tools/triton_model_tools/export/classification_exporter.py` | [src/triton_deploy_tools/export/classification_exporter.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/classification_exporter.py) |
| `tools/triton_model_tools/export/converter.py` | [src/triton_deploy_tools/export/converter.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/converter.py) |
| `tools/triton_model_tools/export/dali.py` | [src/triton_deploy_tools/export/dali.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/dali.py) |
| `tools/triton_model_tools/export/exporter.py` | [src/triton_deploy_tools/export/exporter.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/exporter.py) |
| `tools/triton_model_tools/export/nms.py` | [src/triton_deploy_tools/export/nms.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/nms.py) |
| `tools/triton_model_tools/export/repository.py` | [src/triton_deploy_tools/export/repository.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/repository.py) |
| `tools/triton_model_tools/export/rescale.py` | [src/triton_deploy_tools/export/rescale.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/rescale.py) |
| `tools/triton_model_tools/export/scripts/nms_postprocess.py` | [src/triton_deploy_tools/export/scripts/nms_postprocess.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/scripts/nms_postprocess.py) |
| `tools/triton_model_tools/export/scripts/rescale_postprocess.py` | [src/triton_deploy_tools/export/scripts/rescale_postprocess.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/scripts/rescale_postprocess.py) |
| `tools/triton_model_tools/export/templates/dali_preprocess.py.j2` | [src/triton_deploy_tools/export/templates/dali_preprocess.py.j2](../packages/triton-deploy-tools/src/triton_deploy_tools/export/templates/dali_preprocess.py.j2) |
| `tools/triton_model_tools/export/validate.py` | [src/triton_deploy_tools/export/validate.py](../packages/triton-deploy-tools/src/triton_deploy_tools/export/validate.py) |
| `tools/triton_model_tools/inference/__init__.py` | [src/triton_deploy_tools/inference/__init__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/inference/__init__.py) |
| `tools/triton_model_tools/inference/_folder_inference_common.py` | [src/triton_deploy_tools/inference/_folder_inference_common.py](../packages/triton-deploy-tools/src/triton_deploy_tools/inference/_folder_inference_common.py) |
| `tools/triton_model_tools/inference/classification_bridge.py` | [src/triton_deploy_tools/inference/classification_bridge.py](../packages/triton-deploy-tools/src/triton_deploy_tools/inference/classification_bridge.py) |
| `tools/triton_model_tools/inference/client.py` | [src/triton_deploy_tools/inference/client.py](../packages/triton-deploy-tools/src/triton_deploy_tools/inference/client.py) |
| `tools/triton_model_tools/inference/detection_io.py` | [src/triton_deploy_tools/inference/detection_io.py](../packages/triton-deploy-tools/src/triton_deploy_tools/inference/detection_io.py) |
| `tools/triton_model_tools/inference/folder_inference.py` | [src/triton_deploy_tools/inference/folder_inference.py](../packages/triton-deploy-tools/src/triton_deploy_tools/inference/folder_inference.py) |
| `tools/triton_model_tools/inference/local_folder_inference.py` | [src/triton_deploy_tools/inference/local_folder_inference.py](../packages/triton-deploy-tools/src/triton_deploy_tools/inference/local_folder_inference.py) |
| `tools/triton_model_tools/inference/onnx_inference.py` | [src/triton_deploy_tools/inference/onnx_inference.py](../packages/triton-deploy-tools/src/triton_deploy_tools/inference/onnx_inference.py) |
| `tools/triton_model_tools/inference/predict.py` | [src/triton_deploy_tools/inference/predict.py](../packages/triton-deploy-tools/src/triton_deploy_tools/inference/predict.py) |
| `tools/triton_model_tools/inference/yolo_bridge.py` | [src/triton_deploy_tools/inference/yolo_bridge.py](../packages/triton-deploy-tools/src/triton_deploy_tools/inference/yolo_bridge.py) |
| `tools/triton_model_tools/models/__init__.py` | [src/triton_deploy_tools/models/__init__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/models/__init__.py) |
| `tools/triton_model_tools/models/classification.py` | [src/triton_deploy_tools/models/classification.py](../packages/triton-deploy-tools/src/triton_deploy_tools/models/classification.py) |
| `tools/triton_model_tools/models/constants.py` | [src/triton_deploy_tools/models/constants.py](../packages/triton-deploy-tools/src/triton_deploy_tools/models/constants.py) |
| `tools/triton_model_tools/models/default_models.yaml` | [src/triton_deploy_tools/models/default_models.yaml](../packages/triton-deploy-tools/src/triton_deploy_tools/models/default_models.yaml) |
| `tools/triton_model_tools/models/detection.py` | [src/triton_deploy_tools/models/detection.py](../packages/triton-deploy-tools/src/triton_deploy_tools/models/detection.py) |
| `tools/triton_model_tools/models/registry.py` | [src/triton_deploy_tools/models/registry.py](../packages/triton-deploy-tools/src/triton_deploy_tools/models/registry.py) |
| `tools/triton_model_tools/py.typed` | [src/triton_deploy_tools/py.typed](../packages/triton-deploy-tools/src/triton_deploy_tools/py.typed) |
| `tools/triton_model_tools/templates/config.pbtxt.j2` | [src/triton_deploy_tools/templates/config.pbtxt.j2](../packages/triton-deploy-tools/src/triton_deploy_tools/templates/config.pbtxt.j2) |
| `tools/triton_model_tools/testing/__init__.py` | [src/triton_deploy_tools/testing/__init__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/testing/__init__.py) |
| `tools/triton_model_tools/testing/e2e_test.py` | [src/triton_deploy_tools/testing/e2e_test.py](../packages/triton-deploy-tools/src/triton_deploy_tools/testing/e2e_test.py) |
| `tools/triton_model_tools/testing/generators.py` | [src/triton_deploy_tools/testing/generators.py](../packages/triton-deploy-tools/src/triton_deploy_tools/testing/generators.py) |
| `tools/triton_model_tools/testing/preprocessing_verify.py` | [src/triton_deploy_tools/testing/preprocessing_verify.py](../packages/triton-deploy-tools/src/triton_deploy_tools/testing/preprocessing_verify.py) |
| `tools/triton_model_tools/testing/stream_populator.py` | [src/triton_deploy_tools/testing/stream_populator.py](../packages/triton-deploy-tools/src/triton_deploy_tools/testing/stream_populator.py) |
| `tools/triton_model_tools/triton_config.py` | [src/triton_deploy_tools/triton_config.py](../packages/triton-deploy-tools/src/triton_deploy_tools/triton_config.py) |
| `shared/README.md` | [docs/migration.md](../docs/migration.md) |
| `shared/pyproject.toml` | [pyproject.toml](../packages/triton-deploy-tools/pyproject.toml) |
| `shared/tests/__init__.py` | [tests](../packages/triton-deploy-tools/tests) |
| `shared/triton_shared_models/__init__.py` | [src/triton_deploy_tools/_algorithms/__init__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/__init__.py) |
| `shared/triton_shared_models/classification/__init__.py` | [src/triton_deploy_tools/_algorithms/classification/__init__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/classification/__init__.py) |
| `shared/triton_shared_models/classification/models.py` | [src/triton_deploy_tools/_algorithms/classification/models.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/classification/models.py) |
| `shared/triton_shared_models/classification/postprocessing.py` | [src/triton_deploy_tools/_algorithms/classification/postprocessing.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/classification/postprocessing.py) |
| `shared/triton_shared_models/classification/preprocessing.py` | [src/triton_deploy_tools/_algorithms/classification/preprocessing.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/classification/preprocessing.py) |
| `shared/triton_shared_models/detection/__init__.py` | [src/triton_deploy_tools/_algorithms/detection/__init__.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/detection/__init__.py) |
| `shared/triton_shared_models/detection/models.py` | [src/triton_deploy_tools/_algorithms/detection/models.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/detection/models.py) |
| `shared/triton_shared_models/detection/postprocessing.py` | [src/triton_deploy_tools/_algorithms/detection/postprocessing.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/detection/postprocessing.py) |
| `shared/triton_shared_models/detection/preprocessing.py` | [src/triton_deploy_tools/_algorithms/detection/preprocessing.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/detection/preprocessing.py) |
| `shared/triton_shared_models/nms.py` | [src/triton_deploy_tools/_algorithms/nms.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/nms.py) |
| `shared/triton_shared_models/py.typed` | [src/triton_deploy_tools/_algorithms/py.typed](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/py.typed) |
| `shared/triton_shared_models/triton_types.py` | [src/triton_deploy_tools/_algorithms/triton_types.py](../packages/triton-deploy-tools/src/triton_deploy_tools/_algorithms/triton_types.py) |

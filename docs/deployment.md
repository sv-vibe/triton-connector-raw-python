# Triton and DALI profiles

Two profiles are supported as separate compatibility targets: Triton `25.03-py3` with client `2.56.*`, and `26.09-py3` with client `2.73.*`. The 25.03 client profile requires Python 3.12; the 26.09 profile supports Python 3.12 and 3.13. Install the matching uv workspace extra, never both together. Client compatibility tests alone do not prove GPU/DALI compatibility: use the real profile integration suite and record server image digests, client versions and hardware in dated evidence. The production worker does not require DALI, CUDA or Torch installed in its Python environment.

The model repository generator wraps an existing inference model with server-side JPEG decode/preprocessing and explicit postprocessing:

```bash
uv run triton-deploy-tools pipeline --repository-root model_repository --model detector --kind detection --profile 26.09
uv run triton-deploy-tools pipeline --repository-root model_repository --model classifier --kind classification --num-classes 1000 --profile 25.03
```

Use `--target-size` for detection, and `--inference-input`/`--inference-output` to match the exported model. The built-in classification wrapper uses ImageNet resize-short-edge 256, center-crop 224 and normalization, matching the migrated classification exporter; custom preprocessing requires a corresponding DALI model. Generated public model names are `<model>_worker`. `--end2end` declares detection output already shaped `[1,N,6]`; otherwise raw YOLO layout is postprocessed with NMS. Do not guess tensor semantics from output shape. The generator writes local artifacts and a model manifest; it does not deploy a server. Preserve the generated manifest's tensor names when copying into worker YAML.

Match actual inference tensor types with `--inference-input-dtype fp16|fp32` and `--inference-output-dtype fp16|fp32`. The Python equivalents are optional `build_worker_pipeline(..., inference_input_dtype=TritonDataType.TYPE_FP32, inference_output_dtype=TritonDataType.TYPE_FP32)` arguments. Each explicit dtype independently overrides the legacy `half` fallback: an omitted argument uses FP16 when `half=True`/`--half`, otherwise FP32. Unsupported types are rejected before repository files are written. DALI normalization follows the inference input dtype; NMS, classification and end-to-end rescaling consume the inference output dtype. Geometry, NMS output and public outputs remain FP32. An FP16 computation label does not imply FP16 I/O.

Built-in detection exposes FP32 `Nx6` rows: original `x1,y1,x2,y2,confidence,class_id`. Classification exposes a class vector `[C]`; the generator removes the physical inference batch dimension. Generated DALI ensembles accept UINT8 encoded JPEG/PNG with physical shape `[1,N]`, `max_batch_size=0` and manifest `input_shape: [1,-1]`. This singleton sample axis is required by the DALI backend. Per-sample preprocessing returns CHW, so its physical output is `[1,3,H,W]`; native geometry wires are `[1]` on 25.03 and `[1,1]` on 26.09. Legacy external geometry inputs remain `[1]`. Models using the worker's default flat encoded-byte contract can omit `input_shape`; an explicit `input_shape` specifies the complete wire shape. `max_batch_size` must match Triton configuration. Optional `output_shape` is the complete wire metadata shape, including a leading batch dimension when applicable; `-1` denotes a dynamic dimension. The worker validates metadata before requests and the returned model identity/shape before decoding.

Both preprocessing paths disable resize antialiasing to match OpenCV linear interpolation. Shape and scale arithmetic use FLOAT64 to match Python rounding before conversion to FLOAT resize arguments and FP32 geometry. Detection preserves half-even resized dimensions and floors padding anchors; classification floors short-edge resized dimensions and crop centers. Mixed-decoder CPU thread affinity defaults to false, allowing the operating system to schedule threads without requiring NVML affinity support. Use `--decoder-affine` on `pipeline` or `convert`, or `DaliPipelineConfig(decoder_affine=True)`, to opt in where CPU affinity is available.

For GPU checks, install Docker and matching NVIDIA support and run:

```bash
RUN_TRITON_GPU=1 uv run pytest tests/integration/test_triton_profiles.py -m gpu
```

Cold graph initialization may require warm-up or an explicit client/request timeout appropriate to the model; the generator does not change production timeout defaults.

The suite uses deterministic fixture inference behind real DALI and checks JPEG bytes/file loading, odd/portrait/landscape images, pixel coordinate restoration, classification, version identity and statistics. It tests the serving contract, not model accuracy. Separate real-checkpoint parity/evaluation is required when adopting particular exported weights. Optional migrated tests that need local model weights remain explicitly skipped when those assets are unavailable.

The migrated tools provide export, conversion, local/served folder inference, comparison, FiftyOne export, preprocessing verification, benchmark and stream utilities. See `triton-deploy-tools --help` and [the migration inventory](migration.md). Install extras on the tools package as needed: `export`, `onnx`, `inference`, `visualization`, `pipeline`, or `dali`. Keep worker deployment minimal; DALI pipelines are normally built/loaded inside the corresponding Triton container.

## TensorRT 11 export

Install the tools' optional `tensorrt11` extra (`triton-deploy-tools[tensorrt11]`) for NVIDIA ModelOpt ONNX conversion, alongside the export dependencies. Install the TensorRT Python SDK separately, matching the target Triton server. The workspace declares `tensorrt11` incompatible with `triton-25-03` because their dependency requirements conflict; use separate environments for these targets.

With TensorRT 11 or newer, `convert --format tensorrt --half` exports FP32 ONNX, applies ModelOpt AutoCast with FP32 I/O, then builds a native strongly typed engine. Older TensorRT versions retain the existing Ultralytics engine export path. Optional `--trt-calibration-data` accepts a ModelOpt `.npz` file, Polygraphy `.json` input data, or a directory of `.npz` batches; repeat `--trt-fp32-node` with node-name regular expressions to preserve sensitive operations in FP32. These options require TensorRT 11+, TensorRT export and `--half`.

```bash
uv run --no-sync triton-deploy-tools convert \
  --weights checkpoints/detector.pt --repository-root model_repository \
  --name detector_mixed --format tensorrt --half --imgsz 640 \
  --trt-calibration-data calibration/images.npz \
  --trt-fp32-node '.*score.*' --trt-fp32-node '.*decode.*'
```

Choose exclusion expressions from the exported graph's actual node names and validate accuracy. The Python API uses `TensorRTBuildOptions(calibration_data=..., fp32_nodes=(...))` through the export/conversion APIs. `build_tensorrt_from_onnx` in `triton_deploy_tools.export.tensorrt_build` can also build directly from a retained FP32 ONNX export; its caller owns `config.pbtxt`.

Retain the complete generated model directory: `source.onnx`, `converted.onnx`, `1/model.plan`, `tensorrt-layers.json`, optional `calibration-data.json` inventory and `tensorrt-build.json`. Calibration tensor files remain at their supplied location; preserve them separately to reproduce conversion. Use a bounded representative calibration subset: ModelOpt retains intermediate activations for all supplied batches before aggregating statistics. The manifest binds artifact hashes, SDK versions, precision policy, optimization profile, actual tensor specifications and inspector evidence of FP16 arithmetic. A plan that executes only FP32 arithmetic cannot qualify as FP16. The reference runner verifies this evidence and the tensor configuration before accepting a native TensorRT candidate. This evidence requirement also applies to pre-existing TensorRT exports: a legacy engine without the manifest cannot use this reference qualification runner and needs a new evidence-backed build. Build validation establishes artifact and precision provenance; numerical qualification requires the separate parity and accuracy gates in [the performance guide](performance.md).

## Performance configuration

[Performance tuning](performance.md) preserves the single-image ensemble contract. Configure dynamic batching only on the composing inference model, and match exported batch capacity and precision to its advertised Triton configuration. Worker concurrency supplies independent requests; it does not assemble client batches.

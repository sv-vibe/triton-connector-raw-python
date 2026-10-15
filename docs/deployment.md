# Triton and DALI profiles

Two profiles are supported as separate compatibility targets: Triton `25.03-py3` with client `2.56.*`, and `26.09-py3` with client `2.73.*`. The 25.03 client profile requires Python 3.12; the 26.09 profile supports Python 3.12 and 3.13. Install the matching uv workspace extra, never both together. Client compatibility tests alone do not prove GPU/DALI compatibility: use the real profile integration suite and record server image digests, client versions and hardware in dated evidence. The production worker does not require DALI, CUDA or Torch installed in its Python environment.

The model repository generator wraps an existing inference model with server-side JPEG decode/preprocessing and explicit postprocessing:

```bash
uv run triton-deploy-tools pipeline --repository-root model_repository --model detector --kind detection --profile 26.09
uv run triton-deploy-tools pipeline --repository-root model_repository --model classifier --kind classification --num-classes 1000 --profile 25.03
```

Use `--target-size` for detection, and `--inference-input`/`--inference-output` to match the exported model. The built-in classification wrapper uses ImageNet resize-short-edge 256, center-crop 224 and normalization, matching the migrated classification exporter; custom preprocessing requires a corresponding DALI model. Generated public model names are `<model>_worker`. `--end2end` declares detection output already shaped `[1,N,6]`; otherwise raw YOLO layout is postprocessed with NMS. `--half` declares FP16 inference tensors. Do not guess tensor semantics from output shape. The generator writes local artifacts and a model manifest; it does not deploy a server. Preserve the generated manifest's tensor names when copying into worker YAML.

Built-in detection exposes FP32 `Nx6` rows: original `x1,y1,x2,y2,confidence,class_id`. Classification exposes a class vector `[C]`; the generator removes the physical inference batch dimension. Generated DALI ensembles accept UINT8 encoded JPEG/PNG with physical shape `[1,N]`, `max_batch_size=0` and manifest `input_shape: [1,-1]`. This singleton sample axis is required by the DALI backend. Per-sample preprocessing returns CHW, so its physical output is `[1,3,H,W]`; native geometry wires are `[1]` on 25.03 and `[1,1]` on 26.09. Legacy external geometry inputs remain `[1]`. Models using the worker's default flat encoded-byte contract can omit `input_shape`; an explicit `input_shape` specifies the complete wire shape. `max_batch_size` must match Triton configuration. Optional `output_shape` is the complete wire metadata shape, including a leading batch dimension when applicable; `-1` denotes a dynamic dimension. The worker validates metadata before requests and the returned model identity/shape before decoding.

Both preprocessing paths disable resize antialiasing to match OpenCV linear interpolation. Shape and scale arithmetic use FLOAT64 to match Python rounding before conversion to FLOAT resize arguments and FP32 geometry. Detection preserves half-even resized dimensions and floors padding anchors; classification floors short-edge resized dimensions and crop centers. Mixed-decoder CPU thread affinity defaults to false, allowing the operating system to schedule threads without requiring NVML affinity support. Use `--decoder-affine` on `pipeline` or `convert`, or `DaliPipelineConfig(decoder_affine=True)`, to opt in where CPU affinity is available.

For GPU checks, install Docker and matching NVIDIA support and run:

```bash
RUN_TRITON_GPU=1 uv run pytest tests/integration/test_triton_profiles.py -m gpu
```

Cold graph initialization may require warm-up or an explicit client/request timeout appropriate to the model; the generator does not change production timeout defaults.

The suite uses deterministic fixture inference behind real DALI and checks JPEG bytes/file loading, odd/portrait/landscape images, pixel coordinate restoration, classification, version identity and statistics. It tests the serving contract, not model accuracy. Separate real-checkpoint parity/evaluation is required when adopting particular exported weights. Optional migrated tests that need local model weights remain explicitly skipped when those assets are unavailable.

The migrated tools provide export, conversion, local/served folder inference, comparison, FiftyOne export, preprocessing verification, benchmark and stream utilities. See `triton-deploy-tools --help` and [the migration inventory](migration.md). Install extras on the tools package as needed: `export`, `onnx`, `inference`, `visualization`, `pipeline`, or `dali`. Keep worker deployment minimal; DALI pipelines are normally built/loaded inside the corresponding Triton container.

## Performance configuration

[Performance tuning](performance.md) preserves the single-image ensemble contract. Configure dynamic batching only on the composing inference model, and match exported batch capacity and precision to its advertised Triton configuration. Worker concurrency supplies independent requests; it does not assemble client batches.

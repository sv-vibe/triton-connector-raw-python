"""Native strongly typed TensorRT builds, isolated from mandatory runtime imports."""

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, ConfigDict, field_validator

from triton_deploy_tools._optional import sdk
from triton_deploy_tools.export.tensorrt import inspect_tensorrt_model
from triton_deploy_tools.export.tensorrt_manifest import (
    ArtifactIdentity,
    OptimizationProfile,
    TensorRTBuildManifest,
    artifact_identity,
    fp16_compute_layers,
    validate_tensorrt_build,
)

NATIVE_TENSORRT_MAJOR = 11


class TensorRTBuildOptions(BaseModel):
    """Accuracy policy for ONNX mixed precision before a TensorRT 11 build."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    calibration_data: Path | None = None
    fp32_nodes: tuple[str, ...] = ()

    @field_validator("fp32_nodes")
    @classmethod
    def validate_nodes(cls, nodes: tuple[str, ...]) -> tuple[str, ...]:
        """Reject empty exclusion expressions rather than excluding the whole graph."""
        if any(not node.strip() for node in nodes):
            raise ValueError("FP32 node expressions cannot be empty")
        return nodes


def tensorrt_major_version() -> int:
    """Load TensorRT only for an explicit engine export, with actionable SDK errors."""
    try:
        return int(str(sdk("tensorrt", "tensorrt11").__version__).split(".", maxsplit=1)[0])
    except ImportError as exc:
        raise ImportError(
            "Install the TensorRT Python SDK matching the target Triton server to export engines"
        ) from exc


def _copy(source: Path, destination: Path) -> None:
    if source.resolve() != destination.resolve():
        shutil.copyfile(source, destination)


def _configure_input_profile(
    builder: Any,  # noqa: ANN401 - opaque TensorRT builder.
    network: Any,  # noqa: ANN401 - opaque TensorRT network.
    config: Any,  # noqa: ANN401 - opaque TensorRT configuration.
    image_shape: tuple[int, int, int],
    max_batch_size: int,
) -> OptimizationProfile:
    """Validate source capacity and specialize image axes before adding a profile."""
    tensor = network.get_input(0)
    shape = tuple(int(dim) for dim in tensor.shape)
    if len(shape) != len(image_shape) + 1 or any(
        actual not in {-1, expected} for actual, expected in zip(shape[1:], image_shape, strict=True)
    ):
        raise ValueError("TensorRT ONNX input does not match requested image dimensions")
    batch = max_batch_size or 1
    if shape[0] != -1 and shape[0] != 1:
        raise ValueError("TensorRT ONNX input must have batch one or a dynamic batch axis")
    if max_batch_size and shape[0] != -1:
        raise ValueError("TensorRT batched serving requires a dynamic ONNX batch axis")
    # Specialize H/W and channels; only batch is dynamic in the serving contract.
    tensor.shape = (-1 if max_batch_size else 1, *image_shape)
    profile = OptimizationProfile(
        minimum=(1, *image_shape),
        optimum=(max(1, batch // 2), *image_shape),
        maximum=(batch, *image_shape),
    )
    if max_batch_size:
        optimization = builder.create_optimization_profile()
        if optimization.set_shape(str(tensor.name), profile.minimum, profile.optimum, profile.maximum) is False:
            raise ValueError("TensorRT rejected the requested optimization profile")
        if int(config.add_optimization_profile(optimization)) < 0:
            raise ValueError("TensorRT could not add the requested optimization profile")
    return profile


def _native_plan(
    trt: Any,  # noqa: ANN401 - opaque optional TensorRT SDK boundary.
    onnx_path: Path,
    engine_path: Path,
    *,
    image_shape: tuple[int, int, int],
    max_batch_size: int,
) -> tuple[OptimizationProfile, str]:
    messages: list[str] = []

    def log(_self: object, severity: object, message: str) -> None:
        messages.append(message)
        logger.debug("TensorRT {}: {}", severity, message)

    # Vendor ILogger is an optional extension type; dynamic construction keeps its
    # untyped class hierarchy out of the statically checked public module surface.
    logger_type = type("BuildLogger", (trt.ILogger,), {"log": log})
    diagnostics = logger_type()
    builder = trt.Builder(diagnostics)
    network = builder.create_network()
    config = builder.create_builder_config()
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    parser = trt.OnnxParser(network, diagnostics)
    if not parser.parse_from_file(str(onnx_path)):
        errors = [str(parser.get_error(index)) for index in range(int(parser.num_errors))]
        raise ValueError("TensorRT ONNX parsing failed: " + "\n".join([*errors, *messages]))
    if int(network.num_inputs) != 1:
        raise ValueError("YOLO serving requires exactly one TensorRT network input")
    profile = _configure_input_profile(builder, network, config, image_shape, max_batch_size)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise ValueError("TensorRT engine build failed: " + "\n".join(messages))
    engine_path.write_bytes(bytes(serialized))
    runtime = trt.Runtime(diagnostics)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise ValueError("TensorRT could not deserialize its newly built engine: " + "\n".join(messages))
    inspector = engine.create_engine_inspector()
    report = str(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    return profile, report


def _calibration_inventory(model_dir: Path, source: Path) -> ArtifactIdentity:
    """Bind calibration bytes without copying a potentially large dataset."""
    files = sorted(path for path in source.rglob("*") if path.is_file()) if source.is_dir() else [source]
    if not files:
        raise ValueError("TensorRT calibration data directory is empty")
    root = source if source.is_dir() else source.parent
    inventory = {
        "source": str(source.resolve()),
        "files": [
            {"path": path.relative_to(root).as_posix(), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path in files
        ],
    }
    inventory_path = model_dir / "calibration-data.json"
    inventory_path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n")
    return artifact_identity(model_dir, inventory_path)


def build_tensorrt_from_onnx(  # noqa: PLR0913 - public explicit build contract.
    onnx_path: Path,
    model_dir: Path,
    *,
    half: bool = True,
    max_batch_size: int = 8,
    image_shape: tuple[int, int, int] = (3, 640, 640),
    tensorrt_options: TensorRTBuildOptions | None = None,
) -> TensorRTBuildManifest:
    """Build a TensorRT 11 plan and evidence without changing Triton scheduling.

    The caller owns config.pbtxt. The source is retained, mixed precision preserves
    FP32 I/O, and the single optimization profile covers batches one through max.
    TensorRT 11 is strongly typed by default; removed precision flags are never used.
    """
    if max_batch_size < 0 or any(dim <= 0 for dim in image_shape):
        raise ValueError("TensorRT build requires nonnegative batch size and positive image dimensions")
    reserved = [
        model_dir / name
        for name in (
            "converted.onnx",
            "1/model.plan",
            "tensorrt-layers.json",
            "tensorrt-build.json",
            "calibration-data.json",
        )
    ]
    if onnx_path.resolve() in {path.resolve() for path in reserved}:
        raise ValueError("TensorRT build would overwrite the supplied source ONNX; choose a separate model directory")
    options = tensorrt_options or TensorRTBuildOptions()
    if not half and (options.calibration_data is not None or options.fp32_nodes):
        raise ValueError("TensorRT mixed precision options require half=True")
    trt = sdk("tensorrt", "tensorrt11")
    if int(str(trt.__version__).split(".", maxsplit=1)[0]) < NATIVE_TENSORRT_MAJOR:
        raise ValueError("Native strongly typed build requires TensorRT >=11")
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "1").mkdir(exist_ok=True)
    source = model_dir / "source.onnx"
    converted = model_dir / "converted.onnx"
    original_hash = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    _copy(onnx_path, source)
    onnx = sdk("onnx", "export")
    source_model = onnx.load(str(source))
    for tensor in [*source_model.graph.input, *source_model.graph.output]:
        if int(tensor.type.tensor_type.elem_type) != 1:
            raise ValueError("Native TensorRT source ONNX must have FP32 input and output tensors")
    calibration = None
    modelopt_version = None
    if half:
        if options.calibration_data is not None:
            calibration = _calibration_inventory(model_dir, options.calibration_data)
        modelopt = sdk("modelopt", "tensorrt11")
        modelopt_version = str(modelopt.__version__)
        mixed = sdk("modelopt.onnx.autocast", "tensorrt11").convert_to_mixed_precision(
            str(source),
            low_precision_type="fp16",
            keep_io_types=True,
            calibration_data=str(options.calibration_data) if options.calibration_data is not None else None,
            nodes_to_exclude=list(options.fp32_nodes),
        )
        onnx.save_model(mixed, str(converted))
    else:
        _copy(source, converted)
    engine_path = model_dir / "1/model.plan"
    profile, report = _native_plan(trt, converted, engine_path, image_shape=image_shape, max_batch_size=max_batch_size)
    _, inputs, outputs = inspect_tensorrt_model(engine_path, max_batch_size=max_batch_size, image_shape=image_shape)
    report_path = model_dir / "tensorrt-layers.json"
    report_path.write_text(report)
    manifest = TensorRTBuildManifest(
        precision="fp16" if half else "fp32",
        engine=artifact_identity(model_dir, engine_path),
        source_onnx=artifact_identity(model_dir, source),
        converted_onnx=artifact_identity(model_dir, converted),
        layer_report=artifact_identity(model_dir, report_path),
        original_source_sha256=original_hash,
        calibration_data=calibration,
        tensorrt_version=str(trt.__version__),
        modelopt_version=modelopt_version,
        fp32_nodes=options.fp32_nodes,
        profile=profile,
        input_spec=inputs[0],
        output_spec=outputs[0],
        fp16_compute_layers=fp16_compute_layers(report),
    )
    (model_dir / "tensorrt-build.json").write_text(manifest.model_dump_json(indent=2) + "\n")
    return validate_tensorrt_build(
        model_dir, expected_precision=manifest.precision, input_spec=inputs[0], output_spec=outputs[0]
    )

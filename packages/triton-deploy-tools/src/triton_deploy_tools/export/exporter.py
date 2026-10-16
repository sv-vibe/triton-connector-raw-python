"""Core export logic: Ultralytics YOLO -> ONNX/TensorRT -> Triton model repository."""

from pathlib import Path
from typing import Any, Literal

from loguru import logger

from triton_deploy_tools._optional import sdk
from triton_deploy_tools.export.repository import build_model_directory
from triton_deploy_tools.export.tensorrt import inspect_tensorrt_model
from triton_deploy_tools.export.tensorrt_build import (
    NATIVE_TENSORRT_MAJOR,
    TensorRTBuildOptions,
    build_tensorrt_from_onnx,
    tensorrt_major_version,
)
from triton_deploy_tools.models import (
    EXPORT_FORMAT_TO_FILENAME,
    EXPORT_FORMAT_TO_PLATFORM,
    DynamicBatchingConfig,
    ExportFormat,
    OptimizationConfig,
    TritonDataType,
    TritonModelConfig,
    TritonTensorSpec,
)
from triton_deploy_tools.models.registry import YoloModelVariant


def YOLO(model: str) -> Any:  # noqa: N802, ANN401 - opaque optional vendor SDK boundary
    """Construct the optional Ultralytics model at the export boundary."""
    return sdk("ultralytics", "export").YOLO(model)


ONNX_DTYPE_TO_TRITON: dict[int, TritonDataType] = {
    1: TritonDataType.TYPE_FP32,
    10: TritonDataType.TYPE_FP16,
    2: TritonDataType.TYPE_UINT8,
    3: TritonDataType.TYPE_INT8,
    5: TritonDataType.TYPE_INT16,
    6: TritonDataType.TYPE_INT32,
    7: TritonDataType.TYPE_INT64,
    9: TritonDataType.TYPE_BOOL,
}

TENSORRT_NAME_SUFFIX = "_trt"
DEFAULT_PREFERRED_BATCH_SIZE: list[int] = [1, 2, 4, 8]


def _extract_tensor_spec(
    tensor: Any,  # noqa: ANN401 - opaque optional vendor SDK boundary
) -> TritonTensorSpec:
    """Extract tensor name, dtype, and shape from an ONNX graph tensor."""
    name = tensor.name

    if isinstance(tensor, sdk("onnx", "export").TensorProto):
        data_type = ONNX_DTYPE_TO_TRITON.get(tensor.data_type, TritonDataType.TYPE_FP32)
        dims = list(tensor.dims)
    else:
        type_proto = tensor.type.tensor_type
        data_type = ONNX_DTYPE_TO_TRITON.get(type_proto.elem_type, TritonDataType.TYPE_FP32)
        dims = [dim.dim_value if dim.dim_value > 0 else -1 for dim in type_proto.shape.dim]

    return TritonTensorSpec(name=name, data_type=data_type, dims=dims)


def inspect_onnx_model(
    onnx_path: Path,
) -> tuple[list[TritonTensorSpec], list[TritonTensorSpec]]:
    """Inspect an ONNX model file and extract input/output tensor specifications.

    Args:
        onnx_path: Path to the ONNX model file.

    Returns:
        Tuple of (input_specs, output_specs) extracted from the ONNX graph.

    """
    model = sdk("onnx", "export").load(str(onnx_path))
    inputs = [_extract_tensor_spec(inp) for inp in model.graph.input]
    outputs = [_extract_tensor_spec(out) for out in model.graph.output]

    for spec in [*inputs, *outputs]:
        logger.debug("  {} {} {}", spec.name, spec.data_type, spec.dims)

    return inputs, outputs


def _strip_batch_dim(specs: list[TritonTensorSpec]) -> list[TritonTensorSpec]:
    """Validate and remove the dynamic batch axis without silently dropping tensors."""
    for spec in specs:
        if not spec.dims[1:] or spec.dims[0] != -1:
            raise ValueError(f"Tensor {spec.name} requires a dynamic batch dimension")
    return [TritonTensorSpec(name=spec.name, data_type=spec.data_type, dims=spec.dims[1:]) for spec in specs]


def _serving_config(  # noqa: PLR0913 - shared validation of the public exporter arguments.
    name: str,
    *,
    enable_dynamic_batching: bool,
    max_batch_size: int,
    preferred_batch_size: list[int] | None,
    max_queue_delay_microseconds: int,
    instance_count: int,
) -> TritonModelConfig:
    if max_batch_size < 0:
        raise ValueError("Maximum batch size cannot be negative")
    if not enable_dynamic_batching and (max_queue_delay_microseconds or preferred_batch_size):
        raise ValueError("Queue delay and preferred batch sizes require dynamic batching")
    preferred = (
        [size for size in DEFAULT_PREFERRED_BATCH_SIZE if size <= max_batch_size]
        if preferred_batch_size is None
        else preferred_batch_size
    )
    batching = (
        DynamicBatchingConfig(
            max_queue_delay_microseconds=max_queue_delay_microseconds,
            preferred_batch_size=preferred,
        )
        if enable_dynamic_batching
        else None
    )
    return TritonModelConfig(
        name=name,
        inputs=[],
        outputs=[],
        max_batch_size=max_batch_size if enable_dynamic_batching else 0,
        dynamic_batching=batching,
        instance_count=instance_count,
    )


def _export_onnx(  # noqa: PLR0913
    variant: YoloModelVariant,
    repository_root: Path,
    *,
    half: bool = False,
    enable_dynamic_batching: bool = True,
    max_batch_size: int = 8,
    preferred_batch_size: list[int] | None = None,
    max_queue_delay_microseconds: int = 0,
    instance_count: int = 1,
    trt_acceleration: bool = False,
) -> Path:
    """Export a YOLO model to ONNX and build its Triton repository entry.

    Args:
        variant: YOLO model variant specification.
        repository_root: Root path of the Triton model repository.
        half: If True, export ONNX model in FP16 precision.
        enable_dynamic_batching: If True, configure Triton dynamic batching.
        max_batch_size: Maximum batch size when dynamic batching is enabled.
        preferred_batch_size: Preferred batch sizes for dynamic batching scheduler.
        max_queue_delay_microseconds: Maximum server-side batch formation delay.
        instance_count: Number of inference model instances.
        trt_acceleration: If True, add TensorRT execution accelerator to config.

    Returns:
        Path to the created Triton model directory.

    """
    logger.info("Exporting {} (ONNX, half={}) from {}", variant.name, half, variant.ultralytics_model)

    config = _serving_config(
        variant.name,
        enable_dynamic_batching=enable_dynamic_batching,
        max_batch_size=max_batch_size,
        preferred_batch_size=preferred_batch_size,
        max_queue_delay_microseconds=max_queue_delay_microseconds,
        instance_count=instance_count,
    )
    export_kwargs = dict(variant.export_kwargs)
    export_kwargs["dynamic"] = enable_dynamic_batching
    export_kwargs["batch"] = max_batch_size if enable_dynamic_batching else 1

    yolo_model = YOLO(variant.ultralytics_model)
    onnx_path_str: str = yolo_model.export(
        format="onnx",
        imgsz=list(variant.resolved_imgsz),
        half=half,
        **export_kwargs,
    )
    onnx_path = Path(onnx_path_str)
    logger.info("ONNX exported to {}", onnx_path)

    logger.info("Inspecting ONNX model tensors:")
    inputs, outputs = inspect_onnx_model(onnx_path)

    if enable_dynamic_batching:
        inputs = _strip_batch_dim(inputs)
        outputs = _strip_batch_dim(outputs)

    optimization: OptimizationConfig | None = None
    if trt_acceleration:
        optimization = OptimizationConfig(trt_acceleration=True)
        logger.info("TensorRT execution accelerator enabled for ONNX model")

    config = TritonModelConfig(
        name=variant.name,
        platform=EXPORT_FORMAT_TO_PLATFORM[ExportFormat.ONNX],
        inputs=inputs,
        outputs=outputs,
        max_batch_size=config.max_batch_size,
        dynamic_batching=config.dynamic_batching,
        instance_count=config.instance_count,
        optimization=optimization,
    )

    model_dir = build_model_directory(
        repository_root,
        config,
        model_source=onnx_path,
        model_filename=EXPORT_FORMAT_TO_FILENAME[ExportFormat.ONNX],
    )

    final_onnx = model_dir / "1" / EXPORT_FORMAT_TO_FILENAME[ExportFormat.ONNX]
    if onnx_path.resolve() != final_onnx.resolve():
        onnx_path.unlink()
        logger.info("Cleaned up intermediate ONNX file: {}", onnx_path)

    return model_dir


def _export_tensorrt(  # noqa: PLR0913
    variant: YoloModelVariant,
    repository_root: Path,
    *,
    half: bool = True,
    enable_dynamic_batching: bool = True,
    max_batch_size: int = 8,
    preferred_batch_size: list[int] | None = None,
    max_queue_delay_microseconds: int = 0,
    instance_count: int = 1,
    tensorrt_options: TensorRTBuildOptions | None = None,
) -> Path:
    """Export a YOLO model to TensorRT engine and build its Triton repository entry.

    Uses FP16 precision by default for optimal GPU inference performance.

    Args:
        variant: YOLO model variant specification.
        repository_root: Root path of the Triton model repository.
        half: If True (default), export TensorRT engine in FP16 precision.
        enable_dynamic_batching: If True, configure Triton dynamic batching.
        max_batch_size: Maximum batch size when dynamic batching is enabled.
        preferred_batch_size: Preferred batch sizes for dynamic batching scheduler.
        max_queue_delay_microseconds: Maximum server-side batch formation delay.
        instance_count: Number of inference model instances.
        tensorrt_options: Optional TensorRT 11 mixed precision accuracy policy.

    Returns:
        Path to the created Triton model directory.

    """
    trt_model_name = f"{variant.name}{TENSORRT_NAME_SUFFIX}"
    logger.info("Exporting {} (TensorRT, half={}) from {}", trt_model_name, half, variant.ultralytics_model)

    config = _serving_config(
        variant.name,
        enable_dynamic_batching=enable_dynamic_batching,
        max_batch_size=max_batch_size,
        preferred_batch_size=preferred_batch_size,
        max_queue_delay_microseconds=max_queue_delay_microseconds,
        instance_count=instance_count,
    )
    export_kwargs = dict(variant.export_kwargs)
    export_kwargs["dynamic"] = enable_dynamic_batching
    export_kwargs["batch"] = max_batch_size if enable_dynamic_batching else 1

    yolo_model = YOLO(variant.ultralytics_model)
    if tensorrt_major_version() >= NATIVE_TENSORRT_MAJOR:
        onnx_path = Path(
            yolo_model.export(
                format="onnx",
                imgsz=list(variant.resolved_imgsz),
                half=False,
                **export_kwargs,
            )
        )
        manifest = build_tensorrt_from_onnx(
            onnx_path,
            repository_root / trt_model_name,
            half=half,
            max_batch_size=config.max_batch_size,
            image_shape=(3, *variant.resolved_imgsz),
            tensorrt_options=tensorrt_options,
        )
        engine_path = repository_root / trt_model_name / "1/model.plan"
        plan = engine_path.read_bytes()
        inputs, outputs = [manifest.input_spec], [manifest.output_spec]
    else:
        if tensorrt_options is not None and (
            tensorrt_options.calibration_data is not None or tensorrt_options.fp32_nodes
        ):
            raise ValueError("TensorRT mixed precision options require TensorRT >=11")
        engine_path = Path(
            yolo_model.export(
                format="engine",
                imgsz=list(variant.resolved_imgsz),
                half=half,
                **export_kwargs,
            )
        )
        logger.info("TensorRT engine exported to {}", engine_path)
        plan, inputs, outputs = inspect_tensorrt_model(
            engine_path,
            max_batch_size=config.max_batch_size,
            image_shape=(3, *variant.resolved_imgsz),
        )
    if enable_dynamic_batching:
        inputs = _strip_batch_dim(inputs)
        outputs = _strip_batch_dim(outputs)

    config = TritonModelConfig(
        name=trt_model_name,
        platform=EXPORT_FORMAT_TO_PLATFORM[ExportFormat.TENSORRT],
        inputs=inputs,
        outputs=outputs,
        max_batch_size=config.max_batch_size,
        dynamic_batching=config.dynamic_batching,
        instance_count=config.instance_count,
    )

    model_dir = build_model_directory(
        repository_root,
        config,
        model_source=engine_path,
        model_filename=EXPORT_FORMAT_TO_FILENAME[ExportFormat.TENSORRT],
    )

    final_engine = model_dir / "1" / EXPORT_FORMAT_TO_FILENAME[ExportFormat.TENSORRT]
    final_engine.write_bytes(plan)
    if engine_path.resolve() != final_engine.resolve():
        engine_path.unlink()
        logger.info("Cleaned up intermediate TensorRT engine file: {}", engine_path)

    return model_dir


def export_model(  # noqa: PLR0913
    variant: YoloModelVariant,
    repository_root: Path,
    fmt: Literal["onnx", "tensorrt", "all"] = "onnx",
    *,
    half: bool = False,
    enable_dynamic_batching: bool = True,
    max_batch_size: int = 8,
    preferred_batch_size: list[int] | None = None,
    max_queue_delay_microseconds: int = 0,
    instance_count: int = 1,
    trt_acceleration: bool = False,
    tensorrt_options: TensorRTBuildOptions | None = None,
) -> list[Path]:
    """Export a single YOLO model in the requested format(s) and build Triton entries.

    Args:
        variant: YOLO model variant specification.
        repository_root: Root path of the Triton model repository.
        fmt: Export format - "onnx", "tensorrt", or "all" for both.
        half: If True, export in FP16 precision. For ONNX defaults to FP32,
            and TensorRT respects the same explicit precision choice.
        enable_dynamic_batching: If True, configure Triton dynamic batching.
        max_batch_size: Maximum batch size when dynamic batching is enabled.
        preferred_batch_size: Preferred batch sizes for dynamic batching scheduler.
        max_queue_delay_microseconds: Maximum server-side batch formation delay.
        instance_count: Number of inference model instances.
        trt_acceleration: If True, add TensorRT execution accelerator to ONNX config.
        tensorrt_options: Optional TensorRT 11 mixed precision accuracy policy.

    Returns:
        List of paths to created Triton model directories.

    """
    if (
        tensorrt_options is not None
        and (tensorrt_options.calibration_data is not None or tensorrt_options.fp32_nodes)
        and (fmt == "onnx" or not half)
    ):
        raise ValueError("TensorRT mixed precision options require a TensorRT format and half=True")
    results: list[Path] = []
    if fmt in ("onnx", "all"):
        results.append(
            _export_onnx(
                variant,
                repository_root,
                half=half,
                enable_dynamic_batching=enable_dynamic_batching,
                max_batch_size=max_batch_size,
                preferred_batch_size=preferred_batch_size,
                max_queue_delay_microseconds=max_queue_delay_microseconds,
                instance_count=instance_count,
                trt_acceleration=trt_acceleration,
            )
        )
    if fmt in ("tensorrt", "all"):
        results.append(
            _export_tensorrt(
                variant,
                repository_root,
                half=half,
                enable_dynamic_batching=enable_dynamic_batching,
                max_batch_size=max_batch_size,
                preferred_batch_size=preferred_batch_size,
                max_queue_delay_microseconds=max_queue_delay_microseconds,
                instance_count=instance_count,
                tensorrt_options=tensorrt_options,
            )
        )
    return results

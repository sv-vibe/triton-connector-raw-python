"""Convert YOLO .pt weights to Triton model repository format."""

from pathlib import Path
from typing import Any, Literal

from loguru import logger

from triton_deploy_tools.export.exporter import export_model
from triton_deploy_tools.export.tensorrt_build import TensorRTBuildOptions
from triton_deploy_tools.models.registry import YoloModelVariant


def convert_model(  # noqa: PLR0913
    weights_path: Path,
    repository_root: Path,
    *,
    name: str | None = None,
    imgsz: int | tuple[int, int] = 640,
    rect: bool = True,
    fmt: Literal["onnx", "tensorrt", "all"] = "onnx",
    half: bool = False,
    end2end: bool = False,
    export_kwargs: dict[str, Any] | None = None,
    enable_dynamic_batching: bool = True,
    max_batch_size: int = 8,
    preferred_batch_size: list[int] | None = None,
    max_queue_delay_microseconds: int = 0,
    instance_count: int = 1,
    trt_acceleration: bool = False,
    tensorrt_options: TensorRTBuildOptions | None = None,
) -> list[Path]:
    """Convert a YOLO .pt model to Triton repository format.

    Args:
        weights_path: Path to YOLO .pt weights file.
        repository_root: Root path of the Triton model repository.
        name: Model name in repository. Defaults to weights filename stem.
        imgsz: Input image size. Int for square, tuple (H, W) for rectangular.
        rect: Pass rect=True to ultralytics export for rectangular inference.
        fmt: Export format - "onnx", "tensorrt", or "all".
        half: Export in FP16 precision.
        end2end: Export with end-to-end NMS.
        export_kwargs: Additional kwargs for ultralytics export.
        enable_dynamic_batching: Enable Triton dynamic batching.
        max_batch_size: Maximum batch size for dynamic batching.
        preferred_batch_size: Preferred batch sizes for dynamic batching scheduler.
        max_queue_delay_microseconds: Maximum server-side batch formation delay.
        instance_count: Number of inference model instances.
        trt_acceleration: Enable TensorRT execution accelerator for ONNX models.
        tensorrt_options: Optional TensorRT 11 mixed precision accuracy policy.

    Returns:
        List of paths to created Triton model directories.

    Raises:
        FileNotFoundError: If weights file does not exist.

    """
    if not weights_path.exists():
        msg = f"Weights file not found: {weights_path}"
        raise FileNotFoundError(msg)

    model_name = name if name is not None else weights_path.stem

    merged_kwargs = dict(export_kwargs) if export_kwargs is not None else {}
    if end2end:
        merged_kwargs["end2end"] = True
    merged_kwargs["rect"] = rect

    variant = YoloModelVariant(
        name=model_name,
        ultralytics_model=str(weights_path),
        imgsz=imgsz,
        end2end_export=end2end,
        rect=rect,
        export_kwargs=merged_kwargs,
    )

    logger.info(
        "Converting {} -> {} (format={}, imgsz={}, rect={}, half={}, end2end={})",
        weights_path,
        model_name,
        fmt,
        imgsz,
        rect,
        half,
        end2end,
    )

    repository_root.mkdir(parents=True, exist_ok=True)

    return export_model(
        variant,
        repository_root,
        fmt=fmt,
        half=half,
        enable_dynamic_batching=enable_dynamic_batching,
        max_batch_size=max_batch_size,
        preferred_batch_size=preferred_batch_size,
        max_queue_delay_microseconds=max_queue_delay_microseconds,
        instance_count=instance_count,
        trt_acceleration=trt_acceleration,
        tensorrt_options=tensorrt_options,
    )

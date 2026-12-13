"""Convert YOLO .pt weights to Triton format with optional local verification."""

import argparse
from pathlib import Path
from typing import Literal

from loguru import logger

from triton_deploy_tools.cli._types import SubParsers, parse_image_size


def build_parser(subparsers: SubParsers) -> None:
    """Register the ``convert`` subcommand."""
    convert_parser = subparsers.add_parser(
        "convert",
        help="Convert YOLO .pt model to Triton format with optional local verification",
    )
    convert_parser.add_argument(
        "-w",
        "--weights",
        type=Path,
        required=True,
        help="Path to YOLO .pt weights file",
    )
    convert_parser.add_argument(
        "-r",
        "--repository-root",
        type=Path,
        required=True,
        help="Path to Triton model repository",
    )
    convert_parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Model name in Triton repository (default: derived from weights filename)",
    )
    convert_parser.add_argument(
        "--imgsz",
        "--target-size",
        type=parse_image_size,
        default=640,
        help="Input size: int or HxW (e.g. 640 or 960x608). Default: 640",
    )
    convert_parser.add_argument(
        "--no-rect",
        action="store_true",
        default=False,
        help="Disable rectangular inference (force square input). Default: rect=True",
    )
    convert_parser.add_argument(
        "--end2end",
        action="store_true",
        default=False,
        help="Export with end-to-end NMS",
    )
    convert_parser.add_argument(
        "-f",
        "--format",
        choices=["onnx", "tensorrt", "all"],
        default="onnx",
        dest="export_format",
        help="Export format (default: onnx)",
    )
    convert_parser.add_argument(
        "--half",
        "--fp16",
        action="store_true",
        default=False,
        help="Export models in FP16 precision (default: FP32); use distinct --name values for each precision",
    )
    convert_parser.add_argument(
        "--trt-calibration-data",
        type=Path,
        default=None,
        help="ModelOpt calibration NPZ/Polygraphy JSON file or NPZ directory",
    )
    convert_parser.add_argument(
        "--trt-fp32-node", action="append", default=[], help="Node-name regex to retain in FP32 (repeatable)"
    )
    convert_parser.add_argument(
        "--no-dynamic-batching",
        action="store_true",
        default=False,
        help="Disable Triton dynamic batching (enabled by default)",
    )
    convert_parser.add_argument(
        "--max-batch-size",
        type=int,
        default=8,
        help="Maximum batch size for dynamic batching (default: 8)",
    )
    convert_parser.add_argument(
        "--preferred-batch-sizes",
        type=str,
        default=None,
        help="Comma-separated preferred sizes (default: 1,2,4,8 up to maximum); an empty string disables preferences",
    )
    convert_parser.add_argument(
        "--dali-ensemble",
        "--dali",
        action="store_true",
        default=False,
        help="Also generate DALI preprocess + ensemble models",
    )
    convert_parser.add_argument(
        "--nms",
        action="store_true",
        default=False,
        help="Also generate NMS postprocess model for non-end2end models",
    )
    convert_parser.add_argument(
        "--rescale",
        action="store_true",
        default=False,
        help="Generate a rescale model (with --dali, emit a self-contained worker ensemble)",
    )
    convert_parser.add_argument(
        "--trt-optimize",
        action="store_true",
        default=False,
        help="Enable TensorRT execution accelerator for ONNX models in Triton config",
    )
    convert_parser.add_argument(
        "--image-dir",
        type=Path,
        default=None,
        help="Image folder for local ultralytics predict verification",
    )
    convert_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save predict txt results (default: {repository}/.verify/{name})",
    )
    convert_parser.add_argument(
        "--conf-threshold",
        type=float,
        default=0.25,
        help="Confidence threshold for predict verification (default: 0.25)",
    )
    convert_parser.add_argument(
        "--iou-threshold",
        type=float,
        default=0.45,
        help="IoU threshold for predict verification (default: 0.45)",
    )
    convert_parser.add_argument("--decoder-affine", action="store_true", help="Pin mixed decoder threads to CPU cores")
    convert_parser.add_argument("--max-queue-delay-microseconds", type=int, default=0)
    convert_parser.add_argument("--instance-count", type=int, default=1, help="Inner inference model instance count")
    convert_parser.add_argument("--dali-num-threads", type=int, default=4)
    convert_parser.add_argument("--dali-prefetch-queue-depth", type=int, default=2)
    convert_parser.add_argument("--preprocess-instance-count", type=int, default=1)
    convert_parser.add_argument("--nms-instance-count", type=int, default=1)
    convert_parser.add_argument(
        "--profile", choices=["25.03", "26.09"], default="26.09", help="Server profile for --dali --rescale"
    )
    convert_parser.add_argument("--rescale-instance-count", type=int, default=1)
    convert_parser.set_defaults(func=run)


def _generate_postprocess_models(  # noqa: PLR0913
    repository_root: Path,
    exported_dirs: list[Path],
    *,
    generate_nms: bool,
    generate_rescale: bool,
    generate_dali: bool,
    end2end: bool,
    target_size: tuple[int, int],
    decoder_affine: bool = False,
    dali_num_threads: int = 4,
    dali_prefetch_queue_depth: int = 2,
    preprocess_instance_count: int = 1,
    nms_instance_count: int = 1,
    rescale_instance_count: int = 1,
    profile: Literal["25.03", "26.09"] = "26.09",
) -> None:
    """Generate NMS, rescale, and DALI ensemble models after export."""
    from triton_deploy_tools.export.dali import (  # noqa: PLC0415 - deferred conversion pipeline.
        DaliPipelineConfig,
        build_ensemble_directory,
    )
    from triton_deploy_tools.export.model_io import read_model_io  # noqa: PLC0415 - deferred conversion pipeline.
    from triton_deploy_tools.export.nms import (  # noqa: PLC0415 - deferred conversion pipeline.
        NMS_MODEL_NAME,
        NmsModelConfig,
        build_nms_model_directory,
    )
    from triton_deploy_tools.export.rescale import (  # noqa: PLC0415 - deferred conversion pipeline.
        RESCALE_MODEL_NAME,
        build_rescale_model_directory,
    )
    from triton_deploy_tools.export.worker import build_worker_pipeline  # noqa: PLC0415 - deferred pipeline.
    from triton_deploy_tools.models import TritonDataType  # noqa: PLC0415 - deferred conversion pipeline.

    if generate_dali and generate_rescale and not generate_nms and not end2end:
        raise ValueError("Standard YOLO rescaling requires NMS; add --nms or use --end2end")
    for model_dir in exported_dirs:
        contract = read_model_io(model_dir / "config.pbtxt", target_size, end2end=end2end)
        if generate_dali and generate_rescale:
            build_worker_pipeline(
                repository_root,
                model_dir.name,
                target_size=target_size,
                profile=profile,
                end2end=end2end,
                inference_input=contract.input_tensor.name,
                inference_output=contract.output_tensor.name,
                inference_input_dtype=contract.input_tensor.data_type,
                inference_output_dtype=contract.output_tensor.data_type,
                decoder_affine=decoder_affine,
                dali_num_threads=dali_num_threads,
                dali_prefetch_queue_depth=dali_prefetch_queue_depth,
                preprocess_instance_count=preprocess_instance_count,
                nms_instance_count=nms_instance_count,
                rescale_instance_count=rescale_instance_count,
            )
            continue
        # Model ownership must survive separate conversion calls into the same repository.
        prefix = f"{model_dir.name}_"
        nms_model_name: str | None = None
        if generate_nms:
            nms_model_name = prefix + NMS_MODEL_NAME
            build_nms_model_directory(
                repository_root,
                NmsModelConfig(
                    model_name=nms_model_name,
                    input_data_type=contract.output_tensor.data_type,
                    instance_count=nms_instance_count,
                ),
            )
        effective_nms = None if end2end else nms_model_name
        if generate_rescale:
            rescale_model_name = prefix + RESCALE_MODEL_NAME
            build_rescale_model_directory(
                repository_root,
                model_name=rescale_model_name,
                input_data_type=TritonDataType.TYPE_FP32 if effective_nms else contract.output_tensor.data_type,
                instance_count=rescale_instance_count,
            )
        if generate_dali:
            build_ensemble_directory(
                repository_root,
                model_dir.name,
                DaliPipelineConfig(
                    target_size=target_size,
                    decoder_affine=decoder_affine,
                    num_threads=dali_num_threads,
                    prefetch_queue_depth=dali_prefetch_queue_depth,
                    instance_count=preprocess_instance_count,
                ),
                nms_model_name=effective_nms,
            )


def run(args: argparse.Namespace) -> None:
    """Execute the ``convert`` subcommand."""
    from triton_deploy_tools.export.converter import convert_model  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

    weights_path: Path = args.weights.resolve()
    repository_root: Path = args.repository_root.resolve()
    imgsz: int | tuple[int, int] = args.imgsz
    rect: bool = not args.no_rect
    end2end: bool = args.end2end
    model_name = args.name if args.name is not None else weights_path.stem

    logger.info(
        "Converting {} -> {} (imgsz={}, rect={}, format={})",
        weights_path.name,
        model_name,
        imgsz,
        rect,
        args.export_format,
    )

    preferred_batch_size: list[int] | None = None
    if args.preferred_batch_sizes is not None:
        preferred_batch_size = (
            [int(x.strip()) for x in args.preferred_batch_sizes.split(",")]
            if args.preferred_batch_sizes.strip()
            else []
        )

    from triton_deploy_tools.export.tensorrt_build import TensorRTBuildOptions  # noqa: PLC0415 - deferred conversion options.

    tensorrt_options = None
    if args.trt_calibration_data is not None or args.trt_fp32_node:
        if args.export_format == "onnx" or not args.half:
            raise ValueError("TensorRT mixed precision options require --format tensorrt/all and --half")
        tensorrt_options = TensorRTBuildOptions(
            calibration_data=args.trt_calibration_data, fp32_nodes=tuple(args.trt_fp32_node)
        )

    exported_dirs = convert_model(
        weights_path=weights_path,
        repository_root=repository_root,
        name=args.name,
        imgsz=imgsz,
        rect=rect,
        fmt=args.export_format,
        half=args.half,
        end2end=end2end,
        enable_dynamic_batching=not args.no_dynamic_batching,
        max_batch_size=args.max_batch_size,
        preferred_batch_size=preferred_batch_size,
        max_queue_delay_microseconds=args.max_queue_delay_microseconds,
        instance_count=args.instance_count,
        trt_acceleration=args.trt_optimize,
        tensorrt_options=tensorrt_options,
    )

    resolved_imgsz = (imgsz, imgsz) if isinstance(imgsz, int) else imgsz
    _generate_postprocess_models(
        repository_root,
        exported_dirs,
        profile=args.profile,
        generate_nms=args.nms,
        generate_rescale=args.rescale,
        generate_dali=args.dali_ensemble,
        end2end=end2end,
        target_size=resolved_imgsz,
        decoder_affine=args.decoder_affine,
        dali_num_threads=args.dali_num_threads,
        dali_prefetch_queue_depth=args.dali_prefetch_queue_depth,
        preprocess_instance_count=args.preprocess_instance_count,
        nms_instance_count=args.nms_instance_count,
        rescale_instance_count=args.rescale_instance_count,
    )

    if args.image_dir is not None:
        from triton_deploy_tools.inference.predict import PredictConfig, run_ultralytics_predict  # noqa: PLC0415 - lazy command/SDK loading preserves optional integrations

        output_dir: Path = (
            args.output_dir.resolve() if args.output_dir is not None else repository_root / ".verify" / model_name
        )

        logger.info("Running local predict verification: {} -> {}", args.image_dir, output_dir)

        result = run_ultralytics_predict(
            args.image_dir.resolve(),
            output_dir,
            PredictConfig(
                model_path=str(weights_path),
                target_size=imgsz,
                conf_threshold=args.conf_threshold,
                iou_threshold=args.iou_threshold,
            ),
        )

        logger.info(
            "Predict verification: {} images, {:.2f}s total, {:.1f}ms avg",
            len(result.results),
            result.total_time_s,
            result.avg_time_ms,
        )

    logger.info("Convert complete: {} model director(ies) in {}", len(exported_dirs), repository_root)

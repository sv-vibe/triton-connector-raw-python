"""Generate worker-compatible DALI ensembles around exported inference models."""

import argparse
from pathlib import Path

from loguru import logger

from triton_deploy_tools.cli._types import SubParsers, parse_image_size
from triton_deploy_tools.export.worker import build_worker_pipeline
from triton_deploy_tools.models import TritonDataType


def build_parser(subparsers: SubParsers) -> None:
    """Register encoded-input ensemble generation and profile selection."""
    parser = subparsers.add_parser("pipeline", help="Generate encoded-image worker ensembles and model manifests")
    parser.add_argument("--repository-root", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Existing inference model in the repository")
    parser.add_argument("--kind", choices=["detection", "classification"], default="detection")
    parser.add_argument("--profile", choices=["25.03", "26.09"], default="26.09")
    parser.add_argument("--target-size", type=parse_image_size, default=640)
    parser.add_argument("--end2end", action="store_true", help="Inference already returns [1,N,6] detections")
    parser.add_argument("--decoder-affine", action="store_true", help="Pin mixed decoder threads to CPU cores")
    parser.add_argument("--half", action="store_true", help="Inference input/output are FP16")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--inference-input", default=None)
    parser.add_argument("--inference-output", default=None)
    parser.add_argument("--inference-input-dtype", choices=["fp16", "fp32"], default=None)
    parser.add_argument("--inference-output-dtype", choices=["fp16", "fp32"], default=None)
    parser.add_argument("--dali-num-threads", type=int, default=4)
    parser.add_argument("--dali-prefetch-queue-depth", type=int, default=2)
    parser.add_argument("--preprocess-instance-count", type=int, default=1)
    parser.add_argument("--nms-instance-count", type=int, default=1)
    parser.add_argument("--rescale-instance-count", type=int, default=1)
    parser.add_argument("--classification-instance-count", type=int, default=1)
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> None:
    """Write local artifacts only; no server or deployment is contacted."""
    target: int | tuple[int, int] = args.target_size
    manifest = build_worker_pipeline(
        args.repository_root,
        args.model,
        kind=args.kind,
        profile=args.profile,
        target_size=(target, target) if isinstance(target, int) else target,
        end2end=args.end2end,
        num_classes=args.num_classes,
        inference_input=args.inference_input,
        inference_output=args.inference_output,
        half=args.half,
        inference_input_dtype=(
            TritonDataType(f"TYPE_{args.inference_input_dtype.upper()}") if args.inference_input_dtype else None
        ),
        inference_output_dtype=(
            TritonDataType(f"TYPE_{args.inference_output_dtype.upper()}") if args.inference_output_dtype else None
        ),
        decoder_affine=args.decoder_affine,
        dali_num_threads=args.dali_num_threads,
        dali_prefetch_queue_depth=args.dali_prefetch_queue_depth,
        preprocess_instance_count=args.preprocess_instance_count,
        nms_instance_count=args.nms_instance_count,
        rescale_instance_count=args.rescale_instance_count,
        classification_instance_count=args.classification_instance_count,
    )
    logger.info("Worker manifest: {}", args.repository_root / manifest.name / "manifest.json")

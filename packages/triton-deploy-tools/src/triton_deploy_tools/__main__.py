"""CLI entry point for triton-model-tools: subcommand-based model management."""

import argparse
import sys

from loguru import logger

from triton_deploy_tools.cli import (
    benchmark,
    compare_folders,
    compare_visual,
    convert,
    e2e_test,
    infer,
    pipeline,
    predict,
)


def main() -> None:
    """Entry point for triton-model-tools CLI."""
    parser = argparse.ArgumentParser(
        prog="triton-deploy-tools",
        description="Tools for managing YOLO models on NVIDIA Triton Inference Server",
    )
    subparsers = parser.add_subparsers(dest="command")

    pipeline.build_parser(subparsers)
    convert.build_parser(subparsers)
    predict.build_parser(subparsers)
    infer.build_parser(subparsers)
    compare_folders.build_parser(subparsers)
    compare_visual.build_parser(subparsers)
    benchmark.build_parser(subparsers)
    e2e_test.build_parser(subparsers)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    try:
        args.func(args)
    except KeyboardInterrupt:
        logger.warning("Operation interrupted by user")
        sys.exit(130)
    except ValueError as exc:
        logger.error("{}", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Sustained single-image pipeline measurements with reproducible evidence."""

import hashlib
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml
from PIL import Image

from triton_deploy_tools.benchmarks.performance_io import (
    PerformanceTransport,
    RedisPerformanceTransport,
    ResourceObserver,
)
from triton_deploy_tools.benchmarks.performance_models import PerformanceConfig, PerformancePhase, PerformanceResult
from triton_deploy_tools.benchmarks.performance_runner import CorpusImage, run_phase
from triton_deploy_tools.inference.detection_io import collect_image_paths

__all__ = [
    "PerformanceConfig",
    "PerformancePhase",
    "PerformanceResult",
    "PerformanceTransport",
    "ResourceObserver",
    "load_performance_config",
    "run_performance_benchmark",
]


def load_performance_config(path: Path) -> PerformanceConfig:
    """Load a strict YAML mapping; unknown settings fail before any connection."""
    return PerformanceConfig.model_validate(yaml.safe_load(path.read_text()))


def _corpus(image_dir: Path, config: PerformanceConfig) -> tuple[CorpusImage, ...]:
    images: list[CorpusImage] = []
    for path in sorted(collect_image_paths(image_dir))[: config.max_images]:
        if path.stat().st_size > config.max_image_bytes:
            raise ValueError(f"Benchmark image exceeds max_image_bytes: {path}")
        with Image.open(path) as image:
            image.verify()
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        images.append(CorpusImage(path, digest, config.max_image_bytes))
    if not images:
        raise ValueError("Benchmark corpus must contain at least one image")
    return tuple(images)


def _environment() -> dict[str, str]:
    values = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("triton-deploy-tools", "triton-connector-raw-python", "redis", "tritonclient"):
        try:
            values[name] = version(name)
        except PackageNotFoundError:
            values[name] = "not installed"
    return values


async def run_performance_benchmark(
    config: PerformanceConfig,
    image_dir: Path,
    *,
    transport: PerformanceTransport | None = None,
    observer: ResourceObserver | None = None,
) -> PerformanceResult:
    """Measure scheduled-offer latency without coordinated omission.

    Every phase has a fixed offered count, bounded outstanding images and a
    bounded drain deadline. Overload cannot silently reduce the offered rate.
    Resource budgets require an observer that supplies rss_bytes and/or
    gpu_memory_bytes for the serving workload; absent evidence cannot pass.
    """
    images = _corpus(image_dir, config)
    connection = transport if transport is not None else RedisPerformanceTransport(config)
    try:
        await connection.open()
        warmup = await run_phase(config, connection, images, observer, config.warmup_s) if config.warmup_s else None
        repetitions = tuple(
            [
                await run_phase(config, connection, images, observer, config.duration_s)
                for _ in range(config.repetitions)
            ],
        )
    finally:
        await connection.close()
    return PerformanceResult(
        config=config,
        corpus_sha256={str(image.path.relative_to(image_dir)): image.sha256 for image in images},
        environment=_environment(),
        warmup=warmup,
        repetitions=repetitions,
        sustainable=(warmup is None or warmup.failed == warmup.missing == warmup.unsubmitted == 0)
        and all(result.sustainable for result in repetitions),
    )

"""End-to-end performance measurement of the Redis detection pipeline."""

import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import redis

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from tqdm import tqdm
from triton_contracts.events import Outcome

from triton_deploy_tools._optional import redis_connection
from triton_deploy_tools.benchmarks.stats import compute_statistics
from triton_deploy_tools.inference.detection_io import collect_image_paths
from triton_deploy_tools.models.constants import MILLISECONDS_PER_SECOND
from triton_deploy_tools.testing.e2e_test import CONSUMER_NAME, POLL_INTERVAL_S, ensure_consumer_group
from triton_deploy_tools.testing.stream_populator import ImageStreamEntry
from triton_deploy_tools.testing.stream_writer import PopulateResult, populate_stream

BACKENDS: list[str] = ["onnx", "tensorrt"]
PREPROCESS_MODES: list[str] = ["dali", "cv2"]


class PipelineBenchmarkConfig(BaseModel):
    """Configuration for pipeline E2E benchmark."""

    model_config = ConfigDict(frozen=True)

    redis_url: str = "redis://redis:6379"
    input_stream: str = "camera_images"
    output_stream: str = "detection_results"
    model_name: str = "yolo11s"
    consumer_group: str = "pipeline-bench"
    num_iterations: int = Field(default=3, ge=1)
    warmup_runs: int = Field(default=1, ge=0)
    timeout_s: float = Field(default=60.0, gt=0.0)


class PipelineBenchmarkResult(BaseModel):
    """Results from a pipeline E2E benchmark run."""

    model_config = ConfigDict(frozen=True)

    config: PipelineBenchmarkConfig
    total_time_s: float = Field(ge=0.0)
    avg_latency_ms: float = Field(ge=0.0)
    throughput_fps: float = Field(ge=0.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    p99_latency_ms: float = Field(ge=0.0)
    num_images: int = Field(ge=0)
    num_iterations: int = Field(ge=0)


def _push_images(
    redis_client: "redis.Redis",
    input_stream: str,
    image_paths: list[Path],
    model_name: str,
) -> PopulateResult:
    """Push exactly the selected paths and retain source-ID push timestamps."""
    entries = (
        ImageStreamEntry(
            data=path.read_bytes(), request_id=uuid.uuid4().hex, model_name=model_name, image_name=path.name
        )
        for path in image_paths
    )
    return populate_stream(
        redis_client,
        input_stream,
        tqdm(entries, total=len(image_paths), desc="Pushing images", unit="img"),
    )


def _requested_success(outcome: Outcome, expected_model: str) -> bool:
    if outcome.status in {"error", "skipped"} or not outcome.results:
        raise ValueError(f"Benchmark inference failed: {outcome.reason or outcome.results}")
    matching = tuple(result for result in outcome.results if result.model == expected_model)
    if not matching:
        return False
    if any(result.error for result in matching):
        raise ValueError(f"Requested benchmark inference failed: {matching}")
    return True


def _collect_with_timestamps(  # noqa: PLR0913 - explicit benchmark collection port.
    redis_client: "redis.Redis",
    output_stream: str,
    consumer_group: str,
    expected_count: int,
    timeout_s: float,
    *,
    expected_input_stream: str,
    expected_model: str,
    expected_ids: set[str] | None = None,
) -> dict[str, float]:
    """Correlate successful MessagePack outcomes with original source entries."""
    from triton_connector.api import decode_outcome  # noqa: PLC0415 - optional pipeline testing API.

    collect_times: dict[str, float] = {}
    seen: set[tuple[str, str]] = set()
    deadline = time.monotonic() + timeout_s
    block_ms = int(POLL_INTERVAL_S * MILLISECONDS_PER_SECOND)
    while len(collect_times) < expected_count and time.monotonic() < deadline:
        raw_messages: Any = redis_client.xreadgroup(
            groupname=consumer_group,
            consumername=CONSUMER_NAME,
            streams={output_stream: ">"},
            count=expected_count - len(collect_times),
            block=block_ms,
        )
        if not raw_messages:
            continue
        for _stream, entries in raw_messages:
            for message_id, fields in entries:
                payload = fields.get(b"data")
                if not isinstance(payload, bytes):
                    raise TypeError("Benchmark result has no MessagePack data field")
                outcome = decode_outcome(payload)
                redis_client.xack(output_stream, consumer_group, message_id)
                source_id = outcome.source.entry_id
                identity = (outcome.source.stream, source_id)
                if outcome.source.stream != expected_input_stream:
                    continue
                if identity in seen:
                    continue
                if expected_ids is not None and source_id not in expected_ids:
                    continue
                if not _requested_success(outcome, expected_model):
                    continue
                seen.add(identity)
                collect_times[source_id] = time.monotonic()
    return collect_times


def run_pipeline_benchmark(config: PipelineBenchmarkConfig, image_dir: Path) -> PipelineBenchmarkResult:
    """Measure individual source-correlated latencies and wall-clock throughput.

    Warmups are excluded. Failed outcomes or missing expected results fail the
    run instead of becoming successful latency samples. All resources belong
    to this call and are closed even on timeout or malformed output.
    """
    image_paths = collect_image_paths(image_dir)
    with closing(redis_connection(config.redis_url)) as redis_client:
        ensure_consumer_group(redis_client, config.output_stream, config.consumer_group)
        latencies_ms: list[float] = []
        measured_start = 0.0
        for iteration in range(config.warmup_runs + config.num_iterations):
            if iteration == config.warmup_runs:
                measured_start = time.monotonic()
            pushed = _push_images(redis_client, config.input_stream, image_paths, config.model_name)
            collected = _collect_with_timestamps(
                redis_client,
                config.output_stream,
                config.consumer_group,
                len(image_paths),
                config.timeout_s,
                expected_ids=set(pushed.message_ids),
                expected_input_stream=config.input_stream,
                expected_model=config.model_name,
            )
            if len(collected) != len(image_paths):
                raise TimeoutError(f"Collected {len(collected)}/{len(image_paths)} benchmark results")
            if iteration >= config.warmup_runs:
                latencies_ms.extend(
                    (collected[source_id] - pushed.push_times[source_id]) * MILLISECONDS_PER_SECOND
                    for source_id in pushed.message_ids
                )
        total_s = time.monotonic() - measured_start
    _latency_sum, avg_ms, _serial_rate, p50, p95, p99 = compute_statistics(latencies_ms)
    return PipelineBenchmarkResult(
        config=config,
        total_time_s=total_s,
        avg_latency_ms=avg_ms,
        throughput_fps=len(latencies_ms) / total_s if total_s > 0 else 0.0,
        p50_latency_ms=p50,
        p95_latency_ms=p95,
        p99_latency_ms=p99,
        num_images=len(latencies_ms),
        num_iterations=config.num_iterations,
    )


def build_pipeline_matrix(  # noqa: PLR0913
    models: list[str],
    *,
    backends: list[str] | None = None,
    preprocess_modes: list[str] | None = None,
    image_sizes: list[int] | None = None,
    redis_url: str = "redis://redis:6379",
    input_stream: str = "camera_images",
    output_stream: str = "detection_results",
    num_iterations: int = 3,
    warmup_runs: int = 1,
    timeout_s: float = 60.0,
) -> list[PipelineBenchmarkConfig]:
    """Generate PipelineBenchmarkConfig for all combinations of parameters.

    Args:
        models: Model names to benchmark.
        backends: Backend types (default: onnx, tensorrt).
        preprocess_modes: Preprocessing modes (default: dali, cv2).
        image_sizes: Image sizes (not used in PipelineBenchmarkConfig directly,
            included for matrix description in model_name).
        redis_url: Redis connection URL.
        input_stream: Redis input stream name.
        output_stream: Redis output stream name.
        num_iterations: Iterations per benchmark run.
        warmup_runs: Warmup iterations per run.
        timeout_s: Timeout in seconds per iteration.

    Returns:
        List of PipelineBenchmarkConfig for all combinations.

    """
    effective_backends = backends if backends is not None else BACKENDS
    effective_preprocess = preprocess_modes if preprocess_modes is not None else PREPROCESS_MODES
    effective_sizes = image_sizes if image_sizes is not None else [640]

    configs: list[PipelineBenchmarkConfig] = []
    for model_name in models:
        for backend in effective_backends:
            for preprocess in effective_preprocess:
                for size in effective_sizes:
                    label = f"{model_name}_{backend}_{preprocess}_{size}"
                    configs.append(
                        PipelineBenchmarkConfig(
                            redis_url=redis_url,
                            input_stream=input_stream,
                            output_stream=output_stream,
                            model_name=label,
                            num_iterations=num_iterations,
                            warmup_runs=warmup_runs,
                            timeout_s=timeout_s,
                        )
                    )

    logger.info(
        "Built pipeline benchmark matrix: {} models x {} backends x {} preprocess x {} sizes = {} total",
        len(models),
        len(effective_backends),
        len(effective_preprocess),
        len(effective_sizes),
        len(configs),
    )
    return configs


def run_pipeline_benchmark_matrix(
    configs: list[PipelineBenchmarkConfig],
    image_dir: Path,
) -> list[PipelineBenchmarkResult]:
    """Run pipeline benchmark for all configurations.

    Args:
        configs: List of pipeline benchmark configurations.
        image_dir: Directory containing images.

    Returns:
        List of PipelineBenchmarkResult for each configuration.

    """
    logger.info("Running pipeline benchmark matrix with {} configurations", len(configs))
    results: list[PipelineBenchmarkResult] = []

    for i, config in enumerate(configs):
        logger.info("Running config {}/{}: {}", i + 1, len(configs), config.model_name)
        result = run_pipeline_benchmark(config, image_dir)
        results.append(result)

    logger.info("Pipeline benchmark matrix complete: {} configurations", len(results))
    return results

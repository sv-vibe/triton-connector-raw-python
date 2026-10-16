"""Measure a supplied YOLO repository with owned Redis/Triton and singleton requests."""

import argparse
import asyncio
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import httpx
import numpy as np
import psutil
import yaml
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator
from triton_connector.api import decode_outcome, run
from triton_contracts.events import Outcome
from triton_contracts.models import ModelSpec
from triton_deploy_tools._optional import sdk
from triton_deploy_tools.benchmarks.coco import (
    CocoAccuracyReport,
    CocoEvaluationReport,
    CocoInferenceSettings,
    PairedServingProvenance,
    ServingProvenance,
    compare_coco_accuracy,
    compare_serving_provenance,
    evaluate_coco,
)
from triton_deploy_tools.benchmarks.parity import (
    DetectionParityReport,
    ParityThresholds,
    compare_detection_parity,
)
from triton_deploy_tools.benchmarks.performance import PerformanceConfig, PerformanceResult, run_performance_benchmark
from triton_deploy_tools.benchmarks.performance_runner import CorpusImage
from triton_deploy_tools.benchmarks.tuning import (
    CandidateMeasurement,
    PerformanceCandidate,
    TuningConfig,
    TuningReport,
    coordinate_search,
    measurement_rejections,
)
from triton_deploy_tools.export.nms import NmsModelConfig
from triton_deploy_tools.export.tensorrt_manifest import validate_tensorrt_build
from triton_deploy_tools.export.worker import PROFILES, build_worker_pipeline
from triton_deploy_tools.inference.detection_io import collect_image_paths
from triton_deploy_tools.models import TritonDataType, TritonTensorSpec
from triton_deploy_tools.models.detection import Detection, ImageDetectionResult
from tritonclient.utils import InferenceServerException


class ReferenceConfig(BaseModel):
    """Portable paths and explicit probe/final measurement settings."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    repository: Path
    image_dir: Path
    checkpoint: Path
    expected_checkpoint_sha256: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    profile: Literal["25.03", "26.09"] = "26.09"
    fp32_model: str = "yolo11s_fp32"
    fp16_model: str = "yolo11s_fp16"
    target_size: tuple[int, int] = (640, 640)
    performance: PerformanceConfig = Field(default_factory=PerformanceConfig)
    tuning: TuningConfig = Field(default_factory=TuningConfig)
    parity: ParityThresholds = Field(default_factory=ParityThresholds)
    parity_by_precision: dict[Literal["fp32", "fp16"], ParityThresholds] = Field(
        default_factory=dict[Literal["fp32", "fp16"], ParityThresholds]
    )
    image_offset: int = Field(default=0, ge=0)
    offered_rates_fps: tuple[float, ...] = (30, 60, 100, 150, 200, 300, 400)
    probe_warmup_s: float = Field(default=2.0, ge=0)
    probe_duration_s: float = Field(default=5.0, gt=0)
    readiness_timeout_s: float = Field(default=180.0, gt=0)
    shutdown_timeout_s: float = Field(default=45.0, gt=0)

    def parity_thresholds(self, precision: Literal["fp32", "fp16"]) -> ParityThresholds:
        """Resolve the same effective limits for search, confirmation and diagnostics."""
        return self.parity_by_precision.get(precision, self.parity)

    @model_validator(mode="after")
    def validate_reference(self) -> "ReferenceConfig":
        """Require a finite increasing load sweep and consistent latency gates."""
        if not self.offered_rates_fps or any(rate <= 0 for rate in self.offered_rates_fps):
            raise ValueError("offered_rates_fps must contain positive finite rates")
        if tuple(sorted(set(self.offered_rates_fps))) != self.offered_rates_fps:
            raise ValueError("offered_rates_fps must be strictly increasing")
        if min(self.target_size) <= 0:
            raise ValueError("target_size dimensions must be positive")
        if self.performance.p99_limit_ms != self.tuning.p99_limit_ms:
            raise ValueError("Performance and tuning p99 limits must agree")
        for name in (self.fp32_model, self.fp16_model):
            if not name or name in {".", ".."} or Path(name).name != name:
                raise ValueError("Model names must be single path components")
        return self


class TrialEvidence(BaseModel):
    """Every probe rate, parity result and selected sustainable measurement."""

    candidate: PerformanceCandidate
    artifact_sha256: dict[str, str]
    environment: dict[str, JsonValue]
    parity: DetectionParityReport
    rates: list[PerformanceResult]
    chosen_rate_fps: float | None
    measurement: CandidateMeasurement


class ReferenceReport(BaseModel):
    """Keep exploratory probes distinct from repeated final measurements."""

    config: ReferenceConfig
    checkpoint_sha256: str
    corpus_sha256: dict[str, str]
    tuning: TuningReport
    probes: list[TrialEvidence]
    confirmation_baseline: PerformanceResult | None = None
    confirmation_candidate: PerformanceResult | None = None
    confirmed_relative_improvement: float | None = None
    confirmed_target_met: bool = False
    confirmation_rejections: dict[str, list[str]] = Field(default_factory=dict)
    confirmation_parity: dict[str, DetectionParityReport] = Field(default_factory=dict)
    resource_scope: str = "rss_bytes: benchmark/worker process plus owned Redis; GPU memory: visible device total"


class ParityTrial(BaseModel):
    """Predictions and immutable serving evidence for a single precision."""

    candidate: PerformanceCandidate
    artifact_sha256: dict[str, str]
    environment: dict[str, JsonValue]
    predictions: list[ImageDetectionResult]
    failed_image_ids: list[str]
    parity: DetectionParityReport
    ap_predictions: list[ImageDetectionResult] | None = None
    ap_failed_image_ids: list[str] = Field(default_factory=list)
    ap_artifact_sha256: dict[str, str] = Field(default_factory=dict)
    ap_environment: dict[str, JsonValue] = Field(default_factory=dict)
    coco: CocoEvaluationReport | None = None
    provenance: ServingProvenance | None = None
    ap_provenance: ServingProvenance | None = None
    ap_provenance_issues: list[str] = Field(default_factory=list)


class ParityOnlyReport(BaseModel):
    """Full corpus comparison without load probes or Redis startup."""

    config: ReferenceConfig
    checkpoint_sha256: str
    corpus_sha256: dict[str, str]
    trials: list[ParityTrial]
    passed: bool
    annotations: Path | None = None
    accuracy: CocoAccuracyReport | None = None


class _Port(BaseModel):
    host_port: str = Field(alias="HostPort")


class _Ports(BaseModel):
    grpc: list[_Port] = Field(alias="8001/tcp", min_length=1)
    http: list[_Port] = Field(alias="8000/tcp", min_length=1)
    metrics: list[_Port] = Field(alias="8002/tcp", min_length=1)
    image_id: str = ""
    server_metadata: dict[str, JsonValue] = Field(default_factory=dict)
    provenance: ServingProvenance | None = None


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare_repository(
    root: Path, config: ReferenceConfig, candidate: PerformanceCandidate, *, nms: NmsModelConfig | None = None
) -> ModelSpec:
    """Copy supplied artifacts and alter only owned serving configuration."""
    name = config.fp16_model if candidate.precision == "fp16" else config.fp32_model
    source = config.repository / name
    shutil.copytree(source, root / name)
    # Protobuf's dynamically generated fields are confined to this SDK boundary.
    proto: Any = sdk("tritonclient.grpc.model_config_pb2", "inference").ModelConfig()
    text_format = sdk("google.protobuf.text_format", "inference")
    path = root / name / "config.pbtxt"
    text_format.Parse(path.read_text(), proto)
    if proto.name != name or candidate.triton_max_batch_size > proto.max_batch_size:
        raise ValueError("Requested batching exceeds the supplied model configuration capacity or name differs")
    if len(proto.input) != 1 or len(proto.output) != 1 or len(proto.instance_group) != 1:
        raise ValueError("Reference runner requires one model input, output and instance group")
    data_type = sdk("tritonclient.grpc.model_config_pb2", "inference").DataType
    input_spec, output_spec = (
        TritonTensorSpec(
            name=str(tensor.name),
            data_type=TritonDataType(data_type.Name(tensor.data_type)),
            dims=[int(value) for value in tensor.dims],
        )
        for tensor in (proto.input[0], proto.output[0])
    )
    if any(
        spec.data_type not in {TritonDataType.TYPE_FP16, TritonDataType.TYPE_FP32} for spec in (input_spec, output_spec)
    ):
        raise ValueError("Reference inference tensors support FP16 or FP32 only")
    expected_type = TritonDataType.TYPE_FP16 if candidate.precision == "fp16" else TritonDataType.TYPE_FP32
    if proto.platform == "tensorrt_plan":
        build = validate_tensorrt_build(
            root / name,
            expected_precision=candidate.precision,
            input_spec=input_spec,
            output_spec=output_spec,
        )
        if candidate.triton_max_batch_size > build.profile.maximum[0]:
            raise ValueError("Requested batching exceeds the TensorRT engine profile capacity")
    elif any(spec.data_type != expected_type for spec in (input_spec, output_spec)):
        raise ValueError("Configured precision does not match the supplied model input/output")
    proto.max_batch_size = candidate.triton_max_batch_size
    proto.ClearField("dynamic_batching")
    if candidate.triton_max_batch_size > 1:
        proto.dynamic_batching.max_queue_delay_microseconds = candidate.triton_queue_delay_us
    proto.instance_group[0].count = candidate.instance_count
    path.write_text(str(text_format.MessageToString(proto)))
    return build_worker_pipeline(
        root,
        name,
        profile=config.profile,
        target_size=config.target_size,
        half=candidate.precision == "fp16",
        inference_input_dtype=input_spec.data_type,
        inference_output_dtype=output_spec.data_type,
        nms=nms,
        inference_input=str(proto.input[0].name),
        inference_output=str(proto.output[0].name),
        dali_num_threads=candidate.dali_num_threads,
        dali_prefetch_queue_depth=candidate.dali_prefetch_queue_depth,
        preprocess_instance_count=candidate.instance_count,
        nms_instance_count=candidate.instance_count,
        rescale_instance_count=candidate.instance_count,
    )


class _Docker:
    def __init__(self, executable: str, context: str | None) -> None:
        self.command = [executable, *(["--context", context] if context else [])]

    def run(self, *arguments: str, data: bytes | None = None) -> str:
        result = subprocess.run(  # noqa: S603 - explicit executable and argument list, no shell.
            [*self.command, *arguments], input=data, capture_output=True, timeout=900, check=False
        )
        if result.returncode:
            raise RuntimeError(f"Docker {arguments[:2]} failed: {result.stderr.decode(errors='replace')}")
        output = result.stdout + (result.stderr if arguments[0] == "logs" else b"")
        return output.decode(errors="replace")

    @contextmanager
    def serve(self, repository: Path, config: ReferenceConfig) -> Generator[_Ports]:
        container = self.run(
            "create",
            "--name",
            f"triton-performance-{uuid4().hex[:12]}",
            "--label",
            "triton-performance-owned=true",
            "--gpus",
            "all",
            "--shm-size",
            "1g",
            "-p",
            "127.0.0.1::8000",
            "-p",
            "127.0.0.1::8001",
            "-p",
            "127.0.0.1::8002",
            PROFILES[config.profile].server_image,
            "tritonserver",
            "--model-repository=/tmp/models",
            "--exit-on-error=true",
        ).strip()
        try:
            archive = io.BytesIO()
            with tarfile.open(fileobj=archive, mode="w") as stream:
                stream.add(repository, arcname="models")
            self.run("cp", "-", f"{container}:/tmp", data=archive.getvalue())
            self.run("start", container)
            ports = _Ports.model_validate_json(
                self.run("inspect", "--format", "{{json .NetworkSettings.Ports}}", container)
            )
            ports.image_id = self.run("inspect", "--format", "{{.Image}}", container).strip()
            deadline = time.monotonic() + config.readiness_timeout_s
            with httpx.Client(timeout=2) as client:
                while time.monotonic() < deadline:
                    try:
                        ready = client.get(f"http://127.0.0.1:{ports.http[0].host_port}/v2/health/ready")
                        if ready.is_success:
                            metadata = client.get(f"http://127.0.0.1:{ports.http[0].host_port}/v2")
                            metadata.raise_for_status()
                            ports.server_metadata = TypeAdapter(dict[str, JsonValue]).validate_python(metadata.json())
                            break
                    except httpx.RequestError:
                        pass
                    time.sleep(0.5)
                else:
                    raise TimeoutError("Triton readiness failed:\n" + self.run("logs", container))
            yield ports
        finally:
            self.run("rm", "-f", container)


@contextmanager
def _redis(executable: str) -> Generator[tuple[str, int]]:
    with tempfile.TemporaryDirectory(prefix="reference-redis-") as temporary:
        root = Path(temporary)
        socket_path = root / "redis.sock"
        with (root / "redis.log").open("wb") as output:
            process = subprocess.Popen(  # noqa: S603 - dedicated process; command is explicit and shell-free.
                [executable, "--port", "0", "--unixsocket", str(socket_path), "--save", "", "--appendonly", "no"],
                stdout=output,
                stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 10
                while not socket_path.exists():
                    if process.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("Owned Redis failed to start: " + (root / "redis.log").read_text())
                    time.sleep(0.02)
                yield f"unix://{socket_path}", process.pid
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)


class _OwnedTransport:
    """Reclaim completed rows only in this runner's dedicated disposable Redis."""

    def __init__(self, config: PerformanceConfig) -> None:
        self.config = config
        # redis-py stream/pipeline result types are opaque at this I/O boundary.
        options = {"socket_timeout": config.socket_timeout_s, "socket_connect_timeout": config.socket_timeout_s}
        self.producer: Any = sdk("redis.asyncio", "pipeline").Redis.from_url(config.redis_url, **options)
        self.collector: Any = sdk("redis.asyncio", "pipeline").Redis.from_url(config.redis_url, **options)
        self.cursor = "0-0"

    async def open(self) -> None:
        await self.producer.ping()

    async def publish(self, image: bytes, name: str, request_id: str) -> str:
        result: bytes = await self.producer.xadd(
            self.config.input_stream,
            {
                b"image_bytes": image,
                b"image_name": name.encode(),
                b"request_id": request_id.encode(),
            },
        )
        return result.decode()

    async def receive(self) -> list[Outcome]:
        messages: Any = await self.collector.xread(
            {self.config.output_stream: self.cursor}, count=self.config.max_outstanding, block=self.config.read_block_ms
        )
        outcomes: list[Outcome] = []
        pipeline: Any = self.collector.pipeline(transaction=False)
        for _stream, entries in messages:
            for entry_id, fields in entries:
                self.cursor = entry_id.decode()
                outcome = decode_outcome(fields[b"data"])
                if outcome.source.stream != self.config.input_stream:
                    raise ValueError("Owned benchmark received an unexpected source stream")
                outcomes.append(outcome)
                pipeline.xdel(self.config.input_stream, outcome.source.entry_id)
                pipeline.xdel(self.config.output_stream, entry_id)
        if outcomes:
            await pipeline.execute()
        return outcomes

    async def close(self) -> None:
        try:
            await self.producer.aclose()
        finally:
            await self.collector.aclose()


def batch_executions(snapshot: dict[str, JsonValue]) -> int:
    """Count executions of batches larger than one in validated HTTP statistics."""
    statistics = snapshot.get("triton", {})
    if not isinstance(statistics, dict):
        return 0
    models = statistics.get("model_stats", [])
    if not isinstance(models, list):
        return 0
    count = 0
    for model in models:
        if not isinstance(model, dict) or not isinstance(batches := model.get("batch_stats"), list):
            continue
        for batch in batches:
            if not isinstance(batch, dict) or not isinstance(infer := batch.get("compute_infer"), dict):
                continue
            size, executions = batch.get("batch_size"), infer.get("count")
            if isinstance(size, (str, int)) and isinstance(executions, (str, int)) and int(size) > 1:
                count += int(executions)
    return count


class _Observer:
    def __init__(self, client: httpx.AsyncClient, ports: _Ports, inner_model: str, redis_pid: int) -> None:
        self.client, self.ports, self.inner_model = client, ports, inner_model
        self.processes = (psutil.Process(), psutil.Process(redis_pid))

    async def __call__(self) -> dict[str, JsonValue]:
        metrics, statistics = await asyncio.gather(
            self.client.get(f"http://127.0.0.1:{self.ports.metrics[0].host_port}/metrics"),
            self.client.get(f"http://127.0.0.1:{self.ports.http[0].host_port}/v2/models/{self.inner_model}/stats"),
        )
        metrics.raise_for_status()
        statistics.raise_for_status()
        gpu = [
            float(match)
            for match in re.findall(
                r"^nv_gpu_memory_used_bytes(?:\{[^\n]*\})?\s+([0-9.eE+\-]+)$", metrics.text, re.MULTILINE
            )
        ]
        if not gpu:
            raise ValueError("Triton GPU memory metrics were not observed")
        return {
            "rss_bytes": sum(process.memory_info().rss for process in self.processes),
            "gpu_memory_bytes": sum(gpu),
            "triton": TypeAdapter(dict[str, JsonValue]).validate_python(statistics.json()),
        }


def measurement(result: PerformanceResult, *, parity_passed: bool) -> CandidateMeasurement:
    """Use worst latency, aggregate successful throughput, and strict accounting."""
    runs = result.repetitions
    wall_time = sum(run.wall_time_s for run in runs)
    return CandidateMeasurement(
        throughput_rps=sum(run.succeeded for run in runs) / wall_time if wall_time else 0,
        p99_ms=max(
            (run.p99_latency_ms if run.p99_latency_ms is not None else math.inf for run in runs), default=math.inf
        ),
        offered=sum(run.offered for run in runs),
        succeeded=sum(run.succeeded for run in runs),
        failed=sum(run.failed for run in runs),
        timed_out=sum(run.missing + run.unsubmitted for run in runs),
        accounting_complete=result.sustainable and all(run.ignored_results == 0 for run in runs),
        parity_passed=parity_passed,
        memory_passed=all(
            "rss_bytes" in run.resource_peaks and "gpu_memory_bytes" in run.resource_peaks for run in runs
        )
        and all(not any("budget" in reason for reason in run.rejection_reasons) for run in runs),
        backlog_stable=all(run.backlog_growth_per_s <= result.config.backlog_growth_limit_per_s for run in runs),
        server_batch_observed=any(
            batch_executions(run.observation_end) > batch_executions(run.observation_start) for run in runs
        ),
    )


class ConfirmationDecision(BaseModel):
    """Final repeated measurements must satisfy every search acceptance gate."""

    relative_improvement: float | None
    passed: bool
    rejections: dict[str, list[str]]


def confirm_measurements(
    baseline: CandidateMeasurement,
    candidate: CandidateMeasurement,
    *,
    baseline_config: PerformanceCandidate,
    candidate_config: PerformanceCandidate,
    tuning: TuningConfig,
) -> ConfirmationDecision:
    """Fail closed on either final measurement, regardless of apparent speedup."""
    rejections = {
        "baseline": measurement_rejections(baseline_config, baseline, tuning),
        "candidate": measurement_rejections(candidate_config, candidate, tuning),
    }
    improvement = None
    if (
        math.isfinite(baseline.throughput_rps)
        and baseline.throughput_rps > 0
        and math.isfinite(candidate.throughput_rps)
    ):
        improvement = candidate.throughput_rps / baseline.throughput_rps - 1
    meets_target = improvement is not None and (
        improvement >= tuning.minimum_relative_improvement
        or math.isclose(improvement, tuning.minimum_relative_improvement, rel_tol=1e-12)
    )
    return ConfirmationDecision(
        relative_improvement=improvement, passed=not any(rejections.values()) and meets_target, rejections=rejections
    )


class ReferenceRunner:
    """Own trial composition, source provenance, and final confirmation runs."""

    def __init__(self, config: ReferenceConfig, *, docker: str, docker_context: str | None, redis_server: str) -> None:
        """Validate immutable sources before starting any external resources."""
        self.config = config
        self.docker = _Docker(docker, docker_context)
        self.redis_server = redis_server
        if os.environ.get("TRITON_CONNECTOR_REDIS_URL"):
            raise ValueError("Unset TRITON_CONNECTOR_REDIS_URL: the reference runner must use its owned Redis")
        if not version("tritonclient").startswith(PROFILES[config.profile].client_version.rstrip("*")):
            raise ValueError("Installed tritonclient does not match the selected reference profile")
        self.checkpoint_sha256 = _digest(config.checkpoint)
        if (
            config.expected_checkpoint_sha256 is not None
            and self.checkpoint_sha256 != config.expected_checkpoint_sha256
        ):
            raise ValueError("Checkpoint SHA256 differs from expected_checkpoint_sha256")
        paths = sorted(collect_image_paths(config.image_dir))[
            config.image_offset : config.image_offset + config.performance.max_images
        ]
        if len(paths) != config.performance.max_images:
            raise ValueError("Reference corpus must contain the configured number of images")
        self.images = tuple(CorpusImage(path, _digest(path), config.performance.max_image_bytes) for path in paths)
        self.ids = [str(image.path.relative_to(config.image_dir)) for image in self.images]
        self.baseline_predictions: list[ImageDetectionResult] | None = None
        self.probes: list[TrialEvidence] = []

    async def _predict(self, spec: ModelSpec, concurrency: int) -> tuple[list[ImageDetectionResult], list[str]]:
        # Triton's generated SDK return objects are isolated to this boundary.
        grpc = sdk("tritonclient.grpc", "inference")
        inference: Any = sdk("tritonclient.grpc.aio", "inference").InferenceServerClient(spec.endpoint)
        semaphore = asyncio.Semaphore(concurrency)
        results: list[ImageDetectionResult] = []
        failed: list[str] = []

        async def predict(image: CorpusImage, image_id: str) -> None:
            async with semaphore:
                try:
                    encoded = np.frombuffer(await asyncio.to_thread(image.read), dtype=np.uint8).reshape(1, -1)
                    tensor: Any = grpc.InferInput(spec.input_name, list(encoded.shape), "UINT8")
                    tensor.set_data_from_numpy(encoded)
                    result: Any = await inference.infer(spec.name, [tensor], client_timeout=120)
                except InferenceServerException as error:
                    logger.error("Parity inference failed for {}: {}", image_id, error)
                    failed.append(image_id)
                    return
                detections: list[Detection] = []
                values = np.asarray(result.as_numpy(spec.output_name), dtype=np.float64)
                if values.ndim != 2 or values.shape[1] != 6 or not np.isfinite(values).all():  # noqa: PLR2004 - detection tensor contract.
                    raise ValueError("Reference model must return finite Nx6 detections")
                for value in values:
                    x1, y1, x2, y2, confidence, raw_class = (float(item) for item in value)
                    if raw_class != int(raw_class):
                        raise ValueError("Reference model returned a noninteger class ID")
                    detections.append(
                        Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=confidence, class_id=int(raw_class))
                    )
                results.append(ImageDetectionResult(image_path=image_id, model_name=spec.name, detections=detections))

        try:
            async with asyncio.TaskGroup() as tasks:
                for image, image_id in zip(self.images, self.ids, strict=True):
                    tasks.create_task(predict(image, image_id))
        finally:
            await inference.close()
        return results, failed

    async def _measure(
        self, candidate: PerformanceCandidate, spec: ModelSpec, ports: _Ports, rate: float, *, probe: bool
    ) -> PerformanceResult:
        with (
            _redis(self.redis_server) as (url, redis_pid),
            tempfile.TemporaryDirectory(prefix="reference-app-") as temporary,
        ):
            data = self.config.performance.model_dump()
            data.update(
                redis_url=url,
                input_stream="reference-input",
                output_stream="reference-output",
                model_name=spec.name,
                offered_rate_fps=rate,
            )
            if probe:
                data.update(warmup_s=self.config.probe_warmup_s, duration_s=self.config.probe_duration_s, repetitions=1)
            config = PerformanceConfig.model_validate(data)
            app = {
                "redis_url": url,
                "input_stream": config.input_stream,
                "output_stream": config.output_stream,
                "models": {spec.name: spec.model_dump(mode="json")},
                "routing": {"default_targets": [spec.name]},
                "worker": {"max_images": candidate.max_images, "max_inferences": candidate.max_inferences},
            }
            app_path = Path(temporary) / "app.yaml"
            app_path.write_text(yaml.safe_dump(app))
            stop = asyncio.Event()
            async with httpx.AsyncClient(timeout=5) as client, asyncio.TaskGroup() as tasks:
                worker = tasks.create_task(run(app_path, stop=stop))
                try:
                    result = await run_performance_benchmark(
                        config,
                        self.config.image_dir,
                        transport=_OwnedTransport(config),
                        observer=_Observer(client, ports, spec.name.removesuffix("_worker"), redis_pid),
                    )
                finally:
                    stop.set()
                    async with asyncio.timeout(self.config.shutdown_timeout_s):
                        await worker
            expected = dict(zip(self.ids, (image.sha256 for image in self.images), strict=True))
            if result.corpus_sha256 != expected:
                raise ValueError("Measurement corpus differs from the parity corpus")
            return result.model_copy(
                update={
                    "environment": {
                        **result.environment,
                        "triton_image_id": ports.image_id,
                        "triton_server_metadata": json.dumps(ports.server_metadata, sort_keys=True),
                    }
                }
            )

    @contextmanager
    def _serve(
        self, candidate: PerformanceCandidate, *, nms: NmsModelConfig | None = None
    ) -> Generator[tuple[ModelSpec, _Ports, dict[str, str]]]:
        with tempfile.TemporaryDirectory(prefix="reference-models-") as temporary:
            root = Path(temporary) / "models"
            spec = prepare_repository(root, self.config, candidate, nms=nms)
            artifacts = {
                str(path.relative_to(root)): _digest(path) for path in sorted(root.rglob("*")) if path.is_file()
            }
            with self.docker.serve(root, self.config) as ports:
                nms_config_path = f"{spec.name}_nms/config.pbtxt"
                ports.provenance = ServingProvenance(
                    profile=self.config.profile,
                    precision=candidate.precision,
                    server_image_id=ports.image_id,
                    artifact_sha256=artifacts,
                    corpus_sha256=dict(zip(self.ids, (image.sha256 for image in self.images), strict=True)),
                    nms_config_path=nms_config_path,
                    nms_config=(root / nms_config_path).read_text(),
                )
                yield (
                    spec.model_copy(update={"endpoint": f"127.0.0.1:{ports.grpc[0].host_port}", "timeout_s": 120.0}),
                    ports,
                    artifacts,
                )

    def evaluate(self, candidate: PerformanceCandidate) -> CandidateMeasurement:
        """Evaluate short probes; retain all failing rates and fidelity evidence."""
        logger.info("Reference candidate {}: {}", len(self.probes) + 1, candidate.model_dump())
        with self._serve(candidate) as (spec, ports, artifacts):
            startup_concurrency = max(candidate.max_images, candidate.instance_count * 2)
            predictions, failures = asyncio.run(self._predict(spec, startup_concurrency))
            if self.baseline_predictions is None:
                self.baseline_predictions = predictions
            parity = compare_detection_parity(
                self.baseline_predictions,
                predictions,
                expected_image_ids=self.ids,
                failed_image_ids=failures,
                thresholds=self.config.parity_thresholds(candidate.precision),
            )
            rates: list[PerformanceResult] = []
            for rate in self.config.offered_rates_fps:
                result = asyncio.run(self._measure(candidate, spec, ports, rate, probe=True))
                rates.append(result)
                logger.info(
                    "Probe {} fps: sustainable={}, p99={}",
                    rate,
                    result.sustainable,
                    result.repetitions[0].p99_latency_ms,
                )
                if not result.sustainable:
                    break
            sustainable = [result for result in rates if result.sustainable]
            chosen = (
                max(sustainable, key=lambda result: measurement(result, parity_passed=parity.passed).throughput_rps)
                if sustainable
                else rates[0]
            )
            value = measurement(chosen, parity_passed=parity.passed)
            self.probes.append(
                TrialEvidence(
                    candidate=candidate,
                    artifact_sha256=artifacts,
                    environment={"triton_image_id": ports.image_id, "triton_server_metadata": ports.server_metadata},
                    parity=parity,
                    rates=rates,
                    chosen_rate_fps=chosen.config.offered_rate_fps if sustainable else None,
                    measurement=value,
                )
            )
            return value

    def _confirm(self, candidate: PerformanceCandidate) -> tuple[PerformanceResult, DetectionParityReport]:
        evidence = next(probe for probe in self.probes if probe.candidate == candidate)
        if evidence.chosen_rate_fps is None:
            raise ValueError("Cannot confirm a candidate without a sustainable probe rate")
        with self._serve(candidate) as (spec, ports, artifacts):
            if artifacts != evidence.artifact_sha256 or any(
                _digest(image.path) != image.sha256 for image in self.images
            ):
                raise ValueError("Confirmation artifacts or corpus differ from probed parity evidence")
            if ports.image_id != evidence.environment["triton_image_id"]:
                raise ValueError("Confirmation Triton image differs from the probed server")
            # Exercise every component pool before measuring. A single request
            # can leave additional DALI instances cold even after readiness.
            predictions, failures = asyncio.run(
                self._predict(spec, max(candidate.max_images, candidate.instance_count * 2))
            )
            parity = compare_detection_parity(
                self.baseline_predictions or [],
                predictions,
                expected_image_ids=self.ids,
                failed_image_ids=failures,
                thresholds=self.config.parity_thresholds(candidate.precision),
            )
            if not parity.passed:
                raise ValueError(f"Confirmation model failed fresh full-corpus parity: {parity.issues}")
            result = asyncio.run(self._measure(candidate, spec, ports, evidence.chosen_rate_fps, probe=False))
            return result, parity

    def _ap_provenance(self, trial: ParityTrial) -> PairedServingProvenance | None:
        if trial.provenance is None or trial.ap_provenance is None:
            trial.ap_provenance_issues.append("Operating/AP serving provenance is missing")
            return None
        pair = PairedServingProvenance(operating=trial.provenance, ap=trial.ap_provenance)
        trial.ap_provenance_issues.extend(compare_serving_provenance(pair))
        corpus = dict(zip(self.ids, (image.sha256 for image in self.images), strict=True))
        if (pair.operating.artifact_sha256, pair.ap.artifact_sha256, pair.operating.corpus_sha256) != (
            trial.artifact_sha256,
            trial.ap_artifact_sha256,
            corpus,
        ):
            trial.ap_provenance_issues.append("AP provenance does not bind the recorded artifacts or corpus")
        if (pair.operating.server_image_id, pair.ap.server_image_id) != (
            trial.environment.get("triton_image_id"),
            trial.ap_environment.get("triton_image_id"),
        ):
            trial.ap_provenance_issues.append("AP provenance does not bind the recorded server images")
        return pair

    def run_parity(
        self, *, precision: Literal["fp32", "fp16", "both"] = "both", annotations: Path | None = None
    ) -> ParityOnlyReport:
        """Run a fresh owned server per precision and preserve all predictions."""
        trials: list[ParityTrial] = []
        baseline: list[ImageDetectionResult] | None = None
        baseline_failures: list[str] = []
        precisions: tuple[Literal["fp32", "fp16"], ...] = ("fp32",) if precision == "fp32" else ("fp32", "fp16")
        for selected in precisions:
            candidate = PerformanceCandidate(precision=selected)
            with self._serve(candidate) as (spec, ports, artifacts):
                predictions, failures = asyncio.run(self._predict(spec, candidate.max_images))
                if baseline is None:
                    baseline, baseline_failures = predictions, failures
                parity = compare_detection_parity(
                    baseline,
                    predictions,
                    expected_image_ids=self.ids,
                    failed_image_ids=[*baseline_failures, *failures],
                    thresholds=self.config.parity_thresholds(selected),
                )
                trials.append(
                    ParityTrial(
                        candidate=candidate,
                        artifact_sha256=artifacts,
                        environment={
                            "triton_image_id": ports.image_id,
                            "triton_server_metadata": ports.server_metadata,
                        },
                        predictions=predictions,
                        provenance=ports.provenance,
                        failed_image_ids=failures,
                        parity=parity,
                    )
                )
        accuracy: CocoAccuracyReport | None = None
        if annotations is not None:
            ap_nms = NmsModelConfig(confidence_threshold=0.001)
            ap_settings = CocoInferenceSettings(
                confidence_threshold=ap_nms.confidence_threshold,
                nms_iou_threshold=ap_nms.iou_threshold,
                class_agnostic_nms=True,
                max_predictions_per_image=ap_nms.max_detections,
            )
            for trial in trials:
                with self._serve(trial.candidate, nms=ap_nms) as (
                    spec,
                    ports,
                    artifacts,
                ):
                    trial.ap_predictions, trial.ap_failed_image_ids = asyncio.run(
                        self._predict(spec, trial.candidate.max_images)
                    )
                    trial.ap_artifact_sha256 = artifacts
                    trial.ap_provenance = ports.provenance
                    trial.ap_environment = {
                        "triton_image_id": ports.image_id,
                        "triton_server_metadata": ports.server_metadata,
                    }
                    pair = self._ap_provenance(trial)
                    if not trial.ap_failed_image_ids and pair is not None and not trial.ap_provenance_issues:
                        trial.coco = evaluate_coco(
                            annotations,
                            trial.ap_predictions,
                            expected_image_ids=self.ids,
                            inference=ap_settings,
                            provenance=pair,
                        )
            if len(trials) > 1 and trials[0].coco is not None and trials[1].coco is not None:
                accuracy = compare_coco_accuracy(trials[0].coco, trials[1].coco)
        ap_passed = annotations is None or (
            all(trial.coco is not None for trial in trials)
            and (len(trials) == 1 or (accuracy is not None and accuracy.passed))
        )
        return ParityOnlyReport(
            config=self.config,
            checkpoint_sha256=self.checkpoint_sha256,
            corpus_sha256=dict(zip(self.ids, (image.sha256 for image in self.images), strict=True)),
            trials=trials,
            passed=all(trial.parity.passed for trial in trials) and ap_passed,
            annotations=annotations,
            accuracy=accuracy,
        )

    def run(self) -> ReferenceReport:
        """Search short probes and confirm accepted baseline/finalist with full settings."""
        tuning = coordinate_search(self.evaluate, config=self.config.tuning)
        report = ReferenceReport(
            config=self.config,
            checkpoint_sha256=self.checkpoint_sha256,
            corpus_sha256=dict(zip(self.ids, (image.sha256 for image in self.images), strict=True)),
            tuning=tuning,
            probes=self.probes,
        )
        if not tuning.baseline.rejections:
            report.confirmation_baseline, report.confirmation_parity["baseline"] = self._confirm(
                tuning.baseline.candidate
            )
        if tuning.target_met:
            report.confirmation_candidate, report.confirmation_parity["candidate"] = self._confirm(
                tuning.selected.candidate
            )
        if report.confirmation_baseline is not None and report.confirmation_candidate is not None:
            baseline = measurement(
                report.confirmation_baseline, parity_passed=tuning.baseline.measurement.parity_passed
            )
            candidate = measurement(
                report.confirmation_candidate, parity_passed=tuning.selected.measurement.parity_passed
            )
            decision = confirm_measurements(
                baseline,
                candidate,
                baseline_config=tuning.baseline.candidate,
                candidate_config=tuning.selected.candidate,
                tuning=self.config.tuning,
            )
            report.confirmed_relative_improvement = decision.relative_improvement
            report.confirmed_target_met = decision.passed
            report.confirmation_rejections = decision.rejections
        return report


def main() -> int:
    """Run an explicitly supplied reference configuration and write JSON evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("performance", "parity"), default="performance")
    parser.add_argument("--precision", choices=("fp32", "fp16", "both"), default="both")
    parser.add_argument("--image-offset", type=int)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--docker", default=os.environ.get("TRITON_DOCKER", "docker"))
    parser.add_argument("--docker-context", default=os.environ.get("TRITON_DOCKER_CONTEXT"))
    parser.add_argument("--redis-server", default=os.environ.get("REDIS_SERVER", "redis-server"))
    arguments = parser.parse_args()
    config = ReferenceConfig.model_validate(yaml.safe_load(arguments.config.read_text()))
    if arguments.image_offset is not None:
        config = ReferenceConfig.model_validate({**config.model_dump(), "image_offset": arguments.image_offset})
    runner = ReferenceRunner(
        config, docker=arguments.docker, docker_context=arguments.docker_context, redis_server=arguments.redis_server
    )
    report = (
        runner.run_parity(precision=arguments.precision, annotations=arguments.annotations)
        if arguments.mode == "parity"
        else runner.run()
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(report.model_dump_json(indent=2))
    passed = report.passed if isinstance(report, ParityOnlyReport) else report.confirmed_target_met
    logger.info("Reference report saved: {}; passed={}", arguments.output, passed)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

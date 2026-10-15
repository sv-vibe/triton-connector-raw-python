"""Validated configuration and evidence for sustained single-image load tests."""

import math

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


class PerformanceConfig(BaseModel):
    """Bounded fixed-rate load; batching belongs exclusively to Triton."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    redis_url: str = "redis://redis:6379"
    input_stream: str = "camera_images"
    output_stream: str = "detection_results"
    model_name: str = "yolo11s"
    offered_rate_fps: float = Field(default=30.0, gt=0)
    warmup_s: float = Field(default=30.0, ge=0)
    duration_s: float = Field(default=60.0, gt=0)
    repetitions: int = Field(default=3, ge=1)
    max_outstanding: int = Field(default=64, ge=1)
    drain_timeout_s: float = Field(default=60.0, gt=0)
    p99_limit_ms: float = Field(default=500.0, gt=0)
    max_ingress_delay_ms: float = Field(default=500.0, gt=0)
    backlog_growth_limit_per_s: float = Field(default=0.1, ge=0)
    sample_interval_s: float = Field(default=1.0, gt=0)
    max_samples: int = Field(default=1_000_000, ge=1)
    max_images: int = Field(default=500, ge=1)
    max_image_bytes: int = Field(default=32 * 1024 * 1024, ge=1)
    max_cpu_rss_bytes: int | None = Field(default=None, gt=0)
    max_gpu_memory_bytes: int | None = Field(default=None, gt=0)
    socket_timeout_s: float = Field(default=5.0, gt=0)
    read_block_ms: int = Field(default=100, ge=1)

    @model_validator(mode="after")
    def bound_samples(self) -> "PerformanceConfig":
        """Bound exact percentile storage and resource sampling before execution."""
        longest_phase = max(self.duration_s, self.warmup_s)
        if math.ceil(longest_phase * self.offered_rate_fps) > self.max_samples:
            raise ValueError("Scheduled offers per phase exceed max_samples")
        if math.ceil(longest_phase / self.sample_interval_s) > self.max_samples:
            raise ValueError("Observation samples per phase exceed max_samples")
        if self.input_stream == self.output_stream:
            raise ValueError("Input and output streams must differ")
        if self.read_block_ms / 1000 >= self.socket_timeout_s:
            raise ValueError("Redis socket timeout must exceed the read block duration")
        return self


class PerformancePhase(BaseModel):
    """Every scheduled offer accounted for, including overload and missing output."""

    model_config = ConfigDict(frozen=True)

    duration_s: float
    wall_time_s: float
    offered: int
    submitted: int
    succeeded: int
    failed: int
    missing: int
    unsubmitted: int
    ignored_results: int
    throughput_fps: float
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    p99_latency_ms: float | None
    p99_submission_lateness_ms: float | None
    max_submission_lateness_ms: float | None
    max_backlog: int
    backlog_growth_per_s: float
    resource_peaks: dict[str, float]
    observation_start: dict[str, JsonValue]
    observation_end: dict[str, JsonValue]
    rejection_reasons: tuple[str, ...]
    sustainable: bool


class PerformanceResult(BaseModel):
    """Reproducible workload and effective configuration with per-run acceptance."""

    model_config = ConfigDict(frozen=True)

    config: PerformanceConfig
    corpus_sha256: dict[str, str]
    environment: dict[str, str]
    warmup: PerformancePhase | None
    repetitions: tuple[PerformancePhase, ...]
    sustainable: bool

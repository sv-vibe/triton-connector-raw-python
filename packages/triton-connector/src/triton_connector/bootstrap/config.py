"""Portable validated configuration; secrets are never logged by this module."""

import os
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from triton_contracts.models import ModelSpec

from triton_connector.application.worker import WorkerSettings


class RoutingSettings(BaseModel):
    """Select aliases by metadata and optional latest side-stream state."""

    model_config = ConfigDict(extra="forbid")

    default_targets: list[str] = Field(default_factory=list)
    metadata_key: str = "camera_id"
    metadata_routes: dict[str, list[str]] = Field(default_factory=dict)
    state_stream: str | None = None
    state_key_field: str = "camera_id"
    state_targets_field: str = "models"
    require_state: bool = False


class EventSettings(BaseModel):
    """Producer field names used only by the default event adapter."""

    model_config = ConfigDict(extra="forbid")

    jpeg_field: str = "image_bytes"
    path_field: str = "image_path"
    metadata_field: str = "metadata"
    timestamp_field: str = "timestamp_ms"


class MetricsSettings(BaseModel):
    """Bounded metric recording and server polling configuration."""

    model_config = ConfigDict(extra="forbid")

    interval_s: float = Field(default=5.0, gt=0)
    max_samples: int = Field(default=1024, ge=1)
    max_series: int = Field(default=1024, ge=1)
    max_buffer: int = Field(default=10_000, ge=1)
    pipeline_size: int = Field(default=256, ge=1)
    triton_metrics_urls: dict[str, str] = Field(default_factory=dict)


class PluginSettings(BaseModel):
    """Trusted Python factories; never sourced from incoming event data."""

    model_config = ConfigDict(extra="forbid")

    event_adapter: str | None = None
    router: str | None = None
    state_decoder: str | None = None
    prediction_decoders: dict[str, str] = Field(default_factory=dict)


class AppSettings(BaseModel):
    """Complete worker configuration with portable stream defaults."""

    model_config = ConfigDict(extra="forbid")

    redis_url: SecretStr = SecretStr("redis://localhost:6379/0")
    input_stream: str = "images"
    output_stream: str = "predictions"
    metrics_stream: str = "metrics"
    group: str = "triton-connector"
    consumer: str = "worker-1"
    component: str = "triton-connector"
    lease_ttl_ms: int = Field(default=30_000, ge=1000)
    side_streams: list[str] = Field(default_factory=list)
    max_state_keys: int = Field(default=100_000, ge=1)
    models: dict[str, ModelSpec] = Field(min_length=1)
    worker: WorkerSettings = Field(default_factory=WorkerSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    event: EventSettings = Field(default_factory=EventSettings)
    metrics: MetricsSettings = Field(default_factory=MetricsSettings)
    plugins: PluginSettings = Field(default_factory=PluginSettings)

    @model_validator(mode="after")
    def validate_connections(self) -> Self:
        """Reject feedback loops and unresolved routes before opening connections."""
        streams = [self.input_stream, self.output_stream, self.metrics_stream, *self.side_streams]
        if any(not stream for stream in streams) or len(set(streams)) != len(streams):
            raise ValueError("Input, output, metrics and side streams must be nonempty and distinct")
        aliases = [*self.routing.default_targets]
        for targets in self.routing.metadata_routes.values():
            aliases.extend(targets)
        unknown = set(aliases) - self.models.keys()
        if unknown:
            raise ValueError(f"Unknown model aliases in routing: {sorted(unknown)}")
        if self.routing.state_stream is not None and self.routing.state_stream not in self.side_streams:
            raise ValueError("Routing state_stream must be included in side_streams")
        if self.routing.require_state and self.routing.state_stream is None:
            raise ValueError("require_state needs a configured state_stream")
        if self.worker.heartbeat_s * 1000 >= self.lease_ttl_ms / 2:
            raise ValueError("Heartbeat interval must be less than half the ownership lease duration")
        return self


def load_config(path: Path) -> AppSettings:
    """Load YAML and optionally override the secret Redis URL from the environment."""
    with path.open(encoding="utf-8") as source:
        raw: object = yaml.safe_load(source)
    config = AppSettings.model_validate(raw)
    redis_url = os.environ.get("TRITON_CONNECTOR_REDIS_URL")
    if redis_url:
        config.redis_url = SecretStr(redis_url)
    return config

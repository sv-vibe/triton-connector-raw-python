"""Triton model configuration and config.pbtxt rendering."""

from pathlib import Path
from typing import Self

from jinja2 import Environment, FileSystemLoader
from pydantic import BaseModel, Field, field_validator, model_validator

from triton_deploy_tools._algorithms.triton_types import (
    TritonDataType,
    TritonInstanceKind,
    TritonTensorSpec,
)

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_JINJA_ENV = Environment(
    loader=FileSystemLoader(_TEMPLATE_DIR),
    lstrip_blocks=True,
    trim_blocks=True,
    keep_trailing_newline=False,
    autoescape=False,  # noqa: S701 - renders Python/protobuf source, not HTML
)


class WarmupInputSpec(BaseModel):
    """Specification for a single warmup input tensor."""

    data_type: TritonDataType
    dims: list[int]
    zero_data: bool = True


class ModelWarmupConfig(BaseModel):
    """Configuration for a single model warmup entry."""

    name: str
    batch_size: int
    inputs: dict[str, WarmupInputSpec]


class DynamicBatchingConfig(BaseModel):
    """Configuration for Triton dynamic batching."""

    max_queue_delay_microseconds: int = Field(default=0, ge=0)
    preferred_batch_size: list[int] = Field(default_factory=list[int])

    @field_validator("preferred_batch_size")
    @classmethod
    def _valid_preferred_sizes(cls, value: list[int]) -> list[int]:
        if any(size <= 0 for size in value) or len(value) != len(set(value)):
            raise ValueError("Preferred batch sizes must be positive and unique")
        return value


class OptimizationConfig(BaseModel):
    """Configuration for Triton model optimization."""

    graph_level: int = -1
    cuda_graphs: bool = False
    trt_acceleration: bool = False


class EnsembleStepMapping(BaseModel):
    """Maps an ensemble model I/O name to a step's I/O name."""

    key: str
    value: str


class EnsembleStep(BaseModel):
    """A single step in a Triton ensemble schedule."""

    model_name: str
    model_version: int = -1
    input_map: list[EnsembleStepMapping] = []
    output_map: list[EnsembleStepMapping] = []


class TritonModelConfig(BaseModel):
    """Full Triton model configuration that renders to config.pbtxt format."""

    name: str
    platform: str = "onnxruntime_onnx"
    backend: str | None = None
    max_batch_size: int = Field(default=0, ge=0)
    inputs: list[TritonTensorSpec]
    outputs: list[TritonTensorSpec]
    instance_count: int = Field(default=1, ge=1)
    instance_kind: TritonInstanceKind = TritonInstanceKind.KIND_GPU
    default_model_filename: str = ""
    dynamic_batching: DynamicBatchingConfig | None = None
    optimization: OptimizationConfig | None = None
    model_warmup: list[ModelWarmupConfig] | None = None
    ensemble_scheduling: list[EnsembleStep] | None = None
    parameters: dict[str, str] = {}

    @model_validator(mode="after")
    def _validate_scheduler(self) -> Self:
        if self.dynamic_batching is not None:
            if self.platform == "ensemble" or self.ensemble_scheduling is not None:
                raise ValueError("Configure dynamic batching on composing models, not the ensemble")
            if self.max_batch_size == 0:
                raise ValueError("Dynamic batching requires a positive max_batch_size")
            if any(size > self.max_batch_size for size in self.dynamic_batching.preferred_batch_size):
                raise ValueError("Preferred batch sizes cannot exceed max_batch_size")
        return self

    def to_pbtxt(self) -> str:
        """Render this configuration as Triton config.pbtxt protobuf text."""
        return _JINJA_ENV.get_template("config.pbtxt.j2").render(config=self).strip()

"""Validated model manifests independent of Triton client SDK objects."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelSpec(BaseModel):
    """Explicit encoded-image model contract used by the worker."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    version: str = ""
    endpoint: str = "localhost:8001"
    input_name: str = "INPUT_IMAGE"
    output_name: str = "OUTPUT_DETECTIONS"
    kind: str = Field(default="detection", min_length=1)
    input_shape: tuple[int, ...] | None = None
    output_shape: tuple[int, ...] | None = None
    max_batch_size: int = Field(default=0, ge=0)
    labels: dict[int, str] = Field(default_factory=dict[int, str])
    classification_logits: bool = True
    detection_coordinates: Literal["original_xyxy"] = "original_xyxy"
    timeout_s: float = Field(default=30.0, gt=0)

    @model_validator(mode="after")
    def validate_encoded_shape(self) -> Self:
        """Allow one JPEG with either implicit or explicit physical batch axes."""
        allowed = {(-1, -1)} if self.max_batch_size else {(-1,), (1, -1)}
        if self.input_shape is not None and self.input_shape not in allowed:
            raise ValueError("input_shape must describe one encoded JPEG and match max_batch_size")
        return self

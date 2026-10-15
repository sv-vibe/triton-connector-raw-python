"""Local value models for standalone pre/postprocessing bridges."""

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, SerializeAsAny

from triton_deploy_tools._algorithms.classification.models import ClassificationPrediction
from triton_deploy_tools._algorithms.detection.models import Detection


class InferenceOutput(BaseModel):
    """Raw model outputs and explicit preprocessing geometry."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    model_name: str
    model_version: str = ""
    outputs: dict[str, npt.NDArray[np.float32]]
    inference_time_ms: float = 0.0
    preprocess_scale: float = 1.0
    preprocess_pad: tuple[int, int] = (0, 0)


class DetectionResult(BaseModel):
    """Detection bridge result independent of worker internals."""

    detections: tuple[Detection, ...]
    model_name: str
    inference_time_ms: float = 0.0


class ClassificationResult(BaseModel):
    """Classification bridge result independent of worker internals."""

    predictions: tuple[SerializeAsAny[ClassificationPrediction], ...]
    model_name: str
    inference_time_ms: float = 0.0

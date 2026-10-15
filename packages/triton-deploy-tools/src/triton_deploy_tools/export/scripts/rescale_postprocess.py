"""Standalone Triton backend to undo letterbox coordinates."""

import json
from importlib import import_module
from typing import Any

import numpy as np

# Backend utility module exists only inside the Triton server image.
pb_utils: Any = import_module("triton_python_backend_utils")


class TritonPythonModel:
    """Rescale tensors produced by a single-image detection ensemble."""

    def initialize(self, args: dict[str, str]) -> None:
        """Read the output rank configured by the repository generator."""
        config = json.loads(args.get("model_config", "{}"))
        self._squeeze = config.get("parameters", {}).get("squeeze_batch", {}).get("string_value") == "true"

    def execute(self, requests: list[Any]) -> list[Any]:
        """Return detections in original pixel coordinates."""
        responses: list[Any] = []
        for request in requests:
            detections = pb_utils.get_input_tensor_by_name(request, "DETECTIONS").as_numpy()
            scale = pb_utils.get_input_tensor_by_name(request, "SCALE").as_numpy()
            pad_left = pb_utils.get_input_tensor_by_name(request, "PAD_LEFT").as_numpy()
            pad_top = pb_utils.get_input_tensor_by_name(request, "PAD_TOP").as_numpy()

            if detections.ndim == 3:  # noqa: PLR2004 - fixed tensor rank, geometry or text format
                detections = detections[0]

            detections = np.asarray(detections, dtype=np.float32)
            rescaled = detections.copy()
            s = float(scale.flat[0])
            pl = float(pad_left.flat[0])
            pt = float(pad_top.flat[0])

            if s > 0 and len(rescaled) > 0:
                rescaled[:, 0] = (detections[:, 0] - pl) / s
                rescaled[:, 1] = (detections[:, 1] - pt) / s
                rescaled[:, 2] = (detections[:, 2] - pl) / s
                rescaled[:, 3] = (detections[:, 3] - pt) / s

            output = pb_utils.Tensor(
                "RESCALED_DETECTIONS",
                (rescaled if self._squeeze else rescaled[np.newaxis, ...]).astype(np.float32),
            )
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses

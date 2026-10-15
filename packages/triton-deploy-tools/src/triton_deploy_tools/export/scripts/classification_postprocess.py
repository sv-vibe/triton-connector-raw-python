"""Standalone classification boundary: FP32 logits with no physical batch axis."""

from importlib import import_module
from typing import Any

import numpy as np

# This opaque utility API is provided by the Triton Python backend image.
pb_utils: Any = import_module("triton_python_backend_utils")


class TritonPythonModel:
    """Normalize a single-image classifier output to the worker tensor contract."""

    def execute(self, requests: list[Any]) -> list[Any]:
        """Remove the model's physical singleton batch axis and return FP32."""
        responses: list[Any] = []
        for request in requests:
            logits = pb_utils.get_input_tensor_by_name(request, "INPUT_LOGITS").as_numpy()
            output = np.asarray(logits, dtype=np.float32).reshape(-1)
            tensor = pb_utils.Tensor("OUTPUT_CLASSIFICATION", output)
            responses.append(pb_utils.InferenceResponse(output_tensors=[tensor]))
        return responses

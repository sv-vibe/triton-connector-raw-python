"""Standalone Triton backend for class-agnostic YOLO NMS."""

import json
from importlib import import_module
from typing import Any

import numpy as np
import numpy.typing as npt

# The Triton server owns this opaque backend API.
pb_utils: Any = import_module("triton_python_backend_utils")


def _xywh_to_xyxy(boxes: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = x - w / 2
    y1 = y - h / 2
    x2 = x + w / 2
    y2 = y + h / 2
    return np.asarray(np.stack([x1, y1, x2, y2], axis=1), dtype=np.float32)


def _apply_nms(
    predictions: npt.NDArray[np.float32],
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
) -> npt.NDArray[np.float32]:
    if predictions.ndim == 3:  # noqa: PLR2004 - fixed tensor rank, geometry or text format
        predictions = predictions[0]

    predictions = np.asarray(predictions, dtype=np.float32)
    # Exported standard YOLO tensors have [batch, 4 + classes, anchors] layout.
    predictions = predictions.T
    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]

    max_scores = class_scores.max(axis=1)
    class_ids = class_scores.argmax(axis=1)

    mask = max_scores > confidence_threshold
    boxes_xywh = boxes_xywh[mask]
    max_scores = max_scores[mask]
    class_ids = class_ids[mask]

    if len(max_scores) == 0:
        return np.zeros((0, 6), dtype=np.float32)

    boxes_xyxy = _xywh_to_xyxy(boxes_xywh)

    order = np.argsort(-max_scores, kind="stable")
    kept: list[int] = []
    while order.size and len(kept) < max_detections:
        index = int(order[0])
        kept.append(index)
        remaining = order[1:]
        lower = np.maximum(boxes_xyxy[index, :2], boxes_xyxy[remaining, :2])
        upper = np.minimum(boxes_xyxy[index, 2:], boxes_xyxy[remaining, 2:])
        intersection = np.prod(np.maximum(upper - lower, 0), axis=1)
        current_area = np.prod(boxes_xyxy[index, 2:] - boxes_xyxy[index, :2])
        areas = np.prod(boxes_xyxy[remaining, 2:] - boxes_xyxy[remaining, :2], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            overlap = intersection / (current_area + areas - intersection)
        order = remaining[~(overlap > iou_threshold)]
    keep = np.asarray(kept, dtype=np.intp)

    result = np.column_stack(
        [
            boxes_xyxy[keep],
            max_scores[keep].reshape(-1, 1),
            class_ids[keep].astype(np.float32).reshape(-1, 1),
        ]
    )
    return result.astype(np.float32)


class TritonPythonModel:
    """Execute NMS for encoded-image ensembles."""

    def initialize(self, args: dict[str, str]) -> None:
        """Read validated confidence, overlap and count limits."""
        model_config = json.loads(args["model_config"])
        params = model_config.get("parameters", {})
        self.confidence_threshold = float(params["confidence_threshold"]["string_value"])
        self.iou_threshold = float(params["iou_threshold"]["string_value"])
        self.max_detections = int(params["max_detections"]["string_value"])

    def execute(self, requests: list[Any]) -> list[Any]:
        """Return one NMS response per request."""
        responses: list[Any] = []
        for request in requests:
            input_tensor = pb_utils.get_input_tensor_by_name(request, "INPUT_0")
            predictions = input_tensor.as_numpy()
            detections = _apply_nms(
                predictions,
                self.confidence_threshold,
                self.iou_threshold,
                self.max_detections,
            )
            if detections.shape[0] == 0:
                detections = np.zeros((0, 6), dtype=np.float32)
            output_tensor = pb_utils.Tensor("OUTPUT_0", detections[np.newaxis, ...])
            response = pb_utils.InferenceResponse(output_tensors=[output_tensor])
            responses.append(response)
        return responses

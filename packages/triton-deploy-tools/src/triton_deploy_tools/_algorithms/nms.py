"""Float32 box geometry and non-maximum suppression without an ML SDK."""

import numpy as np
import numpy.typing as npt


def box_iou(first: npt.NDArray[np.float32], second: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Compute continuous-coordinate IoU using the torchvision area convention."""
    first_area = np.prod(np.maximum(first[:, 2:] - first[:, :2], 0), axis=1)
    second_area = np.prod(np.maximum(second[:, 2:] - second[:, :2], 0), axis=1)
    lower = np.maximum(first[:, None, :2], second[None, :, :2])
    upper = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.prod(np.maximum(upper - lower, 0), axis=2)
    union = first_area[:, None] + second_area[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(intersection / union, dtype=np.float32)


def nms(
    boxes: npt.NDArray[np.float32],
    scores: npt.NDArray[np.float32],
    iou_threshold: float,
) -> list[int]:
    """Retain descending-score boxes whose IoU is at most the threshold."""
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        index = int(order[0])
        keep.append(index)
        remaining = order[1:]
        overlaps = box_iou(boxes[index : index + 1], boxes[remaining])[0]
        order = remaining[~(overlaps > iou_threshold)]
    return keep

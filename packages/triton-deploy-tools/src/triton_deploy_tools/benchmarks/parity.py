"""Fail-closed detection fidelity gates against a fixed reference corpus."""

import math
from collections import Counter
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from triton_deploy_tools.models.detection import Detection, ImageDetectionResult


class ParityThresholds(BaseModel):
    """Inclusive, baseline-relative acceptance limits; these are not accuracy metrics."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    min_precision: float = Field(default=0.99, ge=0.0, le=1.0)
    min_recall: float = Field(default=0.99, ge=0.0, le=1.0)
    min_iou: float = Field(default=0.95, gt=0.0, le=1.0)
    max_confidence_difference: float = Field(default=0.02, ge=0.0)


class DetectionMatch(BaseModel):
    """One same-class matched pair in original-image coordinates."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    baseline_index: int = Field(ge=0)
    candidate_index: int = Field(ge=0)
    iou: float = Field(ge=0, le=1)
    confidence_difference: float = Field(ge=0)
    coordinate_difference: tuple[float, float, float, float]


class ImageParityResult(BaseModel):
    """Deterministic matches and unmatched detection indices in one image."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    image_id: str
    matched_count: int
    matches: list[DetectionMatch] = Field(default_factory=list[DetectionMatch])
    unmatched_baseline_indices: list[int]
    unmatched_candidate_indices: list[int]
    max_confidence_difference: float


class DetectionParityReport(BaseModel):
    """Auditable pass/fail evidence, including malformed or incomplete input."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    thresholds: ParityThresholds = Field(default_factory=ParityThresholds)
    issues: list[str]
    per_image: list[ImageParityResult]
    precision: float
    recall: float
    max_confidence_difference: float


def _coverage_issues(label: str, ids: Sequence[str], expected: set[str]) -> list[str]:
    counts = Counter(ids)
    issues: list[str] = []
    if duplicates := sorted(key for key, count in counts.items() if count > 1):
        issues.append(f"{label} duplicate image IDs: {duplicates}")
    if missing := sorted(expected - counts.keys()):
        issues.append(f"{label} missing image IDs: {missing}")
    if unexpected := sorted(counts.keys() - expected):
        issues.append(f"{label} unexpected image IDs: {unexpected}")
    return issues


def valid_detection(detection: Detection) -> bool:
    """Check finite scores and positive finite box area without casting coordinates."""
    numbers = (detection.x1, detection.y1, detection.x2, detection.y2, detection.confidence)
    scores = detection.all_class_scores or ()
    if not all(math.isfinite(value) for value in (*numbers, *scores)):
        return False
    width, height = detection.x2 - detection.x1, detection.y2 - detection.y1
    area = width * height
    return width > 0 and height > 0 and area > 0 and math.isfinite(area)


def _iou(first: Detection, second: Detection) -> float:
    # Keep Python double precision here: float32 would move an exact 0.95
    # boundary below its configured threshold. Runtime NMS remains unchanged.
    width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    intersection = width * height
    first_area = (first.x2 - first.x1) * (first.y2 - first.y1)
    second_area = (second.x2 - second.x1) * (second.y2 - second.y1)
    # Scaling avoids overflowing the sum of two otherwise finite areas.
    scale = max(first_area, second_area)
    return (intersection / scale) / (first_area / scale + second_area / scale - intersection / scale)


def _compare_image(
    image_id: str,
    baseline: list[Detection],
    candidate: list[Detection],
    thresholds: ParityThresholds,
) -> ImageParityResult:
    references = [(index, detection) for index, detection in enumerate(baseline) if valid_detection(detection)]
    predictions = [(index, detection) for index, detection in enumerate(candidate) if valid_detection(detection)]
    pairs = sorted(
        (-_iou(reference, prediction), reference_index, prediction_index)
        for reference_index, reference in references
        for prediction_index, prediction in predictions
        if reference.class_id == prediction.class_id
    )
    reference_used: set[int] = set()
    candidate_used: set[int] = set()
    confidence_difference = 0.0
    matches: list[DetectionMatch] = []
    for negative_iou, reference_index, prediction_index in pairs:
        if -negative_iou < thresholds.min_iou:
            break
        if reference_index in reference_used or prediction_index in candidate_used:
            continue
        reference, prediction = baseline[reference_index], candidate[prediction_index]
        matches.append(
            DetectionMatch(
                baseline_index=reference_index,
                candidate_index=prediction_index,
                iou=-negative_iou,
                confidence_difference=abs(reference.confidence - prediction.confidence),
                coordinate_difference=(
                    prediction.x1 - reference.x1,
                    prediction.y1 - reference.y1,
                    prediction.x2 - reference.x2,
                    prediction.y2 - reference.y2,
                ),
            )
        )
        reference_used.add(reference_index)
        candidate_used.add(prediction_index)
        confidence_difference = max(
            confidence_difference,
            abs(baseline[reference_index].confidence - candidate[prediction_index].confidence),
        )
    return ImageParityResult(
        image_id=image_id,
        matched_count=len(reference_used),
        matches=matches,
        unmatched_baseline_indices=[index for index in range(len(baseline)) if index not in reference_used],
        unmatched_candidate_indices=[index for index in range(len(candidate)) if index not in candidate_used],
        max_confidence_difference=confidence_difference,
    )


def _exceeds(value: float, maximum: float) -> bool:
    """Ignore only floating subtraction roundoff at an inclusive threshold."""
    return value > maximum and not math.isclose(value, maximum, rel_tol=1e-12, abs_tol=0.0)


def compare_detection_parity(
    baseline: list[ImageDetectionResult],
    candidate: list[ImageDetectionResult],
    *,
    expected_image_ids: Sequence[str],
    thresholds: ParityThresholds | None = None,
    failed_image_ids: Sequence[str] = (),
) -> DetectionParityReport:
    """Match same-class detections by descending IoU, then original index.

    Both collections must exactly cover the independently supplied corpus,
    including images with no detections. Callers must include failed inference
    IDs; an empty detection list represents a successful empty prediction only.
    Duplicate, missing, failed, or nonfinite inputs always fail the gate.
    """
    limits = thresholds or ParityThresholds()
    expected = set(expected_image_ids)
    issues = _coverage_issues("expected", expected_image_ids, expected)
    if not expected:
        issues.append("expected image corpus is empty")
    if failed_image_ids:
        issues.append(f"failed image IDs: {sorted(set(failed_image_ids))}")
    for label, results in (("baseline", baseline), ("candidate", candidate)):
        issues.extend(_coverage_issues(label, [result.image_path for result in results], expected))
        for result in results:
            invalid = [index for index, detection in enumerate(result.detections) if not valid_detection(detection)]
            if invalid:
                issues.append(f"{label} invalid detection indices for {result.image_path}: {invalid}")
    baseline_by_id = {result.image_path: result.detections for result in baseline}
    candidate_by_id = {result.image_path: result.detections for result in candidate}
    per_image = [
        _compare_image(image_id, baseline_by_id.get(image_id, []), candidate_by_id.get(image_id, []), limits)
        for image_id in sorted(expected | baseline_by_id.keys() | candidate_by_id.keys())
    ]
    matched = sum(result.matched_count for result in per_image)
    baseline_count = matched + sum(len(result.unmatched_baseline_indices) for result in per_image)
    candidate_count = matched + sum(len(result.unmatched_candidate_indices) for result in per_image)
    precision = matched / candidate_count if candidate_count else 1.0
    recall = matched / baseline_count if baseline_count else 1.0
    max_difference = max((result.max_confidence_difference for result in per_image), default=0.0)
    if precision < limits.min_precision:
        issues.append("relative precision below threshold")
    if recall < limits.min_recall:
        issues.append("relative recall below threshold")
    if _exceeds(max_difference, limits.max_confidence_difference):
        issues.append("matched confidence difference exceeds threshold")
    return DetectionParityReport(
        passed=not issues,
        thresholds=limits,
        issues=issues,
        per_image=per_image,
        precision=precision,
        recall=recall,
        max_confidence_difference=max_difference,
    )

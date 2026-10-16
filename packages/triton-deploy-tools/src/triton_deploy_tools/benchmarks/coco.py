"""Annotation-backed COCO bbox evaluation at the optional SDK boundary."""

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from triton_deploy_tools._optional import sdk
from triton_deploy_tools.benchmarks.parity import valid_detection
from triton_deploy_tools.models.detection import ImageDetectionResult

Sha256 = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]


# Official contiguous YOLO COCO80 order mapped to the COCO annotation IDs.
COCO_CATEGORY_IDS = (
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    27,
    28,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    46,
    47,
    48,
    49,
    50,
    51,
    52,
    53,
    54,
    55,
    56,
    57,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    65,
    67,
    70,
    72,
    73,
    74,
    75,
    76,
    77,
    78,
    79,
    80,
    81,
    82,
    84,
    85,
    86,
    87,
    88,
    89,
    90,
)


COCO_CATEGORY_NAMES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


class _Image(BaseModel):
    id: int = Field(gt=0)
    file_name: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class _Category(BaseModel):
    id: int = Field(gt=0)
    name: str


class _Annotation(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    id: int = Field(gt=0)
    image_id: int = Field(gt=0)
    category_id: int = Field(gt=0)
    bbox: tuple[float, float, float, float]
    area: float = Field(ge=0)
    iscrowd: int = Field(ge=0, le=1)


class _Dataset(BaseModel):
    images: list[_Image]
    categories: list[_Category]
    annotations: list[_Annotation]


class CocoDetection(BaseModel):
    """Validated COCO result row: original-image xywh and sparse category ID."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    image_id: int
    category_id: int
    bbox: tuple[float, float, float, float]
    score: float = Field(ge=0, le=1)


class CocoPredictions(BaseModel):
    """Complete evaluation population, including successful empty predictions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    annotation_sha256: str
    image_ids: list[int]
    image_names: dict[str, int]
    detections: list[CocoDetection]


class CocoInferenceSettings(BaseModel):
    """Actual caller-supplied postprocessing provenance, separate from COCO defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    confidence_threshold: float = Field(ge=0, le=1)
    nms_iou_threshold: float = Field(ge=0, le=1)
    class_agnostic_nms: bool
    max_predictions_per_image: int = Field(ge=1)


def _nms_parameter(config: str, name: str) -> re.Match[str]:
    pattern = (
        r'parameters\s*\{\s*key:\s*"'
        + re.escape(name)
        + r'"\s*value:\s*\{\s*string_value:\s*"(?P<value>[0-9.eE+\-]+)"\s*\}\s*\}'
    )
    matches = list(re.finditer(pattern, config))
    if len(matches) != 1:
        raise ValueError(f"NMS config requires exactly one generated {name} parameter")
    return matches[0]


class ServingProvenance(BaseModel):
    """Immutable serving snapshot, including the exact generated NMS configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    profile: Literal["25.03", "26.09"]
    precision: Literal["fp32", "fp16"]
    server_image_id: str = Field(pattern="^sha256:[a-f0-9]{64}$")
    corpus_sha256: dict[str, Sha256] = Field(min_length=1)
    artifact_sha256: dict[str, Sha256] = Field(min_length=1)
    nms_config_path: str = Field(pattern=r"^[^/]+_worker_nms/config\.pbtxt$")
    nms_config: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_snapshot(self) -> "ServingProvenance":
        """Bind the saved NMS text to the supplied serving artifact manifest."""
        digest = hashlib.sha256(self.nms_config.encode()).hexdigest()
        if self.artifact_sha256.get(self.nms_config_path) != digest:
            raise ValueError("NMS config text does not match its serving artifact SHA256")
        if not any(name.endswith((".onnx", ".onnx.data", ".plan", ".engine")) for name in self.artifact_sha256):
            raise ValueError("Serving provenance requires inference weight artifact hashes")
        self.nms_settings()
        return self

    def nms_settings(self) -> CocoInferenceSettings:
        """Read the actual generated settings instead of inferring them from defaults."""
        return CocoInferenceSettings(
            confidence_threshold=float(_nms_parameter(self.nms_config, "confidence_threshold")["value"]),
            nms_iou_threshold=float(_nms_parameter(self.nms_config, "iou_threshold")["value"]),
            class_agnostic_nms=True,
            max_predictions_per_image=int(_nms_parameter(self.nms_config, "max_detections")["value"]),
        )

    def nms_without_confidence(self) -> str:
        """Ignore only the numeric confidence value; retain every other byte."""
        match = _nms_parameter(self.nms_config, "confidence_threshold")
        return self.nms_config[: match.start("value")] + "<confidence>" + self.nms_config[match.end("value") :]


class PairedServingProvenance(BaseModel):
    """The operating and AP snapshots whose only permitted change is confidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    operating: ServingProvenance
    ap: ServingProvenance


def compare_serving_provenance(pair: PairedServingProvenance) -> list[str]:
    """Reject missing/drifting source identities before AP can establish acceptance."""
    pair = PairedServingProvenance.model_validate(pair.model_dump())
    operating, ap = pair.operating, pair.ap
    issues: list[str] = []
    if (operating.profile, operating.precision, operating.server_image_id) != (
        ap.profile,
        ap.precision,
        ap.server_image_id,
    ):
        issues.append("Operating/AP precision, profile or server image differs")
    if operating.corpus_sha256 != ap.corpus_sha256:
        issues.append("Operating/AP image bytes differ")
    if operating.nms_config_path != ap.nms_config_path:
        issues.append("Operating/AP NMS config path differs")
    normal_artifacts = {
        name: digest for name, digest in operating.artifact_sha256.items() if name != operating.nms_config_path
    }
    ap_artifacts = {name: digest for name, digest in ap.artifact_sha256.items() if name != ap.nms_config_path}
    if normal_artifacts != ap_artifacts:
        issues.append("Operating/AP model weights or non-NMS serving artifacts differ")
    if operating.nms_without_confidence() != ap.nms_without_confidence():
        issues.append("Operating/AP NMS config differs beyond confidence")
    if (operating.nms_settings().confidence_threshold, ap.nms_settings().confidence_threshold) != (0.25, 0.001):
        issues.append("Operating/AP confidence change must be exactly 0.25 to 0.001")
    return issues


class CocoEvaluationReport(BaseModel):
    """Standard bbox AP, with the exact population and metric parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    annotation_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    image_ids: list[int] = Field(min_length=1)
    image_names: dict[str, int] = Field(min_length=1)
    map_50_95: float = Field(ge=0, le=1)
    prediction_count: int = Field(ge=0)
    max_dets: tuple[int, int, int] = (1, 10, 100)
    iou_type: str = "bbox"
    inference: CocoInferenceSettings
    evaluation_sdk_version: str = Field(min_length=1)
    provenance: PairedServingProvenance | None = None

    @model_validator(mode="after")
    def validate_metric_evidence(self) -> "CocoEvaluationReport":
        """Reject AP summaries that cannot follow from their prediction population."""
        if self.prediction_count == 0 and self.map_50_95 != 0:
            raise ValueError("Positive AP is impossible with zero predictions")
        if self.prediction_count > len(self.image_ids) * self.inference.max_predictions_per_image:
            raise ValueError("Prediction count exceeds the configured population capacity")
        return self


class CocoAccuracyReport(BaseModel):
    """Absolute baseline-minus-candidate AP drop with inclusive acceptance."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    passed: bool
    issues: list[str]
    baseline: CocoEvaluationReport
    candidate: CocoEvaluationReport
    absolute_drop: float
    maximum_drop: float = 0.005


def _require_unique(values: Sequence[int | str], label: str) -> None:
    if duplicates := [value for value, count in Counter(values).items() if count > 1]:
        raise ValueError(f"Duplicate {label}: {duplicates}")


def _annotation_images(dataset: _Dataset) -> dict[str, int]:
    """Validate annotation identities and foreign keys before scoring."""
    category_ids = [category.id for category in dataset.categories]
    _require_unique(category_ids, "annotation categories")
    categories = {category.id: category.name for category in dataset.categories}
    expected_categories = dict(zip(COCO_CATEGORY_IDS, COCO_CATEGORY_NAMES, strict=True))
    if categories != expected_categories:
        raise ValueError("Annotation categories must match the official COCO80 sparse IDs")
    _require_unique([image.id for image in dataset.images], "annotation image IDs")
    _require_unique([image.file_name for image in dataset.images], "annotation image names")
    _require_unique([annotation.id for annotation in dataset.annotations], "annotation IDs")
    images = {image.file_name: image.id for image in dataset.images}
    known_ids = set(images.values())
    for annotation in dataset.annotations:
        if annotation.image_id not in known_ids or annotation.category_id not in category_ids:
            raise ValueError("Annotation references an unknown image or category")
        if min(annotation.bbox[2:]) <= 0:
            raise ValueError("Annotation bounding boxes must have positive width and height")
    return images


def prepare_coco_predictions(
    annotations: Path, predictions: list[ImageDetectionResult], *, expected_image_ids: Sequence[str]
) -> CocoPredictions:
    """Validate population and map COCO80 predictions before importing an SDK."""
    annotation_bytes = annotations.read_bytes()
    dataset = _Dataset.model_validate_json(annotation_bytes)
    images = _annotation_images(dataset)
    _require_unique(expected_image_ids, "expected image IDs")
    actual = [prediction.image_path for prediction in predictions]
    _require_unique(actual, "prediction image IDs")
    expected = set(expected_image_ids)
    if not expected or set(actual) != expected:
        raise ValueError("Predictions must exactly cover the nonempty expected image population")
    if expected - images.keys():
        raise ValueError("Expected image names are missing from the annotation population")
    rows: list[CocoDetection] = []
    for result in predictions:
        if len(result.detections) > 300:  # noqa: PLR2004 - explicit AP prediction contract.
            raise ValueError("COCO evaluation permits at most 300 predictions per image")
        for detection in result.detections:
            if not valid_detection(detection) or not 0 <= detection.confidence <= 1:
                raise ValueError("COCO prediction geometry and confidence must be finite and valid")
            if not 0 <= detection.class_id < len(COCO_CATEGORY_IDS):
                raise ValueError("COCO prediction class ID must be in contiguous COCO80 order")
            rows.append(
                CocoDetection(
                    image_id=images[result.image_path],
                    category_id=COCO_CATEGORY_IDS[detection.class_id],
                    bbox=(detection.x1, detection.y1, detection.x2 - detection.x1, detection.y2 - detection.y1),
                    score=detection.confidence,
                )
            )
    return CocoPredictions(
        annotation_sha256=hashlib.sha256(annotation_bytes).hexdigest(),
        image_ids=sorted(images[name] for name in expected),
        image_names={name: images[name] for name in sorted(expected)},
        detections=rows,
    )


def evaluate_coco(
    annotations: Path,
    predictions: list[ImageDetectionResult],
    *,
    expected_image_ids: Sequence[str],
    inference: CocoInferenceSettings,
    provenance: PairedServingProvenance | None = None,
) -> CocoEvaluationReport:
    """Run official bbox defaults; empty result sets retain the same image IDs."""
    prepared = prepare_coco_predictions(annotations, predictions, expected_image_ids=expected_image_ids)
    # pycocotools exposes dynamically populated datasets, params and NumPy stats.
    coco_type: Any = sdk("pycocotools.coco", "evaluation").COCO
    ground_truth: Any = coco_type(str(annotations))
    if prepared.detections:
        results: Any = ground_truth.loadRes([row.model_dump(mode="json") for row in prepared.detections])
    else:
        # COCO.loadRes([]) indexes its first result; create the equivalent empty
        # index explicitly so zero detections are evaluated instead of skipped.
        results = coco_type()
        results.dataset = {
            "images": ground_truth.dataset["images"],
            "categories": ground_truth.dataset["categories"],
            "annotations": [],
        }
        results.createIndex()
    evaluator: Any = sdk("pycocotools.cocoeval", "evaluation").COCOeval(ground_truth, results, "bbox")
    evaluator.params.imgIds = prepared.image_ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return CocoEvaluationReport(
        annotation_sha256=prepared.annotation_sha256,
        image_ids=prepared.image_ids,
        image_names=prepared.image_names,
        map_50_95=float(evaluator.stats[0]),
        inference=inference,
        provenance=provenance,
        evaluation_sdk_version=version("pycocotools"),
        prediction_count=len(prepared.detections),
        max_dets=(int(evaluator.params.maxDets[0]), int(evaluator.params.maxDets[1]), int(evaluator.params.maxDets[2])),
    )


def _coco_provenance_issues(baseline: CocoEvaluationReport, candidate: CocoEvaluationReport) -> list[str]:
    issues: list[str] = []
    for label, report in (("baseline", baseline), ("candidate", candidate)):
        if report.provenance is None:
            issues.append(f"{label} operating/AP serving provenance is missing")
        else:
            issues.extend(f"{label}: {issue}" for issue in compare_serving_provenance(report.provenance))
            if report.inference != report.provenance.ap.nms_settings():
                issues.append(f"{label} AP settings disagree with actual NMS config")
            if set(report.image_names) != set(report.provenance.ap.corpus_sha256):
                issues.append(f"{label} COCO and serving image populations differ")
    if baseline.provenance is not None and candidate.provenance is not None:
        first, second = baseline.provenance.ap, candidate.provenance.ap
        if (first.profile, first.server_image_id, first.corpus_sha256) != (
            second.profile,
            second.server_image_id,
            second.corpus_sha256,
        ):
            issues.append("Baseline/candidate AP profile, server image or corpus differs")
        if (first.precision, second.precision) != ("fp32", "fp16"):
            issues.append("COCO accuracy requires FP32 baseline and FP16 candidate")
    return issues


def compare_coco_accuracy(baseline: CocoEvaluationReport, candidate: CocoEvaluationReport) -> CocoAccuracyReport:
    """Accept an absolute AP loss of at most .005 on identical evidence."""
    baseline = CocoEvaluationReport.model_validate(baseline.model_dump())
    candidate = CocoEvaluationReport.model_validate(candidate.model_dump())
    issues: list[str] = []
    if baseline.annotation_sha256 != candidate.annotation_sha256:
        issues.append("COCO annotation identity differs")
    if (
        baseline.image_ids != candidate.image_ids
        or len(set(baseline.image_ids)) != len(baseline.image_ids)
        or baseline.image_names != candidate.image_names
        or sorted(baseline.image_names.values()) != baseline.image_ids
    ):
        issues.append("COCO evaluation population differs or contains duplicate image IDs")
    parameters = {"max_dets", "iou_type", "inference", "evaluation_sdk_version"}
    if baseline.model_dump(include=parameters) != candidate.model_dump(include=parameters):
        issues.append("COCO evaluation parameters differ")
    approved = CocoInferenceSettings(
        confidence_threshold=0.001,
        nms_iou_threshold=0.45,
        class_agnostic_nms=True,
        max_predictions_per_image=300,
    )
    if baseline.inference != approved or baseline.max_dets != (1, 10, 100) or baseline.iou_type != "bbox":
        issues.append("COCO evaluation requires the approved AP inference settings and official bbox defaults")
    issues.extend(_coco_provenance_issues(baseline, candidate))
    drop = baseline.map_50_95 - candidate.map_50_95
    if drop > 0.005 and not math.isclose(drop, 0.005, rel_tol=1e-12):  # noqa: PLR2004 - approved absolute AP boundary.
        issues.append("Absolute COCO bbox mAP drop exceeds 0.005")
    return CocoAccuracyReport(
        passed=not issues, issues=issues, baseline=baseline, candidate=candidate, absolute_drop=drop
    )

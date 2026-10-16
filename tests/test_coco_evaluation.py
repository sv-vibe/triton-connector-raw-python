"""COCO bbox evaluation population, conversion and accuracy gates."""

import json
import math
from pathlib import Path
from typing import Literal

import pytest
from triton_deploy_tools.benchmarks.coco import (
    COCO_CATEGORY_IDS,
    COCO_CATEGORY_NAMES,
    CocoEvaluationReport,
    CocoInferenceSettings,
    compare_coco_accuracy,
    evaluate_coco,
    prepare_coco_predictions,
)
from triton_deploy_tools.models.detection import Detection, ImageDetectionResult

from tests.evaluation_helpers import serving_pair

AP_SETTINGS = CocoInferenceSettings(
    confidence_threshold=0.001, nms_iou_threshold=0.45, class_agnostic_nms=True, max_predictions_per_image=300
)


def _annotations(tmp_path: Path) -> Path:
    path = tmp_path / "instances.json"
    path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "one.jpg", "width": 100, "height": 100},
                    {"id": 2, "file_name": "empty.jpg", "width": 100, "height": 100},
                ],
                "categories": [
                    {"id": category, "name": name}
                    for category, name in zip(COCO_CATEGORY_IDS, COCO_CATEGORY_NAMES, strict=True)
                ],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 13, "bbox": [0, 0, 10, 10], "area": 100, "iscrowd": 0}
                ],
            }
        )
    )
    return path


def _predictions(*, empty: bool = False, class_id: int = 11, confidence: float = 0.9) -> list[ImageDetectionResult]:
    detections = [] if empty else [Detection(x1=0, y1=0, x2=10, y2=10, confidence=confidence, class_id=class_id)]
    return [
        ImageDetectionResult(image_path="one.jpg", model_name="fixture", detections=detections),
        ImageDetectionResult(image_path="empty.jpg", model_name="fixture", detections=[]),
    ]


def test_sparse_coco_category_mapping_and_empty_images_are_preserved(tmp_path: Path) -> None:
    prepared = prepare_coco_predictions(
        _annotations(tmp_path), _predictions(), expected_image_ids=["one.jpg", "empty.jpg"]
    )
    assert prepared.image_ids == [1, 2]
    assert prepared.detections[0].category_id == 13
    assert prepared.detections[0].bbox == (0, 0, 10, 10)
    assert COCO_CATEGORY_IDS[-1] == 90
    assert len(COCO_CATEGORY_IDS) == 80


@pytest.mark.parametrize("malformation", ["missing", "duplicate", "unknown", "class", "nonfinite", "geometry", "score"])
def test_malformed_prediction_evidence_fails_closed(tmp_path: Path, malformation: str) -> None:
    predictions = _predictions()
    if malformation == "missing":
        predictions.pop()
    elif malformation == "duplicate":
        predictions.append(predictions[0])
    elif malformation == "unknown":
        predictions[0] = predictions[0].model_copy(update={"image_path": "other.jpg"})
    else:
        values = {
            "class": {"class_id": 80},
            "nonfinite": {"x2": math.inf},
            "geometry": {"x2": -1},
            "score": {"confidence": 1.01},
        }[malformation]
        predictions[0] = predictions[0].model_copy(
            update={"detections": [predictions[0].detections[0].model_copy(update=values)]}
        )
    with pytest.raises(ValueError, match=r"prediction|Predictions|Duplicate"):
        prepare_coco_predictions(_annotations(tmp_path), predictions, expected_image_ids=["one.jpg", "empty.jpg"])


def test_official_coco_evaluator_uses_all_images_and_handles_zero_detections(tmp_path: Path) -> None:
    annotation_path = _annotations(tmp_path)
    report = evaluate_coco(
        annotation_path, _predictions(), expected_image_ids=["one.jpg", "empty.jpg"], inference=AP_SETTINGS
    )
    assert report.map_50_95 == pytest.approx(1)
    assert report.max_dets == (1, 10, 100)
    empty = evaluate_coco(
        annotation_path, _predictions(empty=True), expected_image_ids=["one.jpg", "empty.jpg"], inference=AP_SETTINGS
    )
    assert empty.map_50_95 == 0
    assert empty.image_ids == report.image_ids


def _metric(score: float, *, precision: Literal["fp32", "fp16"] = "fp32") -> CocoEvaluationReport:
    return CocoEvaluationReport(
        annotation_sha256="a" * 64,
        image_ids=[1, 2],
        image_names={"one.jpg": 1, "empty.jpg": 2},
        map_50_95=score,
        prediction_count=1,
        inference=AP_SETTINGS,
        evaluation_sdk_version="fixture",
        provenance=serving_pair(precision, corpus={"one.jpg": "a" * 64, "empty.jpg": "b" * 64}),
    )


@pytest.mark.parametrize(("candidate", "passed"), [(0.395, True), (0.394999, False), (0.41, True)])
def test_absolute_map_drop_inclusive_boundary(candidate: float, *, passed: bool) -> None:
    report = compare_coco_accuracy(_metric(0.4), _metric(candidate, precision="fp16"))
    assert report.passed is passed


def test_accuracy_comparison_rejects_population_and_annotation_mismatch() -> None:
    report = compare_coco_accuracy(_metric(0.4), _metric(0.4).model_copy(update={"image_ids": [1]}))
    assert not report.passed
    assert any("population" in issue for issue in report.issues)
    report = compare_coco_accuracy(_metric(0.4), _metric(0.4).model_copy(update={"annotation_sha256": "b" * 64}))
    assert not report.passed


def test_mapping_rejects_annotation_category_schema_drift(tmp_path: Path) -> None:
    path = _annotations(tmp_path)
    data = json.loads(path.read_text())
    data["categories"][-1]["id"] = 89
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="categor"):
        prepare_coco_predictions(path, _predictions(), expected_image_ids=["one.jpg", "empty.jpg"])


def test_mapping_rejects_swapped_category_names(tmp_path: Path) -> None:
    path = _annotations(tmp_path)
    data = json.loads(path.read_text())
    data["categories"][0]["name"], data["categories"][1]["name"] = (
        data["categories"][1]["name"],
        data["categories"][0]["name"],
    )
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="categor"):
        prepare_coco_predictions(path, _predictions(), expected_image_ids=["one.jpg", "empty.jpg"])


def test_accuracy_comparison_rejects_unapproved_inference_settings() -> None:
    metric = _metric(0.4).model_copy(
        update={"inference": AP_SETTINGS.model_copy(update={"confidence_threshold": 0.25})}
    )
    assert not compare_coco_accuracy(metric, metric).passed


def test_accuracy_comparison_rejects_inconsistent_image_name_mapping() -> None:
    metric = _metric(0.4)
    changed = metric.model_copy(update={"image_names": {"unrelated.jpg": 1, "empty.jpg": 2}})
    assert not compare_coco_accuracy(metric, changed).passed


def test_accuracy_comparison_rejects_nonfinite_model_copy() -> None:
    with pytest.raises(ValueError, match="finite"):
        compare_coco_accuracy(_metric(0.4), _metric(0.4).model_copy(update={"map_50_95": math.nan}))


def test_positive_ap_with_zero_predictions_is_not_valid_evidence() -> None:
    metric = _metric(0.4).model_copy(update={"prediction_count": 0})
    with pytest.raises(ValueError, match="zero predictions"):
        compare_coco_accuracy(metric, metric)


def test_missing_ap_provenance_cannot_establish_accuracy_acceptance() -> None:
    baseline = _metric(0.4).model_copy(update={"provenance": None})
    candidate = _metric(0.4, precision="fp16").model_copy(update={"provenance": None})
    assert not compare_coco_accuracy(baseline, candidate).passed

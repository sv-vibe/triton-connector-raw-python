"""Acceptance gates for baseline-relative detection fidelity."""

import math

import pytest
from triton_deploy_tools.benchmarks.parity import ParityThresholds, compare_detection_parity
from triton_deploy_tools.models.detection import Detection, ImageDetectionResult


def _detection(*, confidence: float = 0.8, class_id: int = 0, x2: float = 100.0) -> Detection:
    return Detection(x1=0.0, y1=0.0, x2=x2, y2=100.0, confidence=confidence, class_id=class_id)


def _image(*detections: Detection, name: str = "image.jpg") -> ImageDetectionResult:
    return ImageDetectionResult(image_path=name, model_name="reference", detections=list(detections))


def test_reordered_same_class_detections_match_one_to_one() -> None:
    first, second = _detection(), _detection(class_id=1)
    report = compare_detection_parity(
        [_image(first, second)], [_image(second, first)], expected_image_ids=["image.jpg"]
    )
    assert report.passed
    assert report.precision == report.recall == 1.0
    assert report.per_image[0].matched_count == 2


def test_identical_box_with_different_class_never_matches() -> None:
    report = compare_detection_parity(
        [_image(_detection())], [_image(_detection(class_id=1))], expected_image_ids=["image.jpg"]
    )
    assert not report.passed
    assert report.per_image[0].unmatched_baseline_indices == [0]
    assert report.per_image[0].unmatched_candidate_indices == [0]


def test_missing_empty_image_fails_corpus_coverage() -> None:
    report = compare_detection_parity([_image()], [], expected_image_ids=["image.jpg"])
    assert not report.passed
    assert any("candidate missing image IDs" in issue for issue in report.issues)


@pytest.mark.parametrize("side", ["baseline", "candidate", "expected"])
def test_duplicate_ids_fail_instead_of_silently_overwriting(side: str) -> None:
    results = [_image()]
    report = compare_detection_parity(
        results * (2 if side == "baseline" else 1),
        results * (2 if side == "candidate" else 1),
        expected_image_ids=["image.jpg"] * (2 if side == "expected" else 1),
    )
    assert not report.passed
    assert any("duplicate" in issue for issue in report.issues)


def test_confidence_drift_and_failed_images_fail_closed() -> None:
    report = compare_detection_parity(
        [_image(_detection())],
        [_image(_detection(confidence=0.83))],
        expected_image_ids=["image.jpg"],
        failed_image_ids=["image.jpg"],
    )
    assert not report.passed
    assert report.max_confidence_difference == pytest.approx(0.03)
    assert len(report.issues) == 2


def test_inclusive_threshold_boundaries_and_custom_thresholds() -> None:
    baseline = [_image(_detection(confidence=0.5))]
    candidate = [_image(_detection(confidence=0.52, x2=95.0))]
    report = compare_detection_parity(baseline, candidate, expected_image_ids=["image.jpg"])
    assert report.passed
    strict = compare_detection_parity(
        baseline, candidate, expected_image_ids=["image.jpg"], thresholds=ParityThresholds(min_iou=0.96)
    )
    assert not strict.passed


def test_precision_and_recall_boundary_accepts_one_unmatched_detection_in_a_hundred() -> None:
    matching = [_detection(class_id=index) for index in range(99)]
    report = compare_detection_parity(
        [_image(*matching, _detection(class_id=100))],
        [_image(*matching, _detection(class_id=101))],
        expected_image_ids=["image.jpg"],
    )
    assert report.passed
    assert report.precision == report.recall == 0.99
    assert report.per_image[0].unmatched_baseline_indices == [99]
    assert report.per_image[0].unmatched_candidate_indices == [99]


@pytest.mark.parametrize("coordinate", [math.inf, -math.inf, math.nan])
def test_nonfinite_coordinates_fail(coordinate: float) -> None:
    report = compare_detection_parity(
        [_image(_detection())], [_image(_detection(x2=coordinate))], expected_image_ids=["image.jpg"]
    )
    assert not report.passed
    assert any("invalid detection" in issue for issue in report.issues)


def test_empty_corpus_is_not_evidence() -> None:
    report = compare_detection_parity([], [], expected_image_ids=[])
    assert not report.passed


def test_successfully_empty_predictions_pass_when_corpus_is_complete() -> None:
    report = compare_detection_parity([_image()], [_image()], expected_image_ids=["image.jpg"])
    assert report.passed


def test_extra_image_fails_even_when_empty() -> None:
    report = compare_detection_parity(
        [_image()], [_image(), _image(name="extra.jpg")], expected_image_ids=["image.jpg"]
    )
    assert not report.passed
    assert any("unexpected image IDs" in issue for issue in report.issues)


@pytest.mark.parametrize(
    "detection",
    [
        _detection(confidence=math.inf),
        _detection(x2=0.0),
        _detection().model_copy(update={"all_class_scores": (math.nan,)}),
    ],
)
def test_invalid_numerical_detection_evidence_is_rejected(detection: Detection) -> None:
    report = compare_detection_parity([_image(_detection())], [_image(detection)], expected_image_ids=["image.jpg"])
    assert not report.passed
    assert any("invalid detection" in issue for issue in report.issues)


def test_equal_iou_tie_is_stable_and_one_to_one() -> None:
    report = compare_detection_parity(
        [_image(_detection(confidence=0.5), _detection(confidence=0.8))],
        [_image(_detection(confidence=0.5))],
        expected_image_ids=["image.jpg"],
    )
    assert not report.passed
    assert report.per_image[0].unmatched_baseline_indices == [1]
    assert report.max_confidence_difference == 0


def test_report_retains_effective_thresholds_and_matched_geometry() -> None:
    limits = ParityThresholds(max_confidence_difference=0.03)
    report = compare_detection_parity(
        [_image(_detection(confidence=0.5))],
        [_image(_detection(confidence=0.52, x2=95))],
        expected_image_ids=["image.jpg"],
        thresholds=limits,
    )
    assert report.thresholds == limits
    match = report.per_image[0].matches[0]
    assert (match.baseline_index, match.candidate_index) == (0, 0)
    assert match.iou == 0.95
    assert match.confidence_difference == pytest.approx(0.02)
    assert match.coordinate_difference == (0, 0, -5, 0)

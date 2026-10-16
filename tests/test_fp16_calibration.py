"""Frozen six-run calibration and complete held-out evidence gates."""

import math

import pytest
from pydantic import ValidationError
from triton_deploy_tools.benchmarks.calibration import (
    CalibrationRun,
    FrozenCalibration,
    HeldoutValidation,
    accept_fp16_profiles,
    freeze_calibration,
)
from triton_deploy_tools.benchmarks.coco import CocoEvaluationReport, CocoInferenceSettings, compare_coco_accuracy
from triton_deploy_tools.benchmarks.parity import ParityThresholds, compare_detection_parity
from triton_deploy_tools.models.detection import Detection, ImageDetectionResult

from tests.evaluation_helpers import serving_pair


def _runs() -> list[CalibrationRun]:
    results = [
        ImageDetectionResult(
            image_path="0001.jpg",
            model_name="baseline",
            detections=[Detection(x1=0, y1=0, x2=10, y2=10, confidence=0.5, class_id=0)],
        )
    ]
    runs: list[CalibrationRun] = []
    for profile in ("25.03", "26.09"):
        for repetition in range(1, 4):
            candidate = [
                results[0].model_copy(
                    update={
                        "detections": [
                            results[0].detections[0].model_copy(update={"confidence": 0.5 + 0.01 * repetition})
                        ]
                    }
                )
            ]
            report = compare_detection_parity(results, candidate, expected_image_ids=["0001.jpg"])
            runs.append(
                CalibrationRun(
                    profile=profile,
                    repetition=repetition,
                    checkpoint_sha256="a" * 64,
                    corpus_sha256={"0001.jpg": "b" * 64},
                    baseline_artifact_sha256={"model.onnx": "c" * 64},
                    candidate_artifact_sha256={"model.onnx": "d" * 64},
                    parity=report,
                )
            )
    return runs


def test_freeze_uses_six_run_extrema_and_preserves_matching_iou() -> None:
    frozen = freeze_calibration(_runs(), heldout_image_ids=["0002.jpg"], calibration_size=1)
    assert frozen.thresholds.min_precision == frozen.thresholds.min_recall == 1
    assert frozen.thresholds.max_confidence_difference == pytest.approx(0.03)
    assert frozen.thresholds.min_iou == 0.95
    assert len(frozen.runs) == 6


@pytest.mark.parametrize(
    "malformation",
    [
        "missing",
        "duplicate",
        "overlap",
        "population",
        "checkpoint",
        "nonfinite",
        "incomplete",
        "wrong_iou",
        "fabricated_precision",
        "fabricated_confidence",
        "artifact",
    ],
)
def test_freeze_rejects_incomplete_or_inconsistent_calibration(malformation: str) -> None:
    runs = _runs()
    heldout = ["0002.jpg"]
    if malformation == "missing":
        runs.pop()
    elif malformation == "duplicate":
        runs[-1] = runs[0]
    elif malformation == "overlap":
        heldout = ["0001.jpg"]
    elif malformation == "population":
        runs[-1] = runs[-1].model_copy(update={"corpus_sha256": {"other.jpg": "b" * 64}})
    elif malformation == "checkpoint":
        runs[-1] = runs[-1].model_copy(update={"checkpoint_sha256": "e" * 64})
    elif malformation == "artifact":
        runs[-1] = runs[-1].model_copy(update={"candidate_artifact_sha256": {}})
    else:
        changes = {
            "nonfinite": {"precision": math.nan},
            "incomplete": {"issues": ["candidate missing image IDs: ['0001.jpg']"]},
            "wrong_iou": {"thresholds": ParityThresholds(min_iou=0.9)},
            "fabricated_precision": {"precision": 0.5},
            "fabricated_confidence": {"max_confidence_difference": 0.0},
        }[malformation]
        runs[-1] = runs[-1].model_copy(update={"parity": runs[-1].parity.model_copy(update=changes)})
    with pytest.raises((ValueError, ValidationError), match=r"."):
        freeze_calibration(runs, heldout_image_ids=heldout, calibration_size=1)


def test_freeze_rejects_different_inference_weights_across_profiles() -> None:
    runs = _runs()
    for index in range(3, 6):
        runs[index] = runs[index].model_copy(update={"candidate_artifact_sha256": {"model.onnx": "e" * 64}})
    with pytest.raises(ValueError, match="weight"):
        freeze_calibration(runs, heldout_image_ids=["0002.jpg"], calibration_size=1)


def _heldout_evidence() -> tuple[FrozenCalibration, list[HeldoutValidation]]:
    runs = [
        run.model_copy(
            update={
                "baseline_artifact_sha256": serving_pair("fp32").operating.artifact_sha256,
                "candidate_artifact_sha256": serving_pair("fp16").operating.artifact_sha256,
            }
        )
        for run in _runs()
    ]
    frozen = freeze_calibration(runs, heldout_image_ids=["0002.jpg"], calibration_size=1)
    heldout = ImageDetectionResult(image_path="0002.jpg", model_name="fixture", detections=[])
    parity = compare_detection_parity(
        [heldout], [heldout], expected_image_ids=["0002.jpg"], thresholds=frozen.thresholds
    )
    validations: list[HeldoutValidation] = []
    for profile in ("25.03", "26.09"):
        baseline_pair = serving_pair("fp32", profile=profile, corpus={"0002.jpg": "f" * 64})
        candidate_pair = serving_pair("fp16", profile=profile, corpus={"0002.jpg": "f" * 64})
        metric = CocoEvaluationReport(
            annotation_sha256="e" * 64,
            image_ids=[2],
            image_names={"0002.jpg": 2},
            map_50_95=0.4,
            prediction_count=1,
            inference=CocoInferenceSettings(
                confidence_threshold=0.001,
                nms_iou_threshold=0.45,
                class_agnostic_nms=True,
                max_predictions_per_image=300,
            ),
            evaluation_sdk_version="fixture",
            provenance=baseline_pair,
        )
        accuracy = compare_coco_accuracy(
            metric, metric.model_copy(update={"map_50_95": 0.395, "provenance": candidate_pair})
        )
        validations.append(
            HeldoutValidation(
                profile=profile,
                checkpoint_sha256="a" * 64,
                corpus_sha256={"0002.jpg": "f" * 64},
                baseline_artifact_sha256=baseline_pair.operating.artifact_sha256,
                candidate_artifact_sha256=candidate_pair.operating.artifact_sha256,
                parity=parity,
                accuracy=accuracy,
            )
        )
    return frozen, validations


def test_heldout_acceptance_requires_both_profiles_and_frozen_settings() -> None:
    frozen, validations = _heldout_evidence()
    parity = validations[1].parity
    accepted = accept_fp16_profiles(frozen, validations, calibration_size=1, heldout_size=1)
    assert accepted.passed
    assert accepted.accepted_profiles == ["25.03", "26.09"]
    missing = accept_fp16_profiles(frozen, validations[:1], calibration_size=1, heldout_size=1)
    assert not missing.passed
    assert missing.accepted_profiles == ["25.03"]
    validations[1] = validations[1].model_copy(
        update={"parity": parity.model_copy(update={"thresholds": ParityThresholds()})}
    )
    changed = accept_fp16_profiles(frozen, validations, calibration_size=1, heldout_size=1)
    assert not changed.passed
    assert changed.accepted_profiles == ["25.03"]


def test_freeze_rejects_fabricated_threshold_success_status() -> None:
    runs = _runs()
    runs[-1] = runs[-1].model_copy(update={"parity": runs[-1].parity.model_copy(update={"issues": [], "passed": True})})
    with pytest.raises(ValueError, match="decision"):
        freeze_calibration(runs, heldout_image_ids=["0002.jpg"], calibration_size=1)


def test_freeze_requires_original_first_lexical_population() -> None:
    with pytest.raises(ValueError, match="lexical"):
        freeze_calibration(_runs(), heldout_image_ids=["0000.jpg"], calibration_size=1)


def test_freeze_takes_precision_and_recall_minima_from_different_runs() -> None:
    runs = _runs()
    first = Detection(x1=0, y1=0, x2=10, y2=10, confidence=0.5, class_id=0)
    second = first.model_copy(update={"class_id": 1})
    baseline = ImageDetectionResult(image_path="0001.jpg", model_name="fixture", detections=[first])
    extra = baseline.model_copy(update={"detections": [first, second]})
    low_precision = compare_detection_parity([baseline], [extra], expected_image_ids=["0001.jpg"])
    low_recall = compare_detection_parity([extra], [baseline], expected_image_ids=["0001.jpg"])
    runs[0] = runs[0].model_copy(update={"parity": low_precision})
    runs[-1] = runs[-1].model_copy(update={"parity": low_recall})
    frozen = freeze_calibration(runs, heldout_image_ids=["0002.jpg"], calibration_size=1)
    assert frozen.thresholds.min_precision == frozen.thresholds.min_recall == 0.5
    assert frozen.thresholds.max_confidence_difference == pytest.approx(0.03)


@pytest.mark.parametrize("drift", ["weights", "server", "corpus", "missing", "outer_corpus"])
def test_imported_heldout_acceptance_requires_bound_ap_provenance(drift: str) -> None:
    frozen, validations = _heldout_evidence()
    evidence = validations[1]
    metric = evidence.accuracy.candidate
    assert metric.provenance is not None
    pair = metric.provenance
    if drift == "weights":
        changed = pair.ap.model_copy(update={"artifact_sha256": {**pair.ap.artifact_sha256, "model.onnx": "e" * 64}})
    elif drift == "server":
        changed = pair.ap.model_copy(update={"server_image_id": "sha256:" + "a" * 64})
    else:
        changed = pair.ap.model_copy(update={"corpus_sha256": {"0002.jpg": "a" * 64}})
    metric = metric.model_copy(
        update={"provenance": None if drift == "missing" else pair.model_copy(update={"ap": changed})}
    )
    if drift == "outer_corpus":
        validations = [value.model_copy(update={"corpus_sha256": {"0002.jpg": "a" * 64}}) for value in validations]
    else:
        validations[1] = evidence.model_copy(
            update={"accuracy": evidence.accuracy.model_copy(update={"candidate": metric})}
        )
    report = accept_fp16_profiles(frozen, validations, calibration_size=1, heldout_size=1)
    assert not report.passed
    assert "26.09" not in report.accepted_profiles


def test_identically_malformed_heldout_hashes_are_rejected_before_acceptance() -> None:
    frozen, validations = _heldout_evidence()
    validations = [
        value.model_copy(update={"corpus_sha256": {"0002.jpg": "THIS IS NOT A HASH"}}) for value in validations
    ]
    with pytest.raises(ValueError, match="pattern"):
        accept_fp16_profiles(frozen, validations, calibration_size=1, heldout_size=1)

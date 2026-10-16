"""Freeze precision-specific limits from complete, disjoint calibration evidence."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from triton_deploy_tools.benchmarks.coco import CocoAccuracyReport, Sha256, compare_coco_accuracy
from triton_deploy_tools.benchmarks.parity import DetectionParityReport, ImageParityResult, ParityThresholds

_SHA256 = "^[a-f0-9]{64}$"
_THRESHOLD_ISSUES = frozenset(
    {
        "relative precision below threshold",
        "relative recall below threshold",
        "matched confidence difference exceeds threshold",
    }
)


class CalibrationRun(BaseModel):
    """One complete FP32-to-FP16 comparison on the fixed calibration corpus."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    profile: Literal["25.03", "26.09"]
    repetition: int = Field(ge=1, le=3)
    checkpoint_sha256: str = Field(pattern=_SHA256)
    corpus_sha256: dict[str, Sha256] = Field(min_length=1)
    baseline_artifact_sha256: dict[str, Sha256] = Field(min_length=1)
    candidate_artifact_sha256: dict[str, Sha256] = Field(min_length=1)
    parity: DetectionParityReport


class FrozenCalibration(BaseModel):
    """Auditable limits; no held-out observations participate in their choice."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    thresholds: ParityThresholds
    checkpoint_sha256: str
    calibration_image_ids: list[str]
    heldout_image_ids: list[str]
    runs: list[CalibrationRun]


def _check_image_evidence(image: ImageParityResult) -> tuple[list[int], list[int], float]:
    """Validate one-to-one match indices and per-image diagnostics."""
    if image.matched_count != len(image.matches):
        raise ValueError("Missing matched-pair calibration evidence")
    baseline_indices = [match.baseline_index for match in image.matches] + image.unmatched_baseline_indices
    candidate_indices = [match.candidate_index for match in image.matches] + image.unmatched_candidate_indices
    if sorted(baseline_indices) != list(range(len(baseline_indices))):
        raise ValueError("Invalid baseline matching indices")
    if sorted(candidate_indices) != list(range(len(candidate_indices))):
        raise ValueError("Invalid candidate matching indices")
    if any(
        match.iou < 0.95  # noqa: PLR2004 - fixed matching policy.
        for match in image.matches
    ):
        raise ValueError("Matched-pair IoU falls below the matching policy")
    image_confidence = max((match.confidence_difference for match in image.matches), default=0.0)
    if not math.isclose(image.max_confidence_difference, image_confidence, abs_tol=1e-15):
        raise ValueError("Image confidence summary disagrees with matched pairs")
    return baseline_indices, candidate_indices, image_confidence


def _check_parity_decision(report: DetectionParityReport) -> None:
    expected_issues: set[str] = set()
    if report.precision < report.thresholds.min_precision:
        expected_issues.add("relative precision below threshold")
    if report.recall < report.thresholds.min_recall:
        expected_issues.add("relative recall below threshold")
    difference, limit = report.max_confidence_difference, report.thresholds.max_confidence_difference
    if difference > limit and not math.isclose(difference, limit, rel_tol=1e-12, abs_tol=0):
        expected_issues.add("matched confidence difference exceeds threshold")
    if set(report.issues) != expected_issues or report.passed != (not expected_issues):
        raise ValueError("Parity decision disagrees with observed values and effective thresholds")


def _check_parity_evidence(report: DetectionParityReport, expected: set[str]) -> None:
    """Reject numerical summaries that disagree with complete matched-pair evidence."""
    ids = [image.image_id for image in report.per_image]
    if set(ids) != expected or len(ids) != len(expected):
        raise ValueError("Incomplete or duplicate parity image population")
    if set(report.issues) - _THRESHOLD_ISSUES:
        raise ValueError("Calibration contains failed or malformed inference evidence")
    if report.thresholds.min_iou != 0.95:  # noqa: PLR2004 - fixed matching policy.
        raise ValueError("Calibration requires matching IoU 0.95")
    _check_parity_decision(report)
    matched, baseline_count, candidate_count = 0, 0, 0
    confidence = 0.0
    for image in report.per_image:
        baseline_indices, candidate_indices, image_confidence = _check_image_evidence(image)
        matched += image.matched_count
        baseline_count += len(baseline_indices)
        candidate_count += len(candidate_indices)
        confidence = max(confidence, image_confidence)
    precision = matched / candidate_count if candidate_count else 1.0
    recall = matched / baseline_count if baseline_count else 1.0
    if any(not math.isfinite(value) for value in (report.precision, report.recall, report.max_confidence_difference)):
        raise ValueError("Nonfinite calibration summary")
    if not math.isclose(precision, report.precision) or not math.isclose(recall, report.recall):
        raise ValueError("Calibration precision/recall summary disagrees with matched pairs")
    if not math.isclose(confidence, report.max_confidence_difference, abs_tol=1e-15):
        raise ValueError("Calibration confidence summary disagrees with matched pairs")


def _weight_hashes(artifacts: dict[str, str]) -> dict[str, str]:
    weights = {
        name: digest for name, digest in artifacts.items() if name.endswith((".onnx", ".onnx.data", ".plan", ".engine"))
    }
    if not weights:
        raise ValueError("Calibration requires inference weight artifact hashes")
    return weights


def _check_run_identity(
    run: CalibrationRun, first: CalibrationRun, previous: CalibrationRun, calibration_ids: set[str]
) -> None:
    """Check source identities and repeated serving artifact stability."""
    if run.corpus_sha256 != first.corpus_sha256 or run.checkpoint_sha256 != first.checkpoint_sha256:
        raise ValueError("Calibration corpus or checkpoint identity differs across repetitions")
    for hashes in (run.corpus_sha256, run.baseline_artifact_sha256, run.candidate_artifact_sha256):
        if any(re.fullmatch(_SHA256, value) is None for value in hashes.values()):
            raise ValueError("Calibration evidence requires SHA256 artifact and image identities")
    for artifacts, original in (
        (run.baseline_artifact_sha256, first.baseline_artifact_sha256),
        (run.candidate_artifact_sha256, first.candidate_artifact_sha256),
    ):
        if _weight_hashes(artifacts) != _weight_hashes(original):
            raise ValueError("Inference weight identities differ across profile calibration runs")
    _check_parity_evidence(run.parity, calibration_ids)
    if (run.baseline_artifact_sha256, run.candidate_artifact_sha256) != (
        previous.baseline_artifact_sha256,
        previous.candidate_artifact_sha256,
    ):
        raise ValueError("Calibration artifacts differ within a profile")


def freeze_calibration(
    runs: Sequence[CalibrationRun], *, heldout_image_ids: Sequence[str], calibration_size: int = 500
) -> FrozenCalibration:
    """Require three repetitions per profile and freeze the worst observed extrema.

    The caller supplies the original first 500 lexical image identities in each
    run and the untouched held-out identities. Smaller sizes are explicit test
    fixtures only; they cannot establish the project acceptance population.
    """
    validated = [CalibrationRun.model_validate(run.model_dump()) for run in runs]
    expected_runs = {(profile, repetition) for profile in ("25.03", "26.09") for repetition in range(1, 4)}
    counts = Counter((run.profile, run.repetition) for run in validated)
    if set(counts) != expected_runs or any(count != 1 for count in counts.values()):
        raise ValueError("Calibration requires exactly three repetitions of both profiles")
    first = validated[0]
    calibration_ids = set(first.corpus_sha256)
    if len(calibration_ids) != calibration_size or calibration_size <= 0:
        raise ValueError("Calibration population has an unexpected size")
    heldout = set(heldout_image_ids)
    if not heldout or len(heldout) != len(heldout_image_ids) or calibration_ids & heldout:
        raise ValueError("Held-out image population must be nonempty, unique and disjoint from calibration")
    if sorted(calibration_ids | heldout)[:calibration_size] != sorted(calibration_ids):
        raise ValueError("Calibration must use the original first lexical image population")
    for run in validated:
        previous = next(item for item in validated if item.profile == run.profile)
        _check_run_identity(run, first, previous, calibration_ids)
    return FrozenCalibration(
        thresholds=ParityThresholds(
            min_precision=min(run.parity.precision for run in validated),
            min_recall=min(run.parity.recall for run in validated),
            min_iou=0.95,
            max_confidence_difference=max(run.parity.max_confidence_difference for run in validated),
        ),
        checkpoint_sha256=first.checkpoint_sha256,
        calibration_image_ids=sorted(calibration_ids),
        heldout_image_ids=sorted(heldout),
        runs=validated,
    )


class HeldoutValidation(BaseModel):
    """One untouched held-out comparison using the already frozen limits."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    profile: Literal["25.03", "26.09"]
    checkpoint_sha256: str = Field(pattern=_SHA256)
    corpus_sha256: dict[str, Sha256] = Field(min_length=1)
    baseline_artifact_sha256: dict[str, Sha256] = Field(min_length=1)
    candidate_artifact_sha256: dict[str, Sha256] = Field(min_length=1)
    parity: DetectionParityReport
    accuracy: CocoAccuracyReport


class FP16AcceptanceReport(BaseModel):
    """Only profiles with complete held-out parity and accuracy are accepted."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    accepted_profiles: list[str]
    issues_by_profile: dict[str, list[str]]


def _heldout_provenance_issues(evidence: HeldoutValidation) -> list[str]:
    issues: list[str] = []
    for precision, metric, artifacts in (
        ("fp32", evidence.accuracy.baseline, evidence.baseline_artifact_sha256),
        ("fp16", evidence.accuracy.candidate, evidence.candidate_artifact_sha256),
    ):
        if metric.provenance is None:
            issues.append(f"{precision} operating/AP serving provenance is missing")
            continue
        operating = metric.provenance.operating
        if (operating.profile, operating.precision, operating.artifact_sha256, operating.corpus_sha256) != (
            evidence.profile,
            precision,
            artifacts,
            evidence.corpus_sha256,
        ):
            issues.append(f"{precision} AP provenance does not bind the held-out operating evidence")
    return issues


def _heldout_issues(frozen: FrozenCalibration, evidence: HeldoutValidation) -> list[str]:
    issues: list[str] = []
    if evidence.checkpoint_sha256 != frozen.checkpoint_sha256:
        issues.append("Held-out checkpoint differs from calibration")
    if set(evidence.corpus_sha256) != set(frozen.heldout_image_ids):
        issues.append("Held-out corpus differs from the frozen population")
    if evidence.parity.thresholds != frozen.thresholds:
        issues.append("Held-out parity thresholds differ from frozen calibration")
    try:
        _check_parity_evidence(evidence.parity, set(frozen.heldout_image_ids))
    except ValueError as error:
        issues.append(str(error))
    if not evidence.parity.passed or evidence.parity.issues:
        issues.append("Held-out parity failed")
    calibrated = next(run for run in frozen.runs if run.profile == evidence.profile)
    if (evidence.baseline_artifact_sha256, evidence.candidate_artifact_sha256) != (
        calibrated.baseline_artifact_sha256,
        calibrated.candidate_artifact_sha256,
    ):
        issues.append("Held-out serving artifacts differ from calibration")
    issues.extend(_heldout_provenance_issues(evidence))
    accuracy = compare_coco_accuracy(evidence.accuracy.baseline, evidence.accuracy.candidate)
    if not accuracy.passed or accuracy != evidence.accuracy:
        issues.append("Held-out COCO accuracy evidence failed or is inconsistent")
    if len(accuracy.baseline.image_ids) != len(frozen.heldout_image_ids):
        issues.append("COCO and held-out parity populations have different sizes")
    if sorted(accuracy.baseline.image_names) != frozen.heldout_image_ids:
        issues.append("COCO and held-out parity image identities differ")
    return issues


def accept_fp16_profiles(
    frozen: FrozenCalibration,
    validations: Sequence[HeldoutValidation],
    *,
    calibration_size: int = 500,
    heldout_size: int = 4500,
) -> FP16AcceptanceReport:
    """Fail closed unless each profile has complete, fixed-population evidence."""
    reconstructed = freeze_calibration(
        frozen.runs,
        heldout_image_ids=frozen.heldout_image_ids,
        calibration_size=calibration_size,
    )
    if reconstructed != frozen:
        raise ValueError("Frozen calibration does not agree with its source runs")
    if len(frozen.heldout_image_ids) != heldout_size:
        raise ValueError("Held-out population has an unexpected size")
    evidence = [HeldoutValidation.model_validate(value.model_dump()) for value in validations]
    issues_by_profile: dict[str, list[str]] = {}
    for profile in ("25.03", "26.09"):
        matching = [value for value in evidence if value.profile == profile]
        issues_by_profile[profile] = (
            _heldout_issues(frozen, matching[0])
            if len(matching) == 1
            else ["Exactly one complete held-out validation is required for this profile"]
        )
    if len(evidence) > 1 and any(value.corpus_sha256 != evidence[0].corpus_sha256 for value in evidence[1:]):
        for issues in issues_by_profile.values():
            issues.append("Held-out image bytes differ across profiles")
    accepted = [profile for profile, issues in issues_by_profile.items() if not issues]
    return FP16AcceptanceReport(
        passed=not any(issues_by_profile.values()),
        accepted_profiles=accepted,
        issues_by_profile=issues_by_profile,
    )

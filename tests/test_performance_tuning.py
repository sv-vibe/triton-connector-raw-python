"""Bounded server-side batching search and acceptance selection."""

import math

import pytest
from pydantic import ValidationError
from triton_deploy_tools.benchmarks.tuning import (
    CandidateMeasurement,
    PerformanceCandidate,
    TuningConfig,
    coordinate_search,
)


def _measurement(throughput: float = 100.0, **changes: float | bool) -> CandidateMeasurement:
    data: dict[str, float | bool | int] = {
        "throughput_rps": throughput,
        "p99_ms": 400.0,
        "offered": 100,
        "succeeded": 100,
        "failed": 0,
        "timed_out": 0,
        "accounting_complete": True,
        "parity_passed": True,
        "memory_passed": True,
        "backlog_stable": True,
        "server_batch_observed": True,
    }
    data.update(changes)
    return CandidateMeasurement.model_validate(data)


def test_budget_bounds_deterministic_search_without_duplicate_evaluations() -> None:
    seen: list[PerformanceCandidate] = []

    def evaluate(candidate: PerformanceCandidate) -> CandidateMeasurement:
        seen.append(candidate)
        return _measurement(100 + len(seen))

    report = coordinate_search(evaluate, config=TuningConfig(trial_budget=7))
    assert len(seen) == 7
    assert len(set(seen)) == 7
    assert report.budget_exhausted
    assert seen[0] == PerformanceCandidate()
    assert seen[1].precision == "fp16"


@pytest.mark.parametrize(
    "changes",
    [
        {"p99_ms": 501.0},
        {"throughput_rps": math.inf},
        {"p99_ms": math.nan},
        {"failed": 1},
        {"timed_out": 1},
        {"succeeded": 99},
        {"accounting_complete": False},
        {"parity_passed": False},
        {"memory_passed": False},
        {"backlog_stable": False},
    ],
)
def test_fast_invalid_candidate_cannot_win(changes: dict[str, float | int | bool]) -> None:
    def evaluate(candidate: PerformanceCandidate) -> CandidateMeasurement:
        return _measurement() if candidate.precision == "fp32" else _measurement(200.0, **changes)

    report = coordinate_search(evaluate, config=TuningConfig(trial_budget=2))
    assert not report.target_met
    assert report.selected.candidate == PerformanceCandidate()
    assert report.trials[1].rejections


def test_server_batch_evidence_required_for_batch_enabled_candidate() -> None:
    def evaluate(candidate: PerformanceCandidate) -> CandidateMeasurement:
        return _measurement(100.0 if candidate.triton_max_batch_size == 1 else 200.0, server_batch_observed=False)

    report = coordinate_search(evaluate, config=TuningConfig(precision=("fp32",), trial_budget=2))
    assert not report.target_met
    assert "server batch larger than one was not observed" in report.trials[1].rejections


def test_improvement_and_latency_boundaries_are_inclusive() -> None:
    def evaluate(candidate: PerformanceCandidate) -> CandidateMeasurement:
        return _measurement(100.0 if candidate.precision == "fp32" else 110.0, p99_ms=500.0)

    report = coordinate_search(evaluate, config=TuningConfig(trial_budget=2))
    assert report.target_met
    assert report.selected.candidate.precision == "fp16"
    assert report.relative_improvement == pytest.approx(0.1)


def test_subtarget_improvement_retains_baseline_and_reports_best() -> None:
    def evaluate(candidate: PerformanceCandidate) -> CandidateMeasurement:
        return _measurement(100.0 if candidate.precision == "fp32" else 105.0)

    report = coordinate_search(evaluate, config=TuningConfig(trial_budget=2))
    assert not report.target_met
    assert report.selected == report.baseline
    assert report.best_eligible.measurement.throughput_rps == 105.0
    assert "target unmet" in report.reason


def test_invalid_baseline_stops_without_claiming_improvement() -> None:
    report = coordinate_search(lambda _: _measurement(parity_passed=False))
    assert not report.target_met
    assert len(report.trials) == 1
    assert "baseline failed" in report.reason


def test_search_combines_improving_coordinates_and_stops_at_local_plateau() -> None:
    def evaluate(candidate: PerformanceCandidate) -> CandidateMeasurement:
        precision_gain = 20 if candidate.precision == "fp16" else 0
        batch_gain = 10 if candidate.triton_max_batch_size == 2 else 0
        return _measurement(100.0 + precision_gain + batch_gain)

    report = coordinate_search(evaluate)
    assert report.target_met
    assert report.selected.candidate.precision == "fp16"
    assert report.selected.candidate.triton_max_batch_size == 2
    assert report.selected.measurement.throughput_rps == 130.0
    assert not report.budget_exhausted


@pytest.mark.parametrize("changes", [{"trial_budget": 0}, {"triton_max_batch_size": ()}, {"max_images": (0,)}])
def test_configuration_rejects_invalid_budget_or_candidates(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        TuningConfig.model_validate(changes)

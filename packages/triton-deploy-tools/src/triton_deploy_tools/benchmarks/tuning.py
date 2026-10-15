"""Bounded coordinate search with explicit performance acceptance gates."""

import math
from collections.abc import Callable
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

type Precision = Literal["fp32", "fp16"]
type PositiveInt = Annotated[int, Field(gt=0)]
type NonnegativeInt = Annotated[int, Field(ge=0)]


class PerformanceCandidate(BaseModel):
    """One serving/worker configuration; clients always submit singleton images."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    precision: Precision = "fp32"
    triton_max_batch_size: PositiveInt = 1
    triton_queue_delay_us: NonnegativeInt = 0
    max_images: PositiveInt = 8
    max_inferences: PositiveInt = 16
    instance_count: PositiveInt = 1
    dali_num_threads: PositiveInt = 4
    dali_prefetch_queue_depth: PositiveInt = 2


class TuningConfig(BaseModel):
    """Finite search axes and acceptance thresholds; budget includes baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    trial_budget: PositiveInt = 60
    p99_limit_ms: float = Field(default=500.0, gt=0.0)
    minimum_relative_improvement: float = Field(default=0.10, ge=0.0)
    precision: tuple[Precision, ...] = Field(default=("fp32", "fp16"), min_length=1)
    triton_max_batch_size: tuple[PositiveInt, ...] = Field(default=(1, 2, 4, 8, 16), min_length=1)
    triton_queue_delay_us: tuple[NonnegativeInt, ...] = Field(default=(0, 1000, 2000, 5000), min_length=1)
    max_images: tuple[PositiveInt, ...] = Field(default=(8, 16, 32), min_length=1)
    max_inferences: tuple[PositiveInt, ...] = Field(default=(16, 32, 64), min_length=1)
    instance_count: tuple[PositiveInt, ...] = Field(default=(1, 2), min_length=1)
    dali_num_threads: tuple[PositiveInt, ...] = Field(default=(2, 4, 8), min_length=1)
    dali_prefetch_queue_depth: tuple[PositiveInt, ...] = Field(default=(1, 2), min_length=1)


class CandidateMeasurement(BaseModel):
    """Caller-supplied evidence from a complete measured trial.

    Booleans are mandatory: missing parity, memory, accounting, backlog, or
    server-statistics evidence must never become an implicit passing default.
    Nonfinite timings/rates are retained for diagnosis and rejected by gates.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    throughput_rps: float
    p99_ms: float
    offered: NonnegativeInt
    succeeded: NonnegativeInt
    failed: NonnegativeInt
    timed_out: NonnegativeInt
    accounting_complete: bool
    parity_passed: bool
    memory_passed: bool
    backlog_stable: bool
    server_batch_observed: bool


class TuningTrial(BaseModel):
    """Configuration, observations, and reasons it cannot be selected."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    candidate: PerformanceCandidate
    measurement: CandidateMeasurement
    rejections: list[str]


class TuningReport(BaseModel):
    """Selection plus full evaluated history, even when the target is unmet."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    baseline: TuningTrial
    selected: TuningTrial
    best_eligible: TuningTrial
    trials: list[TuningTrial]
    target_met: bool
    relative_improvement: float
    budget_exhausted: bool
    reason: str


def measurement_rejections(
    candidate: PerformanceCandidate, value: CandidateMeasurement, config: TuningConfig
) -> list[str]:
    """Apply the same mandatory evidence gates during search and confirmation."""
    gates = (
        (math.isfinite(value.throughput_rps) and value.throughput_rps > 0, "throughput must be positive and finite"),
        (math.isfinite(value.p99_ms) and 0 <= value.p99_ms <= config.p99_limit_ms, "p99 exceeds limit or is invalid"),
        (
            value.offered > 0 and value.offered == value.succeeded and value.failed == 0 and value.timed_out == 0,
            "every offered request must succeed without failures or timeouts",
        ),
        (value.accounting_complete, "request/result accounting is incomplete"),
        (value.parity_passed, "parity gate failed or evidence is missing"),
        (value.memory_passed, "memory gate failed or evidence is missing"),
        (value.backlog_stable, "backlog is growing or stability evidence is missing"),
        (
            candidate.triton_max_batch_size == 1 or value.server_batch_observed,
            "server batch larger than one was not observed",
        ),
    )
    return [reason for passed, reason in gates if not passed]


def _report(baseline: TuningTrial, best: TuningTrial, trials: list[TuningTrial], config: TuningConfig) -> TuningReport:
    improvement = (
        best.measurement.throughput_rps / baseline.measurement.throughput_rps - 1 if not baseline.rejections else 0
    )
    meets_target = improvement >= config.minimum_relative_improvement or math.isclose(
        improvement, config.minimum_relative_improvement, rel_tol=1e-12
    )
    target_met = not baseline.rejections and best != baseline and meets_target
    reason = "improvement target met" if target_met else "improvement target unmet; baseline retained"
    if baseline.rejections:
        reason = "baseline failed acceptance; improvement cannot be established"
    return TuningReport(
        baseline=baseline,
        selected=best if target_met else baseline,
        best_eligible=best,
        trials=trials,
        target_met=target_met,
        relative_improvement=improvement,
        budget_exhausted=len(trials) >= config.trial_budget,
        reason=reason,
    )


def coordinate_search(
    evaluate: Callable[[PerformanceCandidate], CandidateMeasurement],
    *,
    baseline: PerformanceCandidate | None = None,
    config: TuningConfig | None = None,
) -> TuningReport:
    """Evaluate baseline, then one coordinate at a time in declared axis order.

    The best accepted candidate anchors the next axis; repeat until a pass
    makes no improvement or the trial budget is exhausted. Each configuration
    is evaluated at most once. The callback owns deployment/measurement effects
    and aggregates repetitions. Exceptions propagate rather than invent results.
    """
    limits = config or TuningConfig()
    initial = baseline or PerformanceCandidate()
    value = evaluate(initial)
    first = TuningTrial(candidate=initial, measurement=value, rejections=measurement_rejections(initial, value, limits))
    trials = [first]
    if first.rejections:
        return _report(first, first, trials, limits)
    best = first
    visited = {initial.model_dump_json()}
    axes: tuple[tuple[str, tuple[str | int, ...]], ...] = (
        ("precision", limits.precision),
        ("triton_max_batch_size", limits.triton_max_batch_size),
        ("triton_queue_delay_us", limits.triton_queue_delay_us),
        ("max_images", limits.max_images),
        ("max_inferences", limits.max_inferences),
        ("instance_count", limits.instance_count),
        ("dali_num_threads", limits.dali_num_threads),
        ("dali_prefetch_queue_depth", limits.dali_prefetch_queue_depth),
    )
    while len(trials) < limits.trial_budget:
        previous = best
        for name, candidates in axes:
            anchor = best.candidate.model_dump()
            for candidate_value in candidates:
                candidate = PerformanceCandidate.model_validate({**anchor, name: candidate_value})
                candidate_key = candidate.model_dump_json()
                if candidate_key in visited:
                    continue
                if len(trials) >= limits.trial_budget:
                    return _report(first, best, trials, limits)
                visited.add(candidate_key)
                value = evaluate(candidate)
                trial = TuningTrial(
                    candidate=candidate, measurement=value, rejections=measurement_rejections(candidate, value, limits)
                )
                trials.append(trial)
                if not trial.rejections and value.throughput_rps > best.measurement.throughput_rps:
                    best = trial
        if best == previous:
            break
    return _report(first, best, trials, limits)

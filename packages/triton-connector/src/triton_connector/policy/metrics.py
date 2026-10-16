"""Pure bounded metric aggregation with cumulative counters and distributions."""

import math
from collections import deque
from dataclasses import dataclass, field

from triton_contracts.events import Metric

from triton_connector.policy import metric_catalog as catalog


@dataclass(slots=True)
class _Series:
    kind: str
    value: float = 0.0
    count: int = 0
    samples: deque[float] = field(default_factory=deque[float])


class MetricsAccumulator:
    """Bound series and percentile samples while retaining lifetime count and sum."""

    def __init__(self, max_samples: int = 1024, max_series: int = 1024) -> None:
        """Configure bounded behavior and explicit resource ownership."""
        if max_samples <= 0 or max_series <= 0:
            raise ValueError("metric bounds must be positive")
        self.max_samples = max_samples
        self.max_series = max_series
        self._series: dict[tuple[str, str], _Series] = {}
        self.dropped_series = 0

    def _get(self, component: str, measure: str, kind: str, value: float) -> _Series | None:
        if not math.isfinite(value):
            raise ValueError("metrics must be finite")
        key = (component, measure)
        series = self._series.get(key)
        if series is None:
            if len(self._series) >= self.max_series:
                self.dropped_series += 1
                return None
            series = _Series(kind, samples=deque(maxlen=self.max_samples))
            self._series[key] = series
        elif series.kind != kind:
            raise ValueError("a metric cannot change its aggregation kind")
        return series

    def increment(self, component: str, measure: str, value: float = 1.0) -> None:
        """Add a nonnegative value to a cumulative counter."""
        if value < 0:
            raise ValueError("counter increments must be nonnegative")
        series = self._get(component, measure, "counter", value)
        if series is not None:
            series.value += value

    def gauge(self, component: str, measure: str, value: float) -> None:
        """Replace one current numeric measurement."""
        series = self._get(component, measure, "gauge", value)
        if series is not None:
            series.value = value

    def observe(self, component: str, measure: str, value: float) -> None:
        """Record a bounded sample and cumulative count/sum."""
        series = self._get(component, measure, "histogram", value)
        if series is not None:
            series.value += value
            series.count += 1
            series.samples.append(value)

    def snapshot(self, ts_ms: int) -> tuple[Metric, ...]:
        """Read a nondestructive snapshot at an injected epoch timestamp."""
        metrics: list[Metric] = []
        for (component, measure), series in self._series.items():
            if series.kind != "histogram":
                metrics.append(Metric(component, measure, ts_ms, series.value))
                continue
            count_suffix, sum_suffix, *percentile_suffixes = catalog.HISTOGRAM_SUFFIXES
            metrics.extend(
                (
                    Metric(component, measure + "_" + count_suffix, ts_ms, float(series.count)),
                    Metric(component, measure + "_" + sum_suffix, ts_ms, series.value),
                )
            )
            ordered = sorted(series.samples)
            for suffix, percentile in zip(percentile_suffixes, (0.50, 0.95, 0.99), strict=True):
                index = max(0, math.ceil(percentile * len(ordered)) - 1)
                metrics.append(Metric(component, measure + "_" + suffix, ts_ms, ordered[index]))
        metrics.append(Metric("metrics", catalog.DROPPED_SERIES.measure, ts_ms, float(self.dropped_series)))
        return tuple(metrics)

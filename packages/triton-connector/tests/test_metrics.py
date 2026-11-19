import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import pytest
from triton_connector.adapters.metrics import MetricsPublisher, ProcessMetricsSampler, TritonMetricsSampler

if TYPE_CHECKING:
    from triton_connector.adapters.triton import GrpcClient
from triton_connector.policy import metric_catalog as catalog
from triton_connector.policy.metrics import MetricsAccumulator
from triton_contracts.errors import RetryableError
from triton_contracts.events import Metric


def test_finite_family_rejects_new_unlisted_status() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        catalog.OUTCOME.resolve("new-status")


def test_histogram_units_are_explicit() -> None:
    assert catalog.ROUTE_MS.unit == "ms"


def test_bounded_metrics_cumulative_counts_percentiles_and_series() -> None:
    recorder = MetricsAccumulator(max_samples=3, max_series=3)
    recorder.increment("worker", "processed", 10)
    recorder.increment("worker", "processed", 2)
    recorder.gauge("worker", "pending", 1)
    for value in range(1, 11):
        recorder.observe("worker", "latency", value)
    recorder.increment("overflow", "dropped")
    snapshot = {metric.measure: metric.value for metric in recorder.snapshot(1000)}
    assert snapshot == {
        "processed": 12,
        "pending": 1,
        "latency_count": 10,
        "latency_sum": 55,
        "latency_p50": 9,
        "latency_p95": 10,
        "latency_p99": 10,
        "dropped_series": 1,
    }
    assert recorder.snapshot(1000) == recorder.snapshot(1000)
    with pytest.raises(ValueError, match="aggregation"):
        recorder.gauge("worker", "processed", 2)
    with pytest.raises(ValueError, match="nonnegative"):
        recorder.increment("worker", "processed", -1)
    with pytest.raises(ValueError, match="finite"):
        recorder.observe("worker", "latency", float("nan"))


async def test_metric_publisher_bounds_buffer_exposes_failures_and_recovers() -> None:
    class Sink:
        failing = True

        def __init__(self) -> None:
            self.written: list[Metric] = []

        async def write(self, metrics: Sequence[Metric]) -> None:
            if self.failing:
                raise RetryableError("offline")
            self.written.extend(metrics)

    recorder = MetricsAccumulator()
    recorder.increment("worker", "processed")
    sink = Sink()
    publisher = MetricsPublisher(recorder, sink, max_buffer=3)
    await publisher.collect()
    await publisher.collect()
    assert len(publisher.buffer) <= 3
    values = {metric.measure: metric.value for metric in recorder.snapshot(0)}
    assert values["publish_failures"] == 2
    assert values["buffer_dropped"] > 0
    sink.failing = False
    await publisher.flush()
    assert not publisher.buffer
    assert len(sink.written) == 3


async def test_process_metrics_are_numeric() -> None:
    recorder = MetricsAccumulator()
    await ProcessMetricsSampler(recorder).sample()
    snapshot = {metric.measure: metric.value for metric in recorder.snapshot(1000)}
    assert snapshot["rss_bytes"] > 0
    assert snapshot["cpu_percent"] >= 0
    assert snapshot["event_loop_delay_ms"] >= 0


async def test_triton_stats_counter_reset_and_per_model_rates() -> None:
    class Client:
        count = 10

        async def get_inference_statistics(self, **_kwargs: object) -> object:
            return {
                "model_stats": [
                    {
                        "name": "detector",
                        "version": "7",
                        "inference_count": str(self.count),
                        "execution_count": str(self.count),
                        "inference_stats": {"success": {"count": str(self.count), "ns": str(self.count * 100)}},
                    }
                ]
            }

    client = Client()
    recorder = MetricsAccumulator()
    times = iter([1.0, 3.0, 5.0])
    sampler = TritonMetricsSampler({"endpoint": cast("GrpcClient", client)}, recorder, clock=lambda: next(times))
    await sampler.sample()
    client.count = 14
    await sampler.sample()
    values = {metric.measure: metric.value for metric in recorder.snapshot(0)}
    assert values["inference_count_per_second"] == 2
    client.count = 2
    await sampler.sample()
    values = {metric.measure: metric.value for metric in recorder.snapshot(0)}
    assert values["inference_count"] == 2
    assert values["inference_count_per_second"] == 1
    assert values["counter_resets"] == 4


async def test_stalled_sampler_times_out_and_publishes_failure() -> None:
    class Sampler:
        async def sample(self) -> None:
            await asyncio.Event().wait()

    class Sink:
        def __init__(self) -> None:
            self.metrics: list[Metric] = []

        async def write(self, metrics: Sequence[Metric]) -> None:
            self.metrics.extend(metrics)

    sink = Sink()
    publisher = MetricsPublisher(MetricsAccumulator(), sink, samplers=[Sampler()], sampler_timeout_s=0.01)
    async with asyncio.timeout(1):
        await publisher.collect()
    assert any(metric.measure == "sample_failures" and metric.value == 1 for metric in sink.metrics)


@pytest.mark.parametrize("body", ["latency_quantile NaN\n", "gpu_value +Inf\n", "metric{broken\n"])
async def test_invalid_optional_prometheus_samples_do_not_break_publication(body: str) -> None:
    import httpx  # noqa: PLC0415
    from triton_connector.adapters.metrics import PrometheusMetricsSampler  # noqa: PLC0415

    class Sink:
        def __init__(self) -> None:
            self.metrics: list[Metric] = []

        async def write(self, metrics: Sequence[Metric]) -> None:
            self.metrics.extend(metrics)

    recorder = MetricsAccumulator()
    sink = Sink()
    recorder.increment("worker", "completed")
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=body))) as client:
        sampler = PrometheusMetricsSampler("http://triton.test/metrics", recorder, client=client)
        await MetricsPublisher(recorder, sink, samplers=[sampler]).collect()
    assert any(metric.measure == "completed" for metric in sink.metrics)
    assert any(metric.measure in {"sample_failures", "invalid_samples"} for metric in sink.metrics)

"""Process, Triton and optional Prometheus sampling with bounded publication."""

import asyncio
import math
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, cast

import httpx
import psutil
from loguru import logger
from prometheus_client.parser import text_string_to_metric_families
from triton_contracts.errors import PermanentError, RetryableError
from triton_contracts.ports import MetricSink, MetricsRecorder
from tritonclient.utils import InferenceServerException

from triton_connector.adapters.triton import GrpcClient, json_mapping, translate_triton_error
from triton_connector.policy import metric_catalog as catalog
from triton_connector.policy.metrics import MetricsAccumulator

if TYPE_CHECKING:
    from triton_contracts.events import Metric


class MetricsSampler(Protocol):
    """One bounded external sampling operation."""

    async def sample(self) -> None:
        """Record current measurements through the injected recorder."""
        ...


class ProcessMetricsSampler:
    """Record worker RSS, CPU and event-loop scheduling delay."""

    def __init__(self, recorder: MetricsRecorder) -> None:
        """Configure bounded behavior and explicit resource ownership."""
        self.recorder = recorder
        self.process = psutil.Process()
        self.process.cpu_percent()

    async def sample(self) -> None:
        """Read process statistics outside the event loop."""
        started = time.perf_counter()
        await asyncio.sleep(0)
        self.recorder.gauge("worker", catalog.EVENT_LOOP_DELAY_MS.measure, (time.perf_counter() - started) * 1000)
        cpu, rss = await asyncio.to_thread(self._process_stats)
        self.recorder.gauge("worker", catalog.CPU_PERCENT.measure, cpu)
        self.recorder.gauge("worker", catalog.RSS_BYTES.measure, rss)

    def _process_stats(self) -> tuple[float, float]:
        return self.process.cpu_percent(), float(self.process.memory_info().rss)


class TritonMetricsSampler:
    """Record every endpoint/model/version cumulative counter and reset-safe rate."""

    def __init__(
        self,
        clients: Mapping[str, GrpcClient],
        recorder: MetricsRecorder,
        *,
        clock: Callable[[], float] = time.monotonic,
        max_series: int = 10_000,
    ) -> None:
        """Configure bounded behavior and explicit resource ownership."""
        if max_series <= 0:
            raise ValueError("Triton metric series bound must be positive")
        self.max_series = max_series
        self.clients = clients
        self.clock = clock
        self.recorder = recorder
        self._previous: dict[tuple[str, str], tuple[float, float]] = {}

    def _record(self, component: str, measure: str, value: float, now: float) -> None:
        if value < 0 or not math.isfinite(value):
            raise PermanentError("Triton statistics must be finite nonnegative counters")
        if (component, measure) not in self._previous and len(self._previous) >= self.max_series:
            self.recorder.increment("metrics", catalog.TRITON_SERIES_DROPPED.measure)
            return
        self.recorder.gauge(component, catalog.TRITON_STAT.resolve(measure), value)
        previous = self._previous.get((component, measure))
        if previous is not None and now > previous[0]:
            delta = value - previous[1] if value >= previous[1] else value
            if value < previous[1]:
                self.recorder.increment(component, catalog.COUNTER_RESETS.measure)
            self.recorder.gauge(component, catalog.TRITON_RATE.resolve(measure), delta / (now - previous[0]))
        self._previous[(component, measure)] = (now, value)

    async def sample(self) -> None:
        """Validate model_stats JSON before recording numeric SDK response fields."""
        now = self.clock()
        for endpoint, client in self.clients.items():
            try:
                response = json_mapping(await client.get_inference_statistics(as_json=True))
            except InferenceServerException as error:
                raise translate_triton_error(error) from error
            stats = response.get("model_stats", [])
            if not isinstance(stats, list):
                raise PermanentError("Triton model_stats must be a list")
            for item in cast("list[object]", stats):
                model = json_mapping(item)
                name, version = model.get("name"), model.get("version")
                if not isinstance(name, str) or not isinstance(version, str):
                    raise PermanentError("Triton statistics require model name and version")
                component = f"triton/{endpoint}/{name}/{version}"
                for field in ("inference_count", "execution_count"):
                    if field in model:
                        self._record(component, field, self._number(model[field]), now)
                inference_stats = json_mapping(model.get("inference_stats", {}))
                for phase, values in inference_stats.items():
                    for field, value in json_mapping(values).items():
                        self._record(component, phase + "_" + field, self._number(value), now)

    @staticmethod
    def _number(value: object) -> float:
        if not isinstance(value, (str, int, float)) or isinstance(value, bool):
            raise PermanentError("Triton statistic must contain a numeric value")
        try:
            return float(value)
        except ValueError as error:
            raise PermanentError("Triton statistic must contain a numeric value") from error


class PrometheusMetricsSampler:
    """Optionally sample bounded numeric server and GPU Prometheus series."""

    def __init__(
        self,
        url: str,
        recorder: MetricsRecorder,
        *,
        client: httpx.AsyncClient | None = None,
        max_samples: int = 1000,
    ) -> None:
        """Configure bounded behavior and explicit resource ownership."""
        self.url = url
        self.recorder = recorder
        self.client = client or httpx.AsyncClient(timeout=10)
        self.own_client = client is None
        self.max_samples = max_samples

    async def sample(self) -> None:
        """Fetch optional observability data without changing inference behavior."""
        try:
            response = await self.client.get(self.url)
            response.raise_for_status()
        except httpx.HTTPError as error:
            raise RetryableError(str(error)) from error
        try:
            count = 0
            for family in text_string_to_metric_families(response.text):
                for sample in family.samples:
                    if count >= self.max_samples:
                        self.recorder.increment("metrics", catalog.PROMETHEUS_SAMPLES_DROPPED.measure)
                        return
                    if not math.isfinite(sample.value):
                        self.recorder.increment("metrics", catalog.INVALID_SAMPLES.measure)
                        count += 1
                        continue
                    labels = ",".join(f"{key}={value}" for key, value in sorted(sample.labels.items()))
                    component = f"prometheus/{self.url}/{labels}"
                    self.recorder.gauge(component, catalog.PROMETHEUS_SAMPLE.resolve(sample.name), sample.value)
                    count += 1
        except ValueError as error:
            raise PermanentError("Malformed Prometheus exposition") from error

    async def close(self) -> None:
        """Close the HTTP pool only when owned by this sampler."""
        if self.own_client:
            await self.client.aclose()


class MetricsPublisher:
    """Bound pending metrics and expose sampler, overflow and delivery failures."""

    def __init__(  # noqa: PLR0913 -- Independent publication and sampling bounds.
        self,
        accumulator: MetricsAccumulator,
        sink: MetricSink,
        *,
        interval_s: float = 5,
        max_buffer: int = 10_000,
        samplers: Sequence[MetricsSampler] = (),
        sampler_timeout_s: float = 10,
    ) -> None:
        """Configure bounded behavior and explicit resource ownership."""
        if interval_s <= 0 or max_buffer <= 0 or sampler_timeout_s <= 0:
            raise ValueError("metric publisher bounds must be positive")
        self.accumulator = accumulator
        self.sink = sink
        self.interval_s = interval_s
        self.max_buffer = max_buffer
        self.samplers = tuple(samplers)
        self.sampler_timeout_s = sampler_timeout_s
        self.buffer: deque[Metric] = deque()

    async def flush(self) -> None:
        """Retain a bounded batch on failure and record delivery failures."""
        if not self.buffer:
            return
        try:
            await self.sink.write(tuple(self.buffer))
        except (RetryableError, OSError) as error:
            self.accumulator.increment("metrics", catalog.PUBLISH_FAILURES.measure)
            logger.warning("Metric publication failed: {}", error)
        else:
            self.buffer.clear()

    async def collect(self) -> None:
        """Sample independently, then enqueue one bounded accumulator snapshot."""
        for sampler in self.samplers:
            try:
                async with asyncio.timeout(self.sampler_timeout_s):
                    await sampler.sample()
            except (RetryableError, PermanentError, OSError) as error:
                self.accumulator.increment("metrics", catalog.SAMPLE_FAILURES.measure)
                logger.warning("Metric sampling failed: {}", error)
        snapshot = self.accumulator.snapshot(time.time_ns() // 1_000_000)
        for metric in snapshot:
            if len(self.buffer) >= self.max_buffer:
                self.buffer.popleft()
                self.accumulator.increment("metrics", catalog.BUFFER_DROPPED.measure)
            self.buffer.append(metric)
        await self.flush()

    async def run(self, stop: asyncio.Event) -> None:
        """Publish periodically until shutdown, then attempt one final flush."""
        while not stop.is_set():
            await self.collect()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.interval_s)
            except TimeoutError:
                continue
        await self.flush()

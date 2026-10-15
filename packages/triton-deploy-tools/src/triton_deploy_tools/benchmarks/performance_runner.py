"""Bounded concurrent load generation and source-correlated accounting."""

import asyncio
import hashlib
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from triton_contracts.events import Outcome

from triton_deploy_tools.benchmarks.performance_io import PerformanceTransport, ResourceObserver
from triton_deploy_tools.benchmarks.performance_models import PerformanceConfig, PerformancePhase
from triton_deploy_tools.benchmarks.stats import compute_statistics

if TYPE_CHECKING:
    from pydantic import JsonValue


@dataclass(frozen=True)
class CorpusImage:
    """One bounded image file whose content must remain stable during the run."""

    path: Path
    sha256: str
    max_bytes: int

    def read(self) -> bytes:
        """Check both size and digest on each use; do not cache the corpus in RAM."""
        with self.path.open("rb") as source:
            data = source.read(self.max_bytes + 1)
        if len(data) > self.max_bytes or hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError(f"Benchmark image changed or exceeds max_image_bytes: {self.path}")
        return data


class _Phase:
    def __init__(
        self,
        config: PerformanceConfig,
        transport: PerformanceTransport,
        images: tuple[CorpusImage, ...],
        observer: ResourceObserver | None,
        duration_s: float,
    ) -> None:
        self.config = config
        self.transport = transport
        self.images = images
        self.observer = observer
        self.duration_s = duration_s
        self.start = asyncio.get_running_loop().time()
        self.offered = math.ceil(duration_s * config.offered_rate_fps)
        self.pending: dict[str, float] = {}
        self.lock = asyncio.Lock()
        self.capacity = asyncio.Semaphore(config.max_outstanding)
        self.idle = asyncio.Event()
        self.idle.set()
        self.submitted = 0
        self.failed = 0
        self.ignored = 0
        self.latencies: list[float] = []
        self.submission_lateness: list[float] = []
        self.backlog: list[tuple[float, int]] = []
        self.peaks: dict[str, float] = {}
        self.observation_start: dict[str, JsonValue] = {}
        self.observation_end: dict[str, JsonValue] = {}
        self.observation_gaps: set[str] = set()

    async def produce(self) -> None:
        for index in range(self.offered):
            scheduled = self.start + index / self.config.offered_rate_fps
            await asyncio.sleep(max(0.0, scheduled - asyncio.get_running_loop().time()))
            await self.capacity.acquire()
            image = self.images[index % len(self.images)]
            data = await asyncio.to_thread(image.read)
            # The response can arrive before XADD returns. Serialize registration
            # with collection so even an immediate worker cannot lose correlation.
            async with self.lock:
                entry_id = await self.transport.publish(data, image.path.name, uuid.uuid4().hex)
                self.pending[entry_id] = scheduled
                self.submission_lateness.append((asyncio.get_running_loop().time() - scheduled) * 1000)
                self.submitted += 1
                self.idle.clear()

    async def collect(self) -> None:
        while True:
            outcomes = await self.transport.receive()
            observed = asyncio.get_running_loop().time()
            async with self.lock:
                for outcome in outcomes:
                    self._account(outcome, observed)
            # A fake or immediately returning SDK should not starve the producer.
            await asyncio.sleep(0)

    def _account(self, outcome: Outcome, observed: float) -> None:
        if outcome.source.stream != self.config.input_stream:
            self.ignored += 1
            return
        scheduled = self.pending.pop(outcome.source.entry_id, None)
        if scheduled is None:
            self.ignored += 1
            return
        matching = tuple(result for result in outcome.results if result.model == self.config.model_name)
        if (
            outcome.status != "completed"
            or len(matching) != 1
            or any(result.error is not None for result in outcome.results)
        ):
            self.failed += 1
        else:
            self.latencies.append(max(0.0, observed - scheduled) * 1000)
        self.capacity.release()
        if not self.pending:
            self.idle.set()

    async def observe(self) -> None:
        elapsed = asyncio.get_running_loop().time() - self.start
        if elapsed <= self.duration_s:
            due = min(self.offered, math.floor(elapsed * self.config.offered_rate_fps) + 1)
            self.backlog.append((elapsed, due - len(self.latencies) - self.failed))
        if self.observer is not None:
            snapshot = dict(await self.observer())
            numeric = {key: float(value) for key, value in snapshot.items() if isinstance(value, (int, float))}
            if any(not math.isfinite(value) or value < 0 for value in numeric.values()):
                raise ValueError("Resource observations must be finite nonnegative numbers")
            if not self.observation_start:
                self.observation_start = snapshot
            self.observation_end = snapshot
            for metric in ("rss_bytes", "gpu_memory_bytes"):
                if metric not in numeric:
                    self.observation_gaps.add(metric)
            for key, value in numeric.items():
                self.peaks[key] = max(self.peaks.get(key, 0), value)

    async def monitor(self) -> None:
        while True:
            await asyncio.sleep(self.config.sample_interval_s)
            await self.observe()

    async def run(self) -> PerformancePhase:
        await self.observe()
        self.start = asyncio.get_running_loop().time()
        self.backlog.clear()
        deadline = self.start + self.duration_s + self.config.drain_timeout_s
        async with asyncio.TaskGroup() as group:
            tasks = [
                group.create_task(self.produce()),
                group.create_task(self.collect()),
                group.create_task(self.monitor()),
            ]
            try:
                async with asyncio.timeout_at(deadline):
                    await tasks[0]
                    await asyncio.sleep(max(0, self.start + self.duration_s - asyncio.get_running_loop().time()))
                    await self.idle.wait()
            except TimeoutError:
                # Every unfinished scheduled offer is retained in missing/unsubmitted.
                pass
            finally:
                for task in tasks:
                    task.cancel()
        wall_time = asyncio.get_running_loop().time() - self.start
        await self.observe()
        return self.result(wall_time)

    def result(self, wall_time: float) -> PerformancePhase:
        p50 = p95 = p99 = None
        if self.latencies:
            _, _, _, p50, p95, p99 = compute_statistics(self.latencies)
        submission_p99 = None
        if self.submission_lateness:
            _, _, _, _, _, submission_p99 = compute_statistics(self.submission_lateness)
        submission_max = max(self.submission_lateness, default=None)
        growth = _backlog_growth(self.backlog)
        reasons: list[str] = []
        if self.failed or self.pending or self.submitted != self.offered:
            reasons.append("Every scheduled offer must produce a successful correlated result")
        if p99 is None or p99 > self.config.p99_limit_ms:
            reasons.append("Successful-result p99 exceeds the configured limit or has no samples")
        if growth > self.config.backlog_growth_limit_per_s:
            reasons.append("Backlog growth exceeds the configured limit")
        if submission_max is not None and submission_max > self.config.max_ingress_delay_ms:
            reasons.append("Ingress schedule lateness exceeds the configured limit")
        for metric, budget in (
            ("rss_bytes", self.config.max_cpu_rss_bytes),
            ("gpu_memory_bytes", self.config.max_gpu_memory_bytes),
        ):
            if budget is not None and (
                metric not in self.peaks or metric in self.observation_gaps or self.peaks[metric] > budget
            ):
                reasons.append(f"{metric} exceeds its budget or was not observed")
        return PerformancePhase(
            duration_s=self.duration_s,
            wall_time_s=wall_time,
            offered=self.offered,
            submitted=self.submitted,
            succeeded=len(self.latencies),
            failed=self.failed,
            missing=len(self.pending),
            unsubmitted=self.offered - self.submitted,
            ignored_results=self.ignored,
            throughput_fps=len(self.latencies) / wall_time,
            p50_latency_ms=p50,
            p95_latency_ms=p95,
            p99_latency_ms=p99,
            p99_submission_lateness_ms=submission_p99,
            max_submission_lateness_ms=submission_max,
            max_backlog=max(len(self.pending), max((value for _, value in self.backlog), default=0)),
            backlog_growth_per_s=growth,
            resource_peaks=self.peaks,
            observation_start=self.observation_start,
            observation_end=self.observation_end,
            rejection_reasons=tuple(reasons),
            sustainable=not reasons,
        )


def _backlog_growth(samples: list[tuple[float, int]]) -> float:
    if len(samples) < 2:  # noqa: PLR2004 - a slope needs two distinct times.
        return 0.0
    mean_time = sum(time for time, _ in samples) / len(samples)
    mean_backlog = sum(backlog for _, backlog in samples) / len(samples)
    variance = sum((time - mean_time) ** 2 for time, _ in samples)
    if variance == 0:
        return 0.0
    return sum((time - mean_time) * (backlog - mean_backlog) for time, backlog in samples) / variance


async def run_phase(
    config: PerformanceConfig,
    transport: PerformanceTransport,
    images: tuple[CorpusImage, ...],
    observer: ResourceObserver | None,
    duration_s: float,
) -> PerformancePhase:
    """Drain one phase before the next; late results never count as later samples."""
    return await _Phase(config, transport, images, observer, duration_s).run()

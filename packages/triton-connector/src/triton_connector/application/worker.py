"""Async image orchestration through injected ports and bounded work pools."""

import asyncio
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import replace
from typing import Literal, Protocol

from loguru import logger
from pydantic import BaseModel, ConfigDict, Field
from triton_contracts.errors import OwnershipLost, PermanentError, RetryableError
from triton_contracts.events import (
    MessageRef,
    ModelResult,
    ModelTarget,
    Outcome,
    RawMessage,
    RoutingSnapshot,
    StateUpdate,
)
from triton_contracts.ports import (
    EventAdapter,
    ImageLoader,
    InferenceClient,
    MetricsRecorder,
    Router,
    StateSource,
    StreamTransport,
)

from triton_connector.policy import PriorityScheduler, SkippedReference, StateStore
from triton_connector.policy import metric_catalog as catalog


class WorkerSettings(BaseModel):
    """Validated bounds; queue waiting age is measured from Redis enqueue time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    recent_window_ms: int = Field(default=30_000, ge=0)
    max_wait_ms: int = Field(default=1_800_000, gt=0)
    max_pending: int = Field(default=100_000, gt=0)
    max_images: int = Field(default=8, gt=0)
    max_inferences: int = Field(default=16, gt=0)
    read_count: int = Field(default=100, gt=0)
    read_block_ms: int = Field(default=1000, gt=0)
    state_block_ms: int = Field(default=1000, gt=0)
    heartbeat_s: float = Field(default=5.0, gt=0)
    recovery_s: float = Field(default=10.0, gt=0)
    retry_attempts: int = Field(default=3, gt=0)
    retry_backoff_s: float = Field(default=0.1, ge=0)
    retry_max_backoff_s: float = Field(default=2.0, ge=0)
    drain_timeout_s: float = Field(default=30.0, ge=0)


class AsyncClosable(Protocol):
    """An additional owned resource explicitly supplied by composition."""

    async def close(self) -> None:
        """Release this worker's resource."""
        ...


def _wall_time_ms() -> int:
    return time.time_ns() // 1_000_000


class Worker:
    """Coordinate reference-only waiting queues and atomic terminal publication.

    Publication exhaustion terminates the worker with the complete outcome retained
    for inspection. The original Redis entry remains pending for restart recovery.
    No acknowledged image is rerun when only publication needs retrying.
    """

    def __init__(  # noqa: PLR0913 -- Explicit dependency injection is this boundary's contract.
        self,
        *,
        transport: StreamTransport,
        state_source: StateSource,
        event_adapter: EventAdapter,
        image_loader: ImageLoader,
        inference: InferenceClient,
        router: Router,
        metrics: MetricsRecorder,
        settings: WorkerSettings | None = None,
        wall_time_ms: Callable[[], int] = _wall_time_ms,
        monotonic: Callable[[], float] = time.monotonic,
        owned_resources: Sequence[AsyncClosable] = (),
        component: str = "worker",
        max_state_keys: int = 100_000,
    ) -> None:
        """Bind ports and create bounded process-local scheduling state."""
        self.settings = settings or WorkerSettings()
        self.transport = transport
        self.state_source = state_source
        self.event_adapter = event_adapter
        self.image_loader = image_loader
        self.inference = inference
        self.router = router
        self.metrics = metrics
        self.component = component
        self._wall_time_ms = wall_time_ms
        self._monotonic = monotonic
        self._owned_resources = tuple(owned_resources)
        self._state = StateStore(max_keys=max_state_keys)
        self._queue = PriorityScheduler(
            recent_window_ms=self.settings.recent_window_ms,
            max_wait_ms=self.settings.max_wait_ms,
            max_pending=self.settings.max_pending,
        )
        self._live: set[tuple[str, str]] = set()
        self._retained: dict[tuple[str, str], Outcome] = {}
        self._inference_slots = asyncio.Semaphore(self.settings.max_inferences)
        self._stop = asyncio.Event()
        self._wake = asyncio.Event()
        self._active: set[asyncio.Task[None]] = set()
        self._started = False

    @property
    def retained_outcomes(self) -> tuple[Outcome, ...]:
        """Return terminal results whose atomic publication has not succeeded."""
        return tuple(self._retained.values())

    def request_stop(self) -> None:
        """Stop intake and drain queued/in-flight work within the configured bound."""
        self._stop.set()
        self._wake.set()

    async def run(self) -> None:
        """Bootstrap retained state and recovery before accepting new entries."""
        if self._started:
            raise RuntimeError("A Worker instance can only run once")
        self._started = True
        background: list[asyncio.Task[None]] = []
        try:
            await self._until_stop(self.transport.start)
            if self._stop.is_set():
                return
            heartbeat = asyncio.create_task(self._heartbeat_loop(), name="worker-heartbeat")
            background.append(heartbeat)
            await self._startup(heartbeat)
            if self._stop.is_set():
                return
            intake = asyncio.create_task(self._read_loop(), name="worker-intake")
            state = asyncio.create_task(self._state_loop(), name="worker-state")
            recovery = asyncio.create_task(self._recovery_loop(), name="worker-recovery")
            dispatch = asyncio.create_task(self._dispatch_loop(), name="worker-dispatch")
            stop = asyncio.create_task(self._stop.wait(), name="worker-stop")
            background = [intake, state, recovery, heartbeat, dispatch]
            try:
                done, _ = await asyncio.wait([*background, stop], return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if task is not stop:
                        task.result()
                self.request_stop()
                await self._cancel([intake, state, recovery])
                drained, _ = await asyncio.wait(
                    [dispatch, heartbeat],
                    timeout=self.settings.drain_timeout_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if not drained:
                    logger.warning("Worker drain deadline reached; uncommitted inputs remain pending")
                    self.metrics.increment(self.component, catalog.DRAIN_TIMEOUTS.measure)
                for task in drained:
                    task.result()
            finally:
                stop.cancel()
                await asyncio.gather(stop, return_exceptions=True)
        finally:
            self.request_stop()
            await self._cancel([*background, *self._active])
            await self._close_resources()

    async def _startup(self, heartbeat: asyncio.Task[None]) -> None:
        async def initialize() -> None:
            started = self._monotonic()
            self._apply_state(await self._retry(self.state_source.bootstrap))
            self.metrics.observe(
                self.component, catalog.STATE_BOOTSTRAP_MS.measure, (self._monotonic() - started) * 1000
            )
            await self._recover_pending()

        await self._until_stop(initialize, heartbeat)

    async def _until_stop(
        self,
        operation: Callable[[], Awaitable[None]],
        monitor: asyncio.Task[None] | None = None,
    ) -> None:
        async def initialize() -> None:
            await operation()

        async def stopping() -> None:
            await self._stop.wait()

        initialization = asyncio.create_task(initialize(), name="worker-startup")
        stop = asyncio.create_task(stopping(), name="worker-startup-stop")
        watched = [initialization, stop] + ([] if monitor is None else [monitor])
        try:
            done, _ = await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            await self._cancel([initialization, stop])

    async def _cancel(self, tasks: Sequence[asyncio.Task[None]]) -> None:
        for task in tasks:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                logger.opt(exception=result).error("Background work failed while stopping")

    async def _close_resources(self) -> None:
        resources: Sequence[AsyncClosable] = (self.state_source, self.transport, *self._owned_resources)
        results = await asyncio.gather(*(resource.close() for resource in resources), return_exceptions=True)
        failures = [result for result in results if isinstance(result, Exception)]
        if failures:
            raise ExceptionGroup("Worker resource closure failed", failures)

    async def _retry[T](self, operation: Callable[[], Awaitable[T]]) -> T:
        for attempt in range(self.settings.retry_attempts):
            try:
                return await operation()
            except RetryableError:
                if attempt + 1 == self.settings.retry_attempts or self._stop.is_set():
                    raise
                self.metrics.increment(self.component, catalog.RETRIES.measure)
                delay = min(self.settings.retry_backoff_s * 2**attempt, self.settings.retry_max_backoff_s)
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=delay)
                except TimeoutError:
                    continue
                raise
        raise RuntimeError("Retry budget is empty")

    async def _read_loop(self) -> None:
        while not self._stop.is_set():
            started = self._monotonic()
            messages = await self._retry(
                lambda: self.transport.read(self.settings.read_count, self.settings.read_block_ms)
            )
            self.metrics.observe(self.component, catalog.INPUT_READ_MS.measure, (self._monotonic() - started) * 1000)
            skipped = self._enqueue(messages)
            del messages
            for reference in skipped:
                await self._skip(reference)

    async def _recover_pending(self) -> None:
        while not self._stop.is_set():
            messages = await self._retry(lambda: self.transport.recover(self.settings.read_count))
            if not messages:
                return
            skipped = self._enqueue(messages)
            del messages
            for reference in skipped:
                await self._skip(reference)

    async def _recovery_loop(self) -> None:
        while not self._stop.is_set():
            await self._wait_interval(self.settings.recovery_s)
            if not self._stop.is_set():
                await self._recover_pending()

    def _apply_state(self, updates: Sequence[StateUpdate]) -> None:
        try:
            self._state.apply(updates)
        except PermanentError:
            self.metrics.increment(self.component, catalog.STATE_CAPACITY_ERRORS.measure)
            raise
        self.metrics.gauge(self.component, catalog.STATE_KEYS.measure, float(len(self._state)))

    async def _state_loop(self) -> None:
        while not self._stop.is_set():
            updates = await self._retry(lambda: self.state_source.poll(self.settings.state_block_ms))
            self._apply_state(updates)

    async def _heartbeat_loop(self) -> None:
        # Ownership must stay fresh while a graceful drain is in progress.
        while True:
            await self._retry(self.transport.heartbeat)
            await asyncio.sleep(self.settings.heartbeat_s)

    async def _wait_interval(self, seconds: float) -> None:
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=seconds)
        except TimeoutError:
            return

    def _enqueue(self, messages: Sequence[RawMessage]) -> tuple[SkippedReference, ...]:
        skipped: list[SkippedReference] = []
        self.metrics.increment(self.component, catalog.RECEIVED.measure, float(len(messages)))
        for message in messages:
            key = message.stream, message.entry_id
            if key in self._live:
                self.metrics.increment(self.component, catalog.DUPLICATES.measure)
                continue
            self._live.add(key)
            # The adapter is pure. Decode only to extract capture time, then drop
            # both event and wire payload. Invalid input is reported at dispatch.
            timestamp: int | None = None
            try:
                timestamp = self.event_adapter.decode(message).timestamp_ms
            except (PermanentError, ValueError, TypeError, KeyError):
                pass
            except Exception:  # noqa: BLE001 -- A producer/plugin boundary; dispatch publishes the error.
                logger.exception("Event adapter failed while extracting capture time")
            skipped.extend(self._queue.enqueue(message.reference(timestamp), self._wall_time_ms()))
        self.metrics.gauge(self.component, catalog.PENDING.measure, float(len(self._queue)))
        self._wake.set()
        return tuple(skipped)

    async def _dispatch_loop(self) -> None:
        while not self._stop.is_set() or len(self._queue) or self._active:
            for skipped in self._queue.expire(self._wall_time_ms()):
                await self._skip(skipped)
            for task in tuple(self._active):
                if task.done():
                    self._active.remove(task)
                    task.result()
            while len(self._active) < self.settings.max_images:
                decision = self._queue.pop(self._wall_time_ms())
                for skipped in decision.skipped:
                    await self._skip(skipped)
                if decision.reference is None:
                    break
                task = asyncio.create_task(self._process(decision.reference), name="worker-image")
                self._active.add(task)
                task.add_done_callback(lambda _: self._wake.set())
            self.metrics.gauge(self.component, catalog.PENDING.measure, float(len(self._queue)))
            self.metrics.gauge(self.component, catalog.IN_FLIGHT.measure, float(len(self._active)))
            oldest = self._queue.oldest_enqueue_ms
            self.metrics.gauge(
                self.component,
                catalog.OLDEST_QUEUE_WAIT_MS.measure,
                0.0 if oldest is None else float(self._wall_time_ms() - oldest),
            )
            if self._stop.is_set() and not len(self._queue) and not self._active:
                return
            self._wake.clear()
            # A completion between result inspection and clear is still visible.
            if any(task.done() for task in self._active):
                continue
            await self._wait_dispatch()

    async def _wait_dispatch(self) -> None:
        deadline = self._queue.next_expiry_ms
        if deadline is None:
            await self._wake.wait()
            return
        try:
            await asyncio.wait_for(self._wake.wait(), timeout=max(0.001, (deadline - self._wall_time_ms()) / 1000))
        except TimeoutError:
            return

    async def _fetch(self, reference: MessageRef) -> RawMessage:
        started = self._monotonic()
        source = await self._retry(lambda: self.transport.fetch(reference))
        self.metrics.observe(self.component, catalog.INPUT_FETCH_MS.measure, (self._monotonic() - started) * 1000)
        if source is None:
            raise PermanentError(f"Pending source entry was deleted: {reference.stream}/{reference.entry_id}")
        return source

    async def _skip(self, skipped: SkippedReference) -> None:
        source = await self._fetch(skipped.reference)
        await self._publish(Outcome(source, "skipped", reason=skipped.reason, completed_at_ms=self._wall_time_ms()))
        self.metrics.increment(self.component, catalog.SKIPPED.resolve(skipped.reason))

    async def _process(self, reference: MessageRef) -> None:
        source = await self._fetch(reference)
        snapshot = self._state.snapshot()
        started = self._monotonic()
        try:
            self.metrics.observe(
                self.component, catalog.IMAGE_AGE_MS.measure, float(self._wall_time_ms() - reference.image_time_ms)
            )
            self.metrics.observe(
                self.component, catalog.REDIS_WAIT_MS.measure, float(self._wall_time_ms() - reference.enqueued_ms)
            )
            event = self.event_adapter.decode(source)
            route_started = self._monotonic()
            targets = self.router.route(event, snapshot)
            self.metrics.observe(self.component, catalog.ROUTE_MS.measure, (self._monotonic() - route_started) * 1000)
            if targets:
                load_started = self._monotonic()
                jpeg = await self._retry(lambda: self.image_loader.load(event.image_source))
                self.metrics.observe(
                    self.component, catalog.IMAGE_LOAD_MS.measure, (self._monotonic() - load_started) * 1000
                )
                results = await self._fanout(targets, jpeg)
                failures = sum(result.error is not None for result in results)
                status: Literal["completed", "error", "partial"] = (
                    "completed" if not failures else "error" if failures == len(results) else "partial"
                )
                outcome = Outcome(
                    source, status, results, routing_versions=snapshot.versions, completed_at_ms=self._wall_time_ms()
                )
            else:
                outcome = Outcome(
                    source,
                    "skipped",
                    reason="no_route",
                    routing_versions=snapshot.versions,
                    completed_at_ms=self._wall_time_ms(),
                )
        except Exception as error:  # noqa: BLE001 -- Terminal per-image boundary preserves raw producer fields.
            if not isinstance(error, (PermanentError, RetryableError, ValueError, OSError)):
                logger.exception("Unexpected image processing failure for {}/{}", source.stream, source.entry_id)
            outcome = self._error_outcome(source, snapshot, str(error))
        self.metrics.observe(self.component, catalog.PROCESSING_MS.measure, (self._monotonic() - started) * 1000)
        await self._publish(outcome)

    def _error_outcome(self, source: RawMessage, snapshot: RoutingSnapshot, reason: str) -> Outcome:
        return Outcome(
            source, "error", reason=reason, routing_versions=snapshot.versions, completed_at_ms=self._wall_time_ms()
        )

    async def _fanout(self, targets: tuple[ModelTarget, ...], jpeg: bytes) -> tuple[ModelResult, ...]:
        results: dict[int, ModelResult] = {}
        remaining = iter(enumerate(targets))

        async def runner() -> None:
            for index, target in remaining:
                results[index] = await self._infer(target, jpeg)

        # Task creation and actual requests both remain bounded for arbitrary routers.
        async with asyncio.TaskGroup() as group:
            for _ in range(min(len(targets), self.settings.max_inferences)):
                group.create_task(runner())
        return tuple(results[index] for index in range(len(targets)))

    async def _infer(self, target: ModelTarget, jpeg: bytes) -> ModelResult:
        async with self._inference_slots:
            started = self._monotonic()
            try:
                result = await self._retry(lambda: self.inference.infer(target, jpeg))
            except Exception as error:  # noqa: BLE001 -- Each model failure is an explicit aggregate member.
                if not isinstance(error, (PermanentError, RetryableError)):
                    logger.exception("Unexpected inference failure for {}", target.model)
                result = ModelResult(target.model, target.version, "error", error=str(error))
            elapsed = (self._monotonic() - started) * 1000
            self.metrics.observe(target.model, catalog.INFERENCE_MS.measure, elapsed)
            self.metrics.increment(
                target.model, catalog.MODEL_RESULT.resolve("errors" if result.error else "completed")
            )
            return replace(result, elapsed_ms=elapsed)

    async def _publish(self, outcome: Outcome) -> None:
        key = outcome.source.stream, outcome.source.entry_id
        self._retained[key] = outcome
        started = self._monotonic()
        if not await self._retry(lambda: self.transport.commit(outcome)):
            raise OwnershipLost(f"Atomic publication ownership lost for {key!r}")
        self.metrics.observe(self.component, catalog.OUTCOME_WRITE_MS.measure, (self._monotonic() - started) * 1000)
        del self._retained[key]
        self._live.remove(key)
        self.metrics.increment(self.component, catalog.OUTCOME.resolve(outcome.status))

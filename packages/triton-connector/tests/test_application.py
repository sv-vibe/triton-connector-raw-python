"""Async orchestration verified against deterministic injected ports."""

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import pytest
from triton_connector.application.worker import Worker, WorkerSettings
from triton_connector.policy import MetadataStateRouter, RouteRule, StateStore, StaticRouter
from triton_contracts.errors import OwnershipLost, PermanentError, RetryableError
from triton_contracts.events import (
    BasicImageEvent,
    ImageSource,
    JpegBytes,
    MessageRef,
    ModelResult,
    ModelTarget,
    Outcome,
    RawMessage,
    StateUpdate,
)


@dataclass
class MemoryTransport:
    messages: Sequence[RawMessage] = ()
    pending: Sequence[RawMessage] = ()
    outcomes: list[Outcome] = field(default_factory=list)
    fetched: list[MessageRef] = field(default_factory=list)
    lifecycle: list[str] = field(default_factory=list)
    commit_failures: int = 0
    on_commit: Callable[[], None] = lambda: None

    async def start(self) -> None:
        self.lifecycle.append("start")

    async def read(self, count: int, block_ms: int) -> Sequence[RawMessage]:
        del count, block_ms
        messages, self.messages = self.messages, ()
        await asyncio.sleep(0.001)
        return messages

    async def recover(self, count: int) -> Sequence[RawMessage]:
        del count
        messages, self.pending = self.pending, ()
        self.lifecycle.append("recover")
        return messages

    async def fetch(self, reference: MessageRef) -> RawMessage | None:
        self.fetched.append(reference)
        return RAW_BY_ID[reference.entry_id]

    async def commit(self, outcome: Outcome) -> bool:
        if self.commit_failures:
            self.commit_failures -= 1
            raise RetryableError("publish unavailable")
        self.outcomes.append(outcome)
        self.on_commit()
        return True

    async def heartbeat(self) -> None:
        self.lifecycle.append("heartbeat")

    async def close(self) -> None:
        self.lifecycle.append("close")


class MemoryState:
    def __init__(self, lifecycle: list[str]) -> None:
        self.lifecycle = lifecycle

    async def bootstrap(self) -> Sequence[StateUpdate]:
        self.lifecycle.append("bootstrap")
        return ()

    async def poll(self, block_ms: int) -> Sequence[StateUpdate]:
        del block_ms
        await asyncio.sleep(0.005)
        return ()

    async def close(self) -> None:
        self.lifecycle.append("state_close")


class Decoder:
    def decode(self, message: RawMessage) -> BasicImageEvent:
        if b"jpeg" not in message.fields:
            raise PermanentError("missing JPEG")
        return BasicImageEvent(JpegBytes(message.fields[b"jpeg"]), timestamp_ms=int(message.fields.get(b"ts", b"0")))


class Loader:
    async def load(self, source: ImageSource) -> bytes:
        if not isinstance(source, JpegBytes):
            raise PermanentError("not a byte image")
        return source.data


class Client:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.active = 0
        self.maximum_active = 0

    async def infer(self, target: ModelTarget, jpeg: bytes) -> ModelResult:
        assert jpeg
        self.calls.append(target.model)
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        try:
            await asyncio.sleep(0.001)
            if target.model == "retry" and self.calls.count("retry") == 1:
                raise RetryableError("try again")
            if target.model == "bad":
                raise PermanentError("bad model")
            return ModelResult(target.model, target.version, "detection", ({"label": target.model},))
        finally:
            self.active -= 1


class Recorder:
    def __init__(self) -> None:
        self.values: list[tuple[str, str, float]] = []

    def increment(self, component: str, measure: str, value: float = 1.0) -> None:
        self.values.append((component, measure, value))

    def gauge(self, component: str, measure: str, value: float) -> None:
        self.values.append((component, measure, value))

    def observe(self, component: str, measure: str, value: float) -> None:
        self.values.append((component, measure, value))


RAW_BY_ID: dict[str, RawMessage] = {}


def raw(number: int, *, missing: bool = False, timestamp: int = 1_000_000) -> RawMessage:
    fields = {b"opaque\xff": b"\x00\xff", b"ts": str(timestamp).encode()}
    if not missing:
        fields[b"jpeg"] = b"original-jpeg"
    message = RawMessage("images", f"1000000-{number}", fields)
    RAW_BY_ID[message.entry_id] = message
    return message


def worker(
    transport: MemoryTransport, *, targets: tuple[ModelTarget, ...] = (ModelTarget("ok"),), **settings: float
) -> tuple[Worker, Client, Recorder]:
    client, recorder = Client(), Recorder()
    instance = Worker(
        transport=transport,
        state_source=MemoryState(transport.lifecycle),
        event_adapter=Decoder(),
        image_loader=Loader(),
        inference=client,
        router=StaticRouter(targets),
        metrics=recorder,
        settings=WorkerSettings(retry_backoff_s=0.001, **settings),
        wall_time_ms=lambda: 1_000_100,
    )
    return instance, client, recorder


async def test_bootstrap_recover_dedup_fanout_retry_and_raw_preservation() -> None:
    message = raw(1)
    transport = MemoryTransport(messages=[message], pending=[message])
    instance, client, recorder = worker(transport, targets=(ModelTarget("retry"), ModelTarget("bad")), max_inferences=1)
    transport.on_commit = instance.request_stop
    await asyncio.wait_for(instance.run(), 2)
    assert transport.lifecycle[0] == "start"
    assert transport.lifecycle.index("bootstrap") < transport.lifecycle.index("recover")
    assert len(transport.outcomes) == 1
    outcome = transport.outcomes[0]
    assert outcome.status == "partial"
    assert [result.error for result in outcome.results] == [None, "bad model"]
    assert outcome.source.fields == message.fields
    assert outcome.source.fields[b"opaque\xff"] == b"\x00\xff"
    assert client.calls.count("retry") == 2
    assert client.calls.count("bad") == 1
    assert client.maximum_active == 1
    assert transport.fetched
    assert "close" in transport.lifecycle
    assert "state_close" in transport.lifecycle
    assert ("worker", "image_age_ms", 100.0) in recorder.values


@pytest.mark.parametrize(
    ("missing", "targets", "status", "reason"),
    [
        (True, (ModelTarget("ok"),), "error", "missing JPEG"),
        (False, (), "skipped", "no_route"),
    ],
)
async def test_decode_errors_and_no_route_are_published(
    *, missing: bool, targets: tuple[ModelTarget, ...], status: str, reason: str
) -> None:
    transport = MemoryTransport(messages=[raw(2, missing=missing)])
    instance, client, _ = worker(transport, targets=targets)
    transport.on_commit = instance.request_stop
    await asyncio.wait_for(instance.run(), 2)
    assert transport.outcomes[0].status == status
    assert transport.outcomes[0].reason == reason
    assert not client.calls


async def test_publication_exhaustion_retains_outcome_and_pending_input() -> None:
    message = raw(3)
    transport = MemoryTransport(messages=[message], commit_failures=10)
    instance, client, _ = worker(transport, retry_attempts=2)
    with pytest.raises(RetryableError, match="publish unavailable"):
        await asyncio.wait_for(instance.run(), 2)
    assert not transport.outcomes
    assert client.calls == ["ok"]
    assert instance.retained_outcomes[0].source == message
    assert "close" in transport.lifecycle


async def test_global_inference_limit_and_shutdown_drain() -> None:
    transport = MemoryTransport(messages=[raw(number) for number in range(10, 16)])
    instance, client, _ = worker(transport, max_images=3, max_inferences=2)
    transport.on_commit = instance.request_stop
    await asyncio.wait_for(instance.run(), 2)
    assert len(transport.outcomes) == 6
    assert client.maximum_active <= 2


async def test_expired_and_capacity_inputs_emit_skips() -> None:
    transport = MemoryTransport(messages=[raw(20, timestamp=1), raw(21), raw(22)])
    instance, _, recorder = worker(transport, max_pending=1)
    transport.on_commit = lambda: instance.request_stop() if len(transport.outcomes) == 3 else None
    await asyncio.wait_for(instance.run(), 2)
    assert len(transport.outcomes) == 3
    assert [outcome.reason for outcome in transport.outcomes].count("capacity") == 2
    assert transport.outcomes[-1].status == "completed"
    assert sum(value for _, measure, value in recorder.values if measure == "skipped_capacity") == 2


async def test_ownership_heartbeats_run_during_startup_bootstrap() -> None:
    transport = MemoryTransport(messages=[raw(30)])
    instance, _, _ = worker(transport, heartbeat_s=0.001)

    class SlowBootstrap(MemoryState):
        async def bootstrap(self) -> Sequence[StateUpdate]:
            await asyncio.sleep(0.01)
            assert "heartbeat" in self.lifecycle
            return ()

    instance.state_source = SlowBootstrap(transport.lifecycle)
    transport.on_commit = instance.request_stop
    await asyncio.wait_for(instance.run(), 2)


async def test_ownership_loss_during_drain_is_propagated() -> None:
    lose = asyncio.Event()

    class LeaseTransport(MemoryTransport):
        async def heartbeat(self) -> None:
            await lose.wait()
            raise OwnershipLost("lease lost while draining")

    transport = LeaseTransport(messages=[raw(31), raw(32)])
    instance, _, _ = worker(transport, max_images=1)

    def stop_and_lose_lease() -> None:
        instance.request_stop()
        lose.set()

    transport.on_commit = stop_and_lose_lease
    with pytest.raises(OwnershipLost, match="lease lost"):
        await asyncio.wait_for(instance.run(), 2)


async def test_queued_expiry_is_published_while_inference_is_blocked() -> None:
    now = [1_000_000]
    blocked = asyncio.Event()

    class BlockedClient(Client):
        async def infer(self, target: ModelTarget, jpeg: bytes) -> ModelResult:
            blocked.set()
            await asyncio.Event().wait()
            return await super().infer(target, jpeg)

    transport = MemoryTransport(messages=[raw(40), raw(41)])
    instance, _, _ = worker(transport, max_images=1, max_wait_ms=20, drain_timeout_s=0.005)
    instance.inference = BlockedClient()
    instance._wall_time_ms = lambda: now[0]
    transport.on_commit = instance.request_stop
    running = asyncio.create_task(instance.run())
    await asyncio.wait_for(blocked.wait(), 1)
    now[0] += 20
    await asyncio.wait_for(running, 2)
    assert len(transport.outcomes) == 1
    assert transport.outcomes[0].reason == "expired"
    assert transport.outcomes[0].source.entry_id == "1000000-41"


async def test_state_route_snapshot_is_stable_across_inference_retries() -> None:
    update = asyncio.Event()
    updated = asyncio.Event()
    transport = MemoryTransport(messages=[raw(50)])
    instance, _, _ = worker(transport)

    class UpdatingState(MemoryState):
        async def bootstrap(self) -> Sequence[StateUpdate]:
            return [StateUpdate("state", "1-0", "camera", {"models": ["retry"]})]

        async def poll(self, block_ms: int) -> Sequence[StateUpdate]:
            del block_ms
            await update.wait()
            updated.set()
            update.clear()
            return [StateUpdate("state", "2-0", "camera", {"models": ["new"]})]

    class CameraDecoder(Decoder):
        def decode(self, message: RawMessage) -> BasicImageEvent:
            event = super().decode(message)
            return BasicImageEvent(event.image_source, {"camera_id": "camera"}, event.timestamp_ms)

    class UpdatingClient(Client):
        async def infer(self, target: ModelTarget, jpeg: bytes) -> ModelResult:
            if not self.calls:
                update.set()
                await updated.wait()
            return await super().infer(target, jpeg)

    client = UpdatingClient()
    instance.state_source = UpdatingState(transport.lifecycle)
    instance.event_adapter = CameraDecoder()
    instance.inference = client
    instance.router = MetadataStateRouter(
        RouteRule(state_stream="state", require_state=True),
        {"retry": ModelTarget("retry"), "new": ModelTarget("new")},
    )
    transport.on_commit = instance.request_stop
    await asyncio.wait_for(instance.run(), 2)
    assert client.calls == ["retry", "retry"]
    assert transport.outcomes[0].routing_versions == {"state": "1-0"}


async def test_dispatch_age_uses_current_wall_clock_and_duration_uses_monotonic() -> None:
    now = [1_000_100]
    tick = [0.0]
    transport = MemoryTransport(messages=[raw(60), raw(61)])
    instance, _, recorder = worker(transport, max_images=1)

    class AdvancingClient(Client):
        async def infer(self, target: ModelTarget, jpeg: bytes) -> ModelResult:
            now[0] += 500
            tick[0] += 0.25
            return await super().infer(target, jpeg)

    instance.inference = AdvancingClient()
    instance._wall_time_ms = lambda: now[0]
    instance._monotonic = lambda: tick[0]
    transport.on_commit = lambda: instance.request_stop() if len(transport.outcomes) == 2 else None
    await asyncio.wait_for(instance.run(), 2)
    ages = [value for _, measure, value in recorder.values if measure == "image_age_ms"]
    assert ages == [100.0, 600.0]
    assert [outcome.results[0].elapsed_ms for outcome in transport.outcomes] == [250.0, 250.0]


async def test_state_capacity_failure_is_reported_and_resources_close() -> None:
    transport = MemoryTransport()
    instance, _, recorder = worker(transport)

    class ExcessState(MemoryState):
        async def bootstrap(self) -> Sequence[StateUpdate]:
            return [StateUpdate("state", "1-0", "one", {}), StateUpdate("state", "2-0", "two", {})]

    instance._state = StateStore(max_keys=1)
    instance.state_source = ExcessState(transport.lifecycle)
    with pytest.raises(PermanentError, match="capacity"):
        await asyncio.wait_for(instance.run(), 2)
    assert ("worker", "state_capacity_errors", 1.0) in recorder.values
    assert "close" in transport.lifecycle


async def test_unexpected_inference_error_is_explicit_and_never_retried() -> None:
    class CrashingClient(Client):
        async def infer(self, target: ModelTarget, jpeg: bytes) -> ModelResult:
            del jpeg
            self.calls.append(target.model)
            raise RuntimeError("SDK contract failed")

    transport = MemoryTransport(messages=[raw(70)])
    instance, _, _ = worker(transport)
    client = CrashingClient()
    instance.inference = client
    transport.on_commit = instance.request_stop
    await asyncio.wait_for(instance.run(), 2)
    assert client.calls == ["ok"]
    assert transport.outcomes[0].status == "error"
    assert transport.outcomes[0].results[0].error == "SDK contract failed"


async def test_image_loader_failure_preserves_original_message() -> None:
    class MissingFileLoader(Loader):
        async def load(self, source: ImageSource) -> bytes:
            del source
            raise FileNotFoundError("missing source file")

    message = raw(71)
    transport = MemoryTransport(messages=[message])
    instance, client, _ = worker(transport)
    instance.image_loader = MissingFileLoader()
    transport.on_commit = instance.request_stop
    await asyncio.wait_for(instance.run(), 2)
    assert transport.outcomes[0].status == "error"
    assert transport.outcomes[0].reason == "missing source file"
    assert transport.outcomes[0].source == message
    assert not client.calls


async def test_shutdown_interrupts_retry_backoff() -> None:
    attempted = asyncio.Event()

    class RetryClient(Client):
        async def infer(self, target: ModelTarget, jpeg: bytes) -> ModelResult:
            del jpeg
            self.calls.append(target.model)
            attempted.set()
            raise RetryableError("temporary outage")

    transport = MemoryTransport(messages=[raw(72)])
    instance, _, _ = worker(transport)
    instance.settings = WorkerSettings(retry_backoff_s=60, retry_max_backoff_s=60)
    client = RetryClient()
    instance.inference = client
    running = asyncio.create_task(instance.run())
    await asyncio.wait_for(attempted.wait(), 1)
    instance.request_stop()
    await asyncio.wait_for(running, 0.5)
    assert client.calls == ["ok"]
    assert transport.outcomes[0].results[0].error == "temporary outage"


async def test_shutdown_interrupts_stalled_state_bootstrap() -> None:
    started = asyncio.Event()

    class StalledState(MemoryState):
        async def bootstrap(self) -> Sequence[StateUpdate]:
            started.set()
            await asyncio.Event().wait()
            return ()

    transport = MemoryTransport()
    instance, _, _ = worker(transport, drain_timeout_s=0.01)
    instance.state_source = StalledState(transport.lifecycle)
    running = asyncio.create_task(instance.run())
    await asyncio.wait_for(started.wait(), 1)
    instance.request_stop()
    await asyncio.wait_for(running, 0.2)
    assert "close" in transport.lifecycle
    assert "state_close" in transport.lifecycle


async def test_extreme_producer_timestamp_is_terminal_per_image_error() -> None:
    message = raw(80, timestamp=10**400)
    transport = MemoryTransport(messages=[message])
    instance, _, _ = worker(transport)
    transport.on_commit = instance.request_stop
    await asyncio.wait_for(instance.run(), 1)
    assert transport.outcomes[0].status == "error"
    assert transport.outcomes[0].source == message

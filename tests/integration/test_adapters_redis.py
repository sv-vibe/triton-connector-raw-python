"""Real task-owned Redis tests, using an isolated UNIX socket and temporary directory."""

import asyncio
from pathlib import Path

import msgpack
import pytest
from redis.asyncio import Redis
from redis.exceptions import ResponseError
from triton_connector.adapters.events import OutcomeCodec
from triton_connector.adapters.redis import RedisMetricSink, RedisStateSource, RedisStreamTransport, binary_client
from triton_contracts.errors import OwnershipLost, PermanentError, RetryableError
from triton_contracts.events import Metric, Outcome, RawMessage, StateUpdate

pytestmark = pytest.mark.integration


async def test_router_custom_metrics_share_composed_publisher(
    redis_client: Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A configured router records into the same accumulator that reaches Redis."""
    import sys  # noqa: PLC0415 -- Test-local extension module.
    from types import ModuleType  # noqa: PLC0415
    from unittest.mock import AsyncMock, Mock  # noqa: PLC0415

    from triton_connector.bootstrap.composition import run_application  # noqa: PLC0415
    from triton_connector.bootstrap.config import AppSettings  # noqa: PLC0415
    from triton_contracts.events import ImageEvent, ModelTarget, RoutingSnapshot  # noqa: PLC0415
    from triton_contracts.ports import MetricsRecorder  # noqa: PLC0415

    class RecordingRouter:
        def __init__(self, metrics: MetricsRecorder) -> None:
            self.metrics = metrics
            self.calls = 0

        def route(self, event: ImageEvent, state: RoutingSnapshot) -> tuple[ModelTarget, ...]:
            del event, state
            self.calls += 1
            self.metrics.increment("router/custom", "decisions")
            self.metrics.gauge("router/custom", "last_decision", float(self.calls))
            self.metrics.observe("router/custom", "selection_ms", float(self.calls))
            return ()

    def factory(*, metrics: MetricsRecorder) -> RecordingRouter:
        return RecordingRouter(metrics)

    plugin = ModuleType("owned_router_metrics_plugin")
    monkeypatch.setattr(plugin, "create", factory, raising=False)
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    endpoint = Mock(get_inference_statistics=AsyncMock(return_value={"model_stats": []}), close=AsyncMock())
    monkeypatch.setattr("triton_connector.adapters.triton.create_grpc_client", lambda _: endpoint)
    settings = AppSettings.model_validate(
        {
            "redis_url": f"unix://{redis_client.connection_pool.connection_kwargs['path']}",
            "models": {"unused": {"name": "unused"}},
            "plugins": {"router": f"{plugin.__name__}:create"},
            "metrics": {"interval_s": 0.01, "pipeline_size": 2},
            "worker": {"read_block_ms": 10, "state_block_ms": 10, "drain_timeout_s": 1},
        }
    )
    for _ in range(2):
        await redis_client.xadd("images", {b"image_bytes": b"jpeg"})
    stop = asyncio.Event()
    task = asyncio.create_task(run_application(settings, install_signal_handlers=False, stop=stop))
    try:
        async with asyncio.timeout(5):
            while await redis_client.xlen("predictions") != 2:
                if task.done():
                    task.result()
                await asyncio.sleep(0.01)
    finally:
        stop.set()
        async with asyncio.timeout(5):
            await task
    rows = [fields for _, fields in await redis_client.xrange("metrics")]
    assert rows
    assert all(set(fields) == {b"component", b"measure", b"ts", b"value"} for fields in rows)
    custom = {
        fields[b"measure"].decode(): float(fields[b"value"])
        for fields in rows
        if fields[b"component"] == b"router/custom"
    }
    assert custom == {
        "decisions": 2,
        "last_decision": 2,
        "selection_ms_count": 2,
        "selection_ms_sum": 3,
        "selection_ms_p50": 1,
        "selection_ms_p95": 2,
        "selection_ms_p99": 2,
    }
    assert (await redis_client.xpending("images", settings.group))["pending"] == 0


def transport(client: Redis, consumer: str) -> RedisStreamTransport:
    return RedisStreamTransport(binary_client(client), "images", "results", "workers", consumer)


async def test_binary_atomic_delivery_retry_and_wrongtype_rollback(redis_client: Redis) -> None:
    worker = transport(redis_client, "a")
    await worker.start()
    fields = {b"image_bytes": b"\xff\xd8\x00", b"\xff": b"\x00\xff"}
    await redis_client.xadd("images", fields)
    message = (await worker.read(10, 0))[0]
    await redis_client.set("results", b"wrong type")
    with pytest.raises(ResponseError):
        await worker.commit(Outcome(message, "completed"))
    assert (await redis_client.xpending("images", "workers"))["pending"] == 1
    await redis_client.delete("results")
    assert await worker.commit(Outcome(message, "completed"))
    assert await worker.commit(Outcome(message, "completed"))
    assert await redis_client.xlen("results") == 1
    row = (await redis_client.xrange("results"))[0][1]
    assert set(row) == {b"data"}
    assert OutcomeCodec.decode(row[b"data"]).source.fields == fields
    assert (await redis_client.xpending("images", "workers"))["pending"] == 0
    await worker.close()


async def test_live_owner_never_stolen_and_dead_owner_recovered_once(redis_client: Redis) -> None:
    old, new = transport(redis_client, "old"), transport(redis_client, "new")
    await old.start()
    await new.start()
    for i in range(7):
        await redis_client.xadd("images", {b"image_bytes": str(i).encode()})
    originals = await old.read(10, 0)
    assert len(originals) == 7
    await redis_client.xclaim(
        "images", "workers", "old", 0, [message.entry_id for message in originals], idle=1_800_001
    )
    assert not await new.recover(2)
    await old.close()
    recovered = []
    while batch := await new.recover(2):
        recovered.extend(batch)
    assert {message.entry_id for message in recovered} == {message.entry_id for message in originals}
    assert len(recovered) == 7
    assert not await new.recover(2)
    with pytest.raises(OwnershipLost):
        await old.commit(Outcome(originals[0], "completed"))
    for message in recovered:
        assert await new.commit(Outcome(message, "completed"))
    await new.close()


async def test_same_consumer_session_fencing_and_own_pending_pagination(redis_client: Redis) -> None:
    old = transport(redis_client, "same")
    await old.start()
    for _ in range(5):
        await redis_client.xadd("images", {b"image_bytes": b"jpeg"})
    original = await old.read(10, 0)
    with pytest.raises(OwnershipLost):
        await transport(redis_client, "same").start()
    await redis_client.delete(old.lease_key)
    restarted = transport(redis_client, "same")
    await restarted.start()
    recovered = []
    while batch := await restarted.recover(2):
        recovered.extend(batch)
    assert len(recovered) == len(original) == 5
    with pytest.raises(OwnershipLost):
        await old.heartbeat()
    await old.close()
    await restarted.heartbeat()
    assert not await restarted.recover(2)
    await restarted.close()


async def test_independent_state_replay_latest_keys_and_metric_fields(redis_client: Redis) -> None:
    for value in range(5):
        await redis_client.xadd("routing", {b"key": b"camera", b"value": msgpack.packb({"models": [str(value)]})})
    source_a = RedisStateSource(binary_client(redis_client), ["routing"], page_size=2)
    source_b = RedisStateSource(binary_client(redis_client), ["routing"], page_size=2)
    assert (await source_a.bootstrap())[0].value == {"models": ["4"]}
    assert (await source_b.bootstrap())[0].value == {"models": ["4"]}
    await redis_client.xadd("routing", {b"key": b"camera", b"value": msgpack.packb(None)})
    assert (await source_a.poll(0))[0].value is None
    assert (await source_b.poll(0))[0].value is None
    sink = RedisMetricSink(binary_client(redis_client), "metrics")
    await sink.write([Metric("worker", "rss_bytes", 1_800_000_000_000, 123.5)])
    fields = (await redis_client.xrange("metrics"))[0][1]
    assert set(fields) == {b"component", b"measure", b"ts", b"value"}
    assert int(fields[b"ts"]) == 1_800_000_000_000
    assert float(fields[b"value"]) == 123.5


async def test_state_replay_capacity_is_explicit_and_custom_decoder_supported(redis_client: Redis) -> None:
    class Decoder:
        def decode(self, message: RawMessage) -> StateUpdate:
            return StateUpdate(
                message.stream, message.entry_id, message.fields[b"domain_key"].decode(), {"custom": True}
            )

    for key in (b"a", b"b"):
        await redis_client.xadd("custom", {b"domain_key": key})
    source = RedisStateSource(binary_client(redis_client), ["custom"], decoder=Decoder())
    assert len(await source.bootstrap()) == 2
    source = RedisStateSource(binary_client(redis_client), ["custom"], decoder=Decoder(), max_keys=1)
    with pytest.raises(PermanentError, match="max_keys"):
        await source.bootstrap()


async def test_composed_worker_routes_bytes_and_paths_with_metrics(
    redis_client: Redis,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock, Mock  # noqa: PLC0415 -- Keep test-local fake boundary explicit.

    import numpy as np  # noqa: PLC0415
    from triton_connector.bootstrap.composition import run_application  # noqa: PLC0415
    from triton_connector.bootstrap.config import AppSettings  # noqa: PLC0415

    endpoint = Mock()
    endpoint.get_model_metadata = AsyncMock(
        return_value={
            "name": "served",
            "versions": ["1"],
            "inputs": [{"name": "INPUT_IMAGE", "datatype": "UINT8", "shape": [-1]}],
            "outputs": [{"name": "OUTPUT_DETECTIONS", "datatype": "FP32", "shape": [-1, 6]}],
        }
    )
    endpoint.get_model_config = AsyncMock(return_value={"config": {"max_batch_size": 0}})
    endpoint.get_inference_statistics = AsyncMock(return_value={"model_stats": []})
    endpoint.close = AsyncMock()
    response = Mock()
    response.get_response.return_value = {"model_name": "served", "model_version": "1"}
    response.as_numpy.return_value = np.array([[1, 2, 3, 4, 0.9, 0]], dtype=np.float32)
    endpoint.infer = AsyncMock(return_value=response)
    monkeypatch.setattr("triton_connector.adapters.triton.create_grpc_client", lambda _: endpoint)
    socket_path = redis_client.connection_pool.connection_kwargs["path"]
    settings = AppSettings.model_validate(
        {
            "redis_url": f"unix://{socket_path}",
            "models": {"alias": {"name": "served", "version": "1"}},
            "routing": {"state_stream": "routing", "require_state": True},
            "side_streams": ["routing"],
            "metrics": {"interval_s": 0.01},
            "worker": {"read_block_ms": 10, "state_block_ms": 10, "drain_timeout_s": 1},
        }
    )
    await redis_client.xadd("routing", {b"key": b"camera", b"value": msgpack.packb({"models": ["alias"]})})
    image = tmp_path / "image.jpg"
    image.write_bytes(b"jpeg-file")
    originals = [
        {b"image_bytes": b"jpeg-bytes", b"metadata": msgpack.packb({"camera_id": "camera"}), b"\xff": b"\x00"},
        {b"image_path": str(image).encode(), b"metadata": msgpack.packb({"camera_id": "camera"}), b"opaque": b"extra"},
    ]
    for fields in originals:
        await redis_client.xadd("images", fields)
    stop = asyncio.Event()
    task = asyncio.create_task(run_application(settings, install_signal_handlers=False, stop=stop))
    try:
        async with asyncio.timeout(5):
            while await redis_client.xlen("predictions") < len(originals):
                if task.done():
                    task.result()
                await asyncio.sleep(0.01)
        stop.set()
        await asyncio.wait_for(task, timeout=3)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    outcomes = [OutcomeCodec.decode(fields[b"data"]) for _, fields in await redis_client.xrange("predictions")]
    assert all(outcome.status == "completed" for outcome in outcomes)
    assert [outcome.source.fields for outcome in outcomes] == originals
    assert all(outcome.results[0].model == "served" for outcome in outcomes)
    assert all(outcome.routing_versions.get("routing") for outcome in outcomes)
    assert (await redis_client.xpending("images", settings.group))["pending"] == 0
    assert endpoint.infer.await_count == 2
    endpoint.close.assert_awaited_once()
    metrics = await redis_client.xrange("metrics")
    assert metrics
    assert all(set(fields) == {b"component", b"measure", b"ts", b"value"} for _, fields in metrics)
    assert any(fields[b"measure"] == b"completed" for _, fields in metrics)


async def test_state_bootstrap_retry_does_not_lose_earlier_pages(
    redis_client: Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from triton_contracts.errors import RetryableError  # noqa: PLC0415

    for key in (b"a", b"b", b"c"):
        await redis_client.xadd("state", {b"key": key, b"value": msgpack.packb({"key": key})})
    source = RedisStateSource(binary_client(redis_client), ["state"], page_size=1)
    original = source.command
    page = 0

    async def intermittent(*args: object, **options: object) -> object:
        nonlocal page
        if args[0] == "XRANGE":
            page += 1
            if page == 2:
                raise RetryableError("connection lost between replay pages")
        return await original(*args, **options)

    monkeypatch.setattr(source, "command", intermittent)
    with pytest.raises(RetryableError):
        await source.bootstrap()
    assert {update.key for update in await source.bootstrap()} == {"a", "b", "c"}


async def test_pending_recovery_retry_returns_every_unpublished_record(
    redis_client: Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from redis.exceptions import ConnectionError as ConnectionLost  # noqa: PLC0415
    from triton_contracts.errors import RetryableError  # noqa: PLC0415

    old = transport(redis_client, "same")
    await old.start()
    for index in range(3):
        await redis_client.xadd("images", {b"image_bytes": str(index).encode()})
    original = await old.read(3, 0)
    await old.close()
    restarted = transport(redis_client, "same")
    await restarted.start()
    command = restarted.client.execute_command
    calls = 0

    async def intermittent(*args: object, **options: object) -> object:
        nonlocal calls
        if args[0] == "EVAL" and "XRANGE" in str(args[1]):
            calls += 1
            if calls == 2:
                raise ConnectionLost("lost connection during pending replay")
        return await command(*args, **options)

    monkeypatch.setattr(restarted.client, "execute_command", intermittent)
    with pytest.raises(RetryableError):
        await restarted.recover(3)
    recovered = await restarted.recover(3)
    assert {message.entry_id for message in recovered} == {message.entry_id for message in original}
    for message in recovered:
        await restarted.commit(Outcome(message, "completed"))
    assert (await redis_client.xpending("images", "workers"))["pending"] == 0
    await restarted.close()


async def test_recovery_does_not_resurrect_concurrently_committed_input(
    redis_client: Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = transport(redis_client, "same")
    await old.start()
    for index in range(3):
        await redis_client.xadd("images", {b"image_bytes": str(index).encode()})
    messages = await old.read(3, 0)
    await old.close()
    restarted = transport(redis_client, "same")
    await restarted.start()
    restarted._accept([messages[1]])
    command = restarted.client.execute_command
    committed = False

    async def concurrent(*args: object, **options: object) -> object:
        nonlocal committed
        is_fetch = args[0] == "XRANGE" or (args[0] == "EVAL" and "XRANGE" in str(args[1]))
        if is_fetch and not committed:
            committed = True
            await restarted.commit(Outcome(messages[1], "completed"))
        return await command(*args, **options)

    monkeypatch.setattr(restarted.client, "execute_command", concurrent)
    recovered = await restarted.recover(3)
    assert [message.entry_id for message in recovered] == [messages[0].entry_id, messages[2].entry_id]
    assert await redis_client.xlen("results") == 1
    await restarted.close()


async def test_commit_retry_after_lost_response_is_success_without_duplicate_output(
    redis_client: Redis,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from redis.exceptions import ConnectionError as ConnectionLost  # noqa: PLC0415
    from triton_contracts.errors import RetryableError  # noqa: PLC0415

    worker = transport(redis_client, "ack-retry")
    await worker.start()
    await redis_client.xadd("images", {b"image_bytes": b"jpeg"})
    message = (await worker.read(1, 0))[0]
    command = worker.client.execute_command
    failed = False

    async def lose_response(*args: object, **options: object) -> object:
        nonlocal failed
        result = await command(*args, **options)
        if args[0] == "EVAL" and "XADD" in str(args[1]) and not failed:
            failed = True
            raise ConnectionLost("commit executed but response lost")
        return result

    monkeypatch.setattr(worker.client, "execute_command", lose_response)
    outcome = Outcome(message, "completed")
    with pytest.raises(RetryableError):
        await worker.commit(outcome)
    assert await worker.commit(outcome)
    assert await redis_client.xlen("results") == 1
    assert (await redis_client.xpending("images", "workers"))["pending"] == 0
    await worker.close()


async def test_metric_pipeline_preserves_many_entries_and_recovers_after_wrongtype(redis_client: Redis) -> None:
    sink = RedisMetricSink(binary_client(redis_client), "pipeline-metrics", pipeline_size=7)
    metrics = [Metric("worker", "duration", 1_800_000_000_000 + index, float(index)) for index in range(31)]
    await redis_client.set("pipeline-metrics", "wrong type")
    with pytest.raises(RetryableError, match="WRONGTYPE"):
        await sink.write(metrics)
    await redis_client.delete("pipeline-metrics")
    await sink.write(metrics)
    rows = await redis_client.xrange("pipeline-metrics")
    assert len(rows) == len(metrics)
    assert [float(fields[b"value"]) for _, fields in rows] == [metric.value for metric in metrics]
    assert all(set(fields) == {b"component", b"measure", b"ts", b"value"} for _, fields in rows)

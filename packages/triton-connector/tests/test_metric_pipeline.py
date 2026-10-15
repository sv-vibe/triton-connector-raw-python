from typing import TYPE_CHECKING

import pytest
from redis.exceptions import ResponseError
from triton_connector.adapters.redis import RedisMetricSink, binary_client
from triton_contracts.errors import RetryableError
from triton_contracts.events import Metric

if TYPE_CHECKING:
    from collections.abc import Sequence


class Pipeline:
    def __init__(self, owner: "Client") -> None:
        self.owner = owner
        self.commands: list[tuple[object, ...]] = []
        self.reset_called = False

    def execute_command(self, *args: object) -> "Pipeline":
        self.commands.append(args)
        return self

    async def execute(self) -> object:
        self.owner.writes.append(self.commands)
        if self.owner.fail:
            raise ResponseError("WRONGTYPE")
        return [b"1-0"] * len(self.commands)

    async def reset(self) -> None:
        self.reset_called = True


class Client:
    fail = False

    def __init__(self) -> None:
        self.pipelines: list[Pipeline] = []
        self.writes: list[Sequence[tuple[object, ...]]] = []

    def pipeline(self, *, transaction: bool) -> Pipeline:
        assert transaction is False
        pipeline = Pipeline(self)
        self.pipelines.append(pipeline)
        return pipeline


async def test_metric_pipeline_bounds_roundtrips_and_preserves_order_and_fields() -> None:
    client = Client()
    sink = RedisMetricSink(binary_client(client), "metrics", pipeline_size=2)
    metrics = [Metric("worker", "latency", i, float(i)) for i in range(5)]
    await sink.write(metrics)
    assert [len(chunk) for chunk in client.writes] == [2, 2, 1]
    assert [command for chunk in client.writes for command in chunk] == [
        ("XADD", "metrics", "*", "component", "worker", "measure", "latency", "ts", i, "value", repr(float(i)))
        for i in range(5)
    ]
    assert all(pipeline.reset_called for pipeline in client.pipelines)
    await sink.write([])
    assert len(client.pipelines) == 3


async def test_metric_pipeline_failure_propagates_and_releases_connection() -> None:
    client = Client()
    client.fail = True
    sink = RedisMetricSink(binary_client(client), "metrics", pipeline_size=2)
    with pytest.raises(RetryableError, match="WRONGTYPE"):
        await sink.write([Metric("worker", "count", i, 1.0) for i in range(5)])
    assert len(client.writes) == 1
    assert client.pipelines[0].reset_called


def test_metric_pipeline_rejects_unbounded_configuration() -> None:
    with pytest.raises(ValueError, match="positive"):
        RedisMetricSink(binary_client(Client()), "metrics", pipeline_size=0)

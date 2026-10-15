"""Async Redis boundary for independent single-image benchmark requests."""

from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Protocol

from pydantic import JsonValue
from triton_contracts.events import Outcome

from triton_deploy_tools._optional import sdk
from triton_deploy_tools.benchmarks.performance_models import PerformanceConfig

type ResourceObserver = Callable[[], Awaitable[Mapping[str, JsonValue]]]


class PerformanceTransport(Protocol):
    """Independent producer/collector connections; ownership lasts for one run."""

    async def open(self) -> None:
        """Position the output cursor before producing images."""
        ...

    async def publish(self, image: bytes, name: str, request_id: str) -> str:
        """Append exactly one encoded image and return its source entry ID."""
        ...

    async def receive(self) -> list[Outcome]:
        """Receive a bounded collection of terminal image outcomes."""
        ...

    async def close(self) -> None:
        """Release both owned connections even after cancellation."""
        ...


class RedisPerformanceTransport:
    """Binary-safe Redis I/O; opaque redis-py return types stay at this boundary."""

    def __init__(self, config: PerformanceConfig) -> None:
        """Create separate clients so collection cannot serialize image ingress."""
        self._config = config
        redis = sdk("redis.asyncio", "pipeline")
        options = {
            "decode_responses": False,
            "socket_timeout": config.socket_timeout_s,
            "socket_connect_timeout": config.socket_timeout_s,
        }
        self._producer: Any = redis.Redis.from_url(config.redis_url, **options)
        self._collector: Any = redis.Redis.from_url(config.redis_url, **options)
        self._cursor = "0-0"

    async def open(self) -> None:
        """Skip historical output without creating or sharing consumer groups."""
        last: Any = await self._collector.xrevrange(self._config.output_stream, count=1)
        if last:
            self._cursor = _entry_id(last[0][0])

    async def publish(self, image: bytes, name: str, request_id: str) -> str:
        """Preserve the worker's existing one-image input schema."""
        raw: Any = await self._producer.xadd(
            self._config.input_stream,
            {
                b"image_bytes": image,
                b"image_name": name.encode(),
                b"request_id": request_id.encode(),
                b"model_name": self._config.model_name.encode(),
            },
        )
        return _entry_id(raw)

    async def receive(self) -> list[Outcome]:
        """Read with a private cursor; no destructive acknowledgment is needed."""
        from triton_connector.api import decode_outcome  # noqa: PLC0415 - optional pipeline dependency.

        messages: Any = await self._collector.xread(
            {self._config.output_stream: self._cursor},
            count=self._config.max_outstanding,
            block=self._config.read_block_ms,
        )
        outcomes: list[Outcome] = []
        for _stream, entries in messages:
            for entry_id, fields in entries:
                self._cursor = _entry_id(entry_id)
                payload = fields.get(b"data")
                if not isinstance(payload, bytes):
                    raise TypeError("Benchmark result has no MessagePack data field")
                outcomes.append(decode_outcome(payload))
        return outcomes

    async def close(self) -> None:
        """Close both independently owned Redis pools."""
        try:
            await self._producer.aclose()
        finally:
            await self._collector.aclose()


def _entry_id(raw: object) -> str:
    if isinstance(raw, bytes):
        return raw.decode()
    if isinstance(raw, str):
        return raw
    raise TypeError("Redis stream entry ID must be bytes or str")

"""Redis Streams effects with session leases and atomic terminal delivery."""

import asyncio
from collections.abc import Iterable, Sequence
from typing import Protocol, Self, cast
from uuid import uuid4

from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import RedisError, ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError
from triton_contracts.errors import OwnershipLost, PermanentError, RetryableError
from triton_contracts.events import MessageRef, Metric, Outcome, RawMessage, StateUpdate

from triton_connector.adapters.events import OutcomeCodec, mapping_value, unpack_value


class RedisPipeline(Protocol):
    """Typed nontransactional pipeline boundary; buffers commands until execute."""

    def execute_command(self, *args: object) -> Self:
        """Queue one command without network IO."""
        ...

    async def execute(self) -> object:
        """Send queued commands, raising on any Redis error."""
        ...

    async def reset(self) -> None:
        """Release pipeline buffers and connection, including after cancellation."""
        ...


class RedisClient(Protocol):
    """Small typed boundary around redis-py's heterogeneous command responses."""

    async def execute_command(self, *args: object, **options: object) -> object:
        """Execute one Redis command with binary responses."""
        ...

    def pipeline(self, *, transaction: bool) -> RedisPipeline:
        """Create an independently owned command pipeline."""
        del transaction
        raise NotImplementedError

    async def aclose(self) -> None:
        """Close an owned client."""
        ...


def binary_client(client: object) -> RedisClient:
    """Adapt the opaque Redis SDK at composition time."""
    return cast("RedisClient", client)


def _items(value: object) -> Sequence[object]:
    if not isinstance(value, (list, tuple)):
        raise PermanentError("unexpected Redis sequence response; disable decode_responses")
    return cast("Sequence[object]", value)


def _text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value
    raise PermanentError("unexpected Redis text response")


def _fields(value: object) -> dict[bytes, bytes]:
    pairs: Iterable[tuple[object, object]]
    if isinstance(value, dict):
        pairs = cast("dict[object, object]", value).items()
    else:
        items = _items(value)
        pairs = zip(items[::2], items[1::2], strict=True)
    result: dict[bytes, bytes] = {}
    for key, item in pairs:
        if not isinstance(key, bytes) or not isinstance(item, bytes):
            raise PermanentError("Redis must use decode_responses=False")
        result[key] = item
    return result


def _messages(stream: str, rows: object) -> list[RawMessage]:
    result: list[RawMessage] = []
    for row in _items(rows):
        entry = _items(row)
        result.append(RawMessage(stream, _text(entry[0]), _fields(entry[1])))
    return result


class _RedisBoundary:
    def __init__(self, client: RedisClient, *, own_client: bool = False) -> None:
        """Configure bounded behavior and explicit resource ownership."""
        self.client = client
        self.own_client = own_client

    async def command(self, *args: object, **options: object) -> object:
        try:
            return await self.client.execute_command(*args, **options)
        except (RedisConnectionError, RedisTimeoutError) as error:
            raise RetryableError(str(error)) from error

    async def close(self) -> None:
        """Release an explicitly owned connection pool."""
        if self.own_client:
            await self.client.aclose()


_HEARTBEAT = """
if redis.call('GET',KEYS[1]) ~= ARGV[1] then return 0 end
return redis.call('PEXPIRE',KEYS[1],ARGV[2])
"""
_RELEASE = """
if redis.call('GET',KEYS[1]) == ARGV[1] then return redis.call('DEL',KEYS[1]) end
return 0
"""
_COMMIT = """
if redis.call('GET',KEYS[1]) ~= ARGV[1] then return -1 end
local p = redis.call('XPENDING',KEYS[2],ARGV[2],ARGV[4],ARGV[4],1)
if #p == 0 then return 0 end
if p[1][2] ~= ARGV[3] then return -1 end
redis.call('XADD',KEYS[3],'*',ARGV[5],ARGV[6])
redis.call('XACK',KEYS[2],ARGV[2],ARGV[4])
return 1
"""
_CLAIM = """
if redis.call('GET',KEYS[1]) ~= ARGV[1] then return {} end
if redis.call('EXISTS',KEYS[3]) == 1 then return {} end
local p = redis.call('XPENDING',KEYS[2],ARGV[2],ARGV[4],ARGV[4],1)
if #p == 0 or p[1][2] ~= ARGV[5] then return {} end
return redis.call('XCLAIM',KEYS[2],ARGV[2],ARGV[3],0,ARGV[4])
"""

_PENDING_PAYLOAD_MISSING = -2
_OWN_PENDING = """
if redis.call('GET',KEYS[1]) ~= ARGV[1] then return -1 end
local p = redis.call('XPENDING',KEYS[2],ARGV[2],ARGV[4],ARGV[4],1)
if #p == 0 or p[1][2] ~= ARGV[3] then return {} end
local rows = redis.call('XRANGE',KEYS[2],ARGV[4],ARGV[4])
if #rows == 0 then return -2 end
return rows
"""


class RedisStreamTransport(_RedisBoundary):
    """Own a consumer session; pending age alone never permits stealing work."""

    def __init__(  # noqa: PLR0913 - explicit transport identity and ownership configuration
        self,
        client: RedisClient,
        input_stream: str,
        output_stream: str,
        group: str,
        consumer: str,
        *,
        lease_ttl_ms: int = 30_000,
        result_field: str = "data",
        own_client: bool = False,
    ) -> None:
        """Configure bounded behavior and explicit resource ownership."""
        super().__init__(client, own_client=own_client)
        if lease_ttl_ms <= 0:
            raise ValueError("lease_ttl_ms must be positive")
        self.input_stream = input_stream
        self.output_stream = output_stream
        self.group = group
        self.consumer = consumer
        self.lease_ttl_ms = lease_ttl_ms
        self.result_field = result_field
        self.session = uuid4().hex
        self.lease_prefix = f"{input_stream}:{group}:owner:"
        self.lease_key = self.lease_prefix + consumer
        self._delivered: set[str] = set()
        self._recovery_cursor = "-"

    async def start(self) -> None:
        """Acquire an exclusive consumer lease and preserve existing group state."""
        acquired = await self.command("SET", self.lease_key, self.session, "NX", "PX", self.lease_ttl_ms)
        if acquired is None:
            raise OwnershipLost(f"consumer {self.consumer} already has a live owner")
        try:
            await self.command("XGROUP", "CREATE", self.input_stream, self.group, "0-0", "MKSTREAM")
        except ResponseError as error:
            if "BUSYGROUP" not in str(error):
                raise

    async def heartbeat(self) -> None:
        """Refresh only this session's lease, refusing a replacement session."""
        if await self.command("EVAL", _HEARTBEAT, 1, self.lease_key, self.session, self.lease_ttl_ms) != 1:
            raise OwnershipLost(f"consumer lease lost: {self.consumer}")

    def _accept(self, messages: Sequence[RawMessage]) -> list[RawMessage]:
        accepted = [message for message in messages if message.entry_id not in self._delivered]
        self._delivered.update(message.entry_id for message in accepted)
        return accepted

    async def read(self, count: int, block_ms: int) -> Sequence[RawMessage]:
        """Read fresh entries into this consumer's pending list."""
        await self.heartbeat()
        arguments: list[object] = ["XREADGROUP", "GROUP", self.group, self.consumer, "COUNT", count]
        if block_ms > 0:
            arguments.extend(["BLOCK", block_ms])
        arguments.extend(["STREAMS", self.input_stream, ">"])
        response = await self.command(*arguments)
        if response is None:
            return []
        messages: list[RawMessage] = []
        for stream_row in _items(response):
            stream = _items(stream_row)
            messages.extend(_messages(_text(stream[0]), stream[1]))
        return self._accept(messages)

    async def recover(self, count: int) -> Sequence[RawMessage]:
        """Scan finite pending pages; claim only absent owners, never old live work."""
        await self.heartbeat()
        cursor = self._recovery_cursor
        accepted: list[RawMessage] = []
        while len(accepted) < count:
            page_count = count - len(accepted)
            rows = _items(
                await self.command(
                    "XPENDING",
                    self.input_stream,
                    self.group,
                    cursor,
                    "+",
                    page_count,
                    parse_detail=True,
                )
            )
            if not rows:
                cursor = "-"
                break
            for row in rows:
                entry = (
                    (cast("dict[str, object]", row)["message_id"], cast("dict[str, object]", row)["consumer"])
                    if isinstance(row, dict)
                    else _items(row)
                )
                entry_id, owner = _text(entry[0]), _text(entry[1])
                cursor = "(" + entry_id
                if entry_id in self._delivered:
                    continue
                if owner == self.consumer:
                    response = await self.command(
                        "EVAL",
                        _OWN_PENDING,
                        2,
                        self.lease_key,
                        self.input_stream,
                        self.session,
                        self.group,
                        self.consumer,
                        entry_id,
                    )
                    if response == -1:
                        raise OwnershipLost("consumer session changed during pending recovery")
                    if response == _PENDING_PAYLOAD_MISSING:
                        raise PermanentError(f"pending input was deleted: {self.input_stream}/{entry_id}")
                    recovered = _messages(self.input_stream, response)
                else:
                    response = await self.command(
                        "EVAL",
                        _CLAIM,
                        3,
                        self.lease_key,
                        self.input_stream,
                        self.lease_prefix + owner,
                        self.session,
                        self.group,
                        self.consumer,
                        entry_id,
                        owner,
                    )
                    recovered = _messages(self.input_stream, response)
                accepted.extend(recovered)
            if len(rows) < page_count:
                cursor = "-"
                break
        # Commit local bookkeeping only when the complete batch reaches the caller.
        self._recovery_cursor = cursor
        return self._accept(accepted)

    async def fetch(self, reference: MessageRef) -> RawMessage | None:
        """Load the authoritative payload for a small queue reference."""
        messages = _messages(
            reference.stream,
            await self.command(
                "XRANGE",
                reference.stream,
                reference.entry_id,
                reference.entry_id,
            ),
        )
        return messages[0] if messages else None

    async def commit(self, outcome: Outcome) -> bool:
        """Publish and acknowledge atomically, checking session and pending owner."""
        if outcome.source.stream != self.input_stream:
            raise PermanentError("outcome belongs to another input stream")
        response = await self.command(
            "EVAL",
            _COMMIT,
            3,
            self.lease_key,
            self.input_stream,
            self.output_stream,
            self.session,
            self.group,
            self.consumer,
            outcome.source.entry_id,
            self.result_field,
            OutcomeCodec.encode(outcome),
        )
        if response == -1:
            raise OwnershipLost("terminal delivery rejected: consumer ownership changed")
        self._delivered.discard(outcome.source.entry_id)
        return response in (0, 1)

    async def close(self) -> None:
        """Release only this session's lease and explicitly owned client."""
        try:
            await self.command("EVAL", _RELEASE, 1, self.lease_key, self.session)
        finally:
            await super().close()


class StateDecoder(Protocol):
    """Application-specific side-stream decoding extension."""

    def decode(self, message: RawMessage) -> StateUpdate:
        """Interpret one side-state update."""
        ...


class DefaultStateDecoder:
    """Decode UTF-8 key and MessagePack value; nil represents a tombstone."""

    def decode(self, message: RawMessage) -> StateUpdate:
        """Validate the portable default state wire format."""
        try:
            key = message.fields[b"key"].decode("utf-8")
            value = unpack_value(message.fields[b"value"])
            decoded = None if value is None else mapping_value(value)
        except (KeyError, UnicodeDecodeError, ValueError) as error:
            raise PermanentError(f"invalid state update {message.stream}/{message.entry_id}") from error
        return StateUpdate(message.stream, message.entry_id, key, decoded)


class RedisStateSource(_RedisBoundary):
    """Independent replay and XREAD cursors broadcast every update to every worker."""

    def __init__(  # noqa: PLR0913 - replay bounds and decoder are independent configuration
        self,
        client: RedisClient,
        streams: Sequence[str],
        *,
        decoder: StateDecoder | None = None,
        page_size: int = 1000,
        max_keys: int = 100_000,
        own_client: bool = False,
    ) -> None:
        """Configure bounded behavior and explicit resource ownership."""
        super().__init__(client, own_client=own_client)
        self.streams = tuple(streams)
        self.decoder = decoder or DefaultStateDecoder()
        if page_size <= 0 or max_keys <= 0:
            raise ValueError("state bounds must be positive")
        self.page_size = page_size
        self.max_keys = max_keys
        self.cursors = dict.fromkeys(streams, "0-0")

    async def bootstrap(self) -> Sequence[StateUpdate]:
        """Replay retained entries through high-water marks captured before replay."""
        cursors = dict.fromkeys(self.streams, "0-0")
        high_water: dict[str, str] = {}
        for stream in self.streams:
            rows = _messages(stream, await self.command("XREVRANGE", stream, "+", "-", "COUNT", 1))
            high_water[stream] = rows[0].entry_id if rows else "0-0"
        latest: dict[tuple[str, str], StateUpdate] = {}
        for stream, high in high_water.items():
            while cursors[stream] != high:
                rows = _messages(
                    stream,
                    await self.command(
                        "XRANGE",
                        stream,
                        "(" + cursors[stream],
                        high,
                        "COUNT",
                        self.page_size,
                    ),
                )
                if not rows:
                    raise PermanentError(f"side-state replay gap before {stream}/{high}")
                for row in rows:
                    update = self.decoder.decode(row)
                    key = (update.stream, update.key)
                    if key not in latest and len(latest) >= self.max_keys:
                        raise PermanentError("side-state replay exceeds max_keys")
                    latest[key] = update
                cursors[stream] = rows[-1].entry_id
        self.cursors = cursors
        return list(latest.values())

    async def poll(self, block_ms: int) -> Sequence[StateUpdate]:
        """Read each retained stream independently from its last decoded entry."""
        if not self.streams:
            await asyncio.sleep(max(0, block_ms) / 1000)
            return []
        arguments: list[object] = ["XREAD", "COUNT", self.page_size]
        if block_ms > 0:
            arguments.extend(["BLOCK", block_ms])
        arguments.extend(["STREAMS", *self.streams, *(self.cursors[stream] for stream in self.streams)])
        response = await self.command(*arguments)
        updates: list[StateUpdate] = []
        if response is not None:
            for stream_row in _items(response):
                entry = _items(stream_row)
                stream = _text(entry[0])
                for row in _messages(stream, entry[1]):
                    updates.append(self.decoder.decode(row))
                    self.cursors[stream] = row.entry_id
        return updates


class RedisMetricSink(_RedisBoundary):
    """Publish exactly four numeric metric fields per stream entry."""

    def __init__(self, client: RedisClient, stream: str, *, pipeline_size: int = 256, own_client: bool = False) -> None:
        """Configure a positive bound on commands per Redis round trip."""
        super().__init__(client, own_client=own_client)
        if pipeline_size < 1:
            raise ValueError("pipeline_size must be positive")
        self.stream = stream
        self.pipeline_size = pipeline_size

    async def write(self, metrics: Sequence[Metric]) -> None:
        """Append bounded groups; callers retain their buffer on partial failure.

        As with sequential writes, retries after an ambiguous failure may duplicate
        already accepted metrics. No image/inference requests use this pipeline.
        """
        for offset in range(0, len(metrics), self.pipeline_size):
            pipeline = self.client.pipeline(transaction=False)
            try:
                for metric in metrics[offset : offset + self.pipeline_size]:
                    pipeline.execute_command(
                        "XADD",
                        self.stream,
                        "*",
                        "component",
                        metric.component,
                        "measure",
                        metric.measure,
                        "ts",
                        metric.ts,
                        "value",
                        repr(metric.value),
                    )
                await pipeline.execute()
            except RedisError as error:
                raise RetryableError(str(error)) from error
            finally:
                await pipeline.reset()

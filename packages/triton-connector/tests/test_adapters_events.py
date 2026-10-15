import asyncio
from pathlib import Path
from types import MappingProxyType

import msgpack
import pytest
from triton_connector.adapters.events import DefaultEventAdapter, FileImageLoader, OutcomeCodec
from triton_connector.adapters.redis import RedisStateSource, binary_client
from triton_contracts.errors import PermanentError
from triton_contracts.events import ImagePath, JpegBytes, ModelResult, Outcome, RawMessage


def test_binary_outcome_roundtrip_and_immutable_nested_predictions() -> None:
    source = RawMessage("images", "123-1", {b"\xff\x00": b"\x00\xff", b"image_bytes": b"\xff\xd8\x00\xd9"})
    outcome = Outcome(
        source,
        "completed",
        (ModelResult("actual", "3", "detection", (MappingProxyType({"xyxy": (1.5, 2.0, 3.0, 4.0)}),)),),
        routing_versions=MappingProxyType({"routing": "100-0"}),
        completed_at_ms=200,
    )
    payload = OutcomeCodec.encode(outcome)
    unpacked = msgpack.unpackb(payload, raw=False, strict_map_key=False)
    assert unpacked["schema_version"] == 1
    assert unpacked["source"]["fields"] == source.fields
    assert OutcomeCodec.decode(payload).source == source
    assert OutcomeCodec.decode(payload).results[0].predictions[0]["xyxy"] == [1.5, 2, 3, 4]


def test_default_event_arbitrary_metadata_and_explicit_fields() -> None:
    fields = {
        b"jpeg": b"\xff\xd8",
        b"custom": b"untouched",
        b"meta": msgpack.packb({"camera_id": "a", "nested": [1, b"x"]}),
        b"at": b"42",
    }
    event = DefaultEventAdapter(jpeg_field="jpeg", metadata_field="meta", timestamp_field="at").decode(
        RawMessage("x", "1-0", fields)
    )
    assert event.image_source == JpegBytes(b"\xff\xd8")
    assert event.metadata == {"camera_id": "a", "nested": [1, b"x"]}
    assert event.timestamp_ms == 42
    assert fields[b"custom"] == b"untouched"


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {b"image_bytes": b"x", b"image_path": b"x"},
        {b"image_path": b"\xff"},
        {b"image_bytes": b"x", b"timestamp_ms": b"bad"},
        {b"image_bytes": b"x", b"metadata": b"\xc1"},
    ],
)
def test_invalid_input_is_permanent(fields: dict[bytes, bytes]) -> None:
    with pytest.raises(PermanentError):
        DefaultEventAdapter().decode(RawMessage("x", "1-0", fields))


async def test_async_image_loader_path_bytes_and_error(tmp_path: Path) -> None:
    image = tmp_path / "input.jpg"
    image.write_bytes(b"\xff\xd8original")
    loader = FileImageLoader()
    assert await loader.load(ImagePath(image)) == image.read_bytes()
    assert await loader.load(JpegBytes(b"jpeg")) == b"jpeg"
    with pytest.raises(PermanentError, match="cannot read"):
        await loader.load(ImagePath(tmp_path / "missing.jpg"))


def test_codec_rejects_unknown_schema() -> None:
    with pytest.raises(PermanentError, match="schema_version"):
        OutcomeCodec.decode(msgpack.packb({"schema_version": 2}))


async def test_empty_state_source_poll_yields_to_other_tasks() -> None:
    source = RedisStateSource(binary_client(object()), [])
    yielded = False

    async def mark() -> None:
        nonlocal yielded
        yielded = True

    task = asyncio.create_task(mark())
    assert await source.poll(0) == []
    assert yielded
    await task


async def test_state_replay_reports_deleted_history_and_bounded_keys() -> None:
    class Client:
        async def execute_command(self, *args: object, **_options: object) -> object:
            if args[0] == "XREVRANGE":
                return [[b"2-0", {b"key": b"a", b"value": b"\x80"}]]
            return []

    source = RedisStateSource(binary_client(Client()), ["routing"])
    with pytest.raises(PermanentError, match="replay gap"):
        await source.bootstrap()

"""Binary-safe producer events, terminal outcomes and filesystem input."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

import msgpack
from triton_contracts.errors import PermanentError
from triton_contracts.events import (
    BasicImageEvent,
    ImagePath,
    ImageSource,
    JpegBytes,
    ModelResult,
    Outcome,
    RawMessage,
    Value,
)


def unpack_value(payload: bytes) -> object:
    """Keep untyped MessagePack return values inside this boundary."""
    unpack = cast("Callable[..., object]", getattr(msgpack, "unpackb"))  # noqa: B009 - isolate untyped SDK callable
    return unpack(payload, raw=False, strict_map_key=False)


def _pack(value: object) -> bytes:
    pack = cast("Callable[..., bytes]", getattr(msgpack, "packb"))  # noqa: B009 - isolate untyped SDK callable
    return pack(value, use_bin_type=True)


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return {_plain(key): _plain(item) for key, item in cast("Mapping[object, object]", value).items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in cast("Sequence[object]", value)]
    return value


def mapping_value(value: object) -> dict[str, Value]:
    """Validate an open metadata object without assigning a domain schema."""
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in cast("dict[object, object]", value)):
        raise PermanentError("metadata must be a map with string keys")
    return {key: _value(item) for key, item in cast("dict[str, object]", value).items()}


def _value(value: object) -> Value:
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if isinstance(value, list):
        return [_value(item) for item in cast("list[object]", value)]
    if isinstance(value, dict):
        return mapping_value(cast("object", value))
    raise PermanentError(f"unsupported metadata value: {type(value).__name__}")


class DefaultEventAdapter:
    """Decode image_bytes/image_path while preserving original binary fields."""

    def __init__(
        self,
        jpeg_field: str = "image_bytes",
        path_field: str = "image_path",
        metadata_field: str = "metadata",
        timestamp_field: str = "timestamp_ms",
    ) -> None:
        """Configure bounded behavior and explicit resource ownership."""
        self.jpeg_field = jpeg_field.encode()
        self.path_field = path_field.encode()
        self.metadata_field = metadata_field.encode()
        self.timestamp_field = timestamp_field.encode()

    def decode(self, message: RawMessage) -> BasicImageEvent:
        """Decode configured fields; arbitrary producer fields remain untouched."""
        fields = message.fields
        image = fields.get(self.jpeg_field)
        path = fields.get(self.path_field)
        if image and path:
            raise PermanentError("provide image_bytes or image_path, not both")
        if image:
            source: ImageSource = JpegBytes(image)
        elif path:
            try:
                source = ImagePath(Path(path.decode("utf-8")))
            except UnicodeDecodeError as error:
                raise PermanentError("image_path must be UTF-8") from error
        else:
            raise PermanentError("missing encoded image bytes or image path")
        metadata: Mapping[str, Value] = {}
        if self.metadata_field in fields:
            try:
                metadata = mapping_value(unpack_value(fields[self.metadata_field]))
            except (ValueError, TypeError, msgpack.ExtraData) as error:
                raise PermanentError("invalid MessagePack metadata") from error
        timestamp = fields.get(self.timestamp_field)
        try:
            timestamp_ms = None if timestamp is None else int(timestamp)
        except ValueError as error:
            raise PermanentError("timestamp_ms must contain an integer") from error
        return BasicImageEvent(source, metadata, timestamp_ms)


class FileImageLoader:
    """Resolve encoded image inputs without blocking the event loop."""

    async def load(self, source: ImageSource) -> bytes:
        """Return image bytes; translate filesystem errors at the IO boundary."""
        if isinstance(source, JpegBytes):
            return source.data
        try:
            return await asyncio.to_thread(source.path.read_bytes)
        except OSError as error:
            raise PermanentError(f"cannot read image {source.path}: {error}") from error


class OutcomeCodec:
    """Encode one readable result map with byte-identical raw keys and values."""

    @staticmethod
    def encode(outcome: Outcome) -> bytes:
        """Serialize terminal results without decoding any producer bytes."""
        value: dict[str, object] = {
            "schema_version": 1,
            "source": {
                "stream": outcome.source.stream,
                "entry_id": outcome.source.entry_id,
                "fields": {key: item for key, item in outcome.source.fields.items()},  # noqa: C416 - preserve binary typing
            },
            "status": outcome.status,
            "results": [
                {
                    "model": result.model,
                    "version": result.version,
                    "kind": result.kind,
                    "predictions": result.predictions,
                    "error": result.error,
                    "elapsed_ms": result.elapsed_ms,
                }
                for result in outcome.results
            ],
            "reason": outcome.reason,
            "routing_versions": dict(outcome.routing_versions),
            "completed_at_ms": outcome.completed_at_ms,
        }
        return _pack(_plain(value))

    @staticmethod
    def decode(payload: bytes) -> Outcome:
        """Validate a stored outcome and preserve producer byte keys and values."""
        value = unpack_value(payload)
        record = _object_map(value)
        if record.get("schema_version") != 1:
            raise PermanentError("unsupported outcome schema_version")
        source = _object_map(record.get("source"))
        fields = _binary_fields(source.get("fields"))
        status = record.get("status")
        if status not in ("completed", "partial", "error", "skipped"):
            raise PermanentError("invalid outcome status")
        results = record.get("results")
        if not isinstance(results, list):
            raise PermanentError("outcome results must be a list")
        decoded: list[ModelResult] = []
        for item in cast("list[object]", results):
            result = _object_map(item)
            predictions = result.get("predictions")
            if not isinstance(predictions, list):
                raise PermanentError("predictions must be a list")
            elapsed = result.get("elapsed_ms")
            if not isinstance(elapsed, (int, float)):
                raise PermanentError("elapsed_ms must be numeric")
            decoded.append(
                ModelResult(
                    _required_text(result, "model"),
                    _required_text(result, "version"),
                    _required_text(result, "kind"),
                    tuple(mapping_value(prediction) for prediction in cast("list[object]", predictions)),
                    _optional_text(result.get("error")),
                    float(elapsed),
                )
            )
        versions = _object_map(record.get("routing_versions"))
        if any(not isinstance(item, str) for item in versions.values()):
            raise PermanentError("routing versions must contain strings")
        completed = record.get("completed_at_ms")
        if not isinstance(completed, int):
            raise PermanentError("completed_at_ms must be an integer")
        return Outcome(
            RawMessage(_required_text(source, "stream"), _required_text(source, "entry_id"), fields),
            status,
            tuple(decoded),
            _optional_text(record.get("reason")),
            cast("dict[str, str]", versions),
            completed,
        )


def _object_map(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise PermanentError("outcome structure must contain maps")
    mapping = cast("dict[object, object]", value)
    if any(not isinstance(key, str) for key in mapping):
        raise PermanentError("outcome structured keys must be text")
    return cast("dict[str, object]", mapping)


def _required_text(mapping: Mapping[str, object], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str):
        raise PermanentError(f"outcome {key} must be text")
    return value


def _optional_text(value: object) -> str | None:
    if value is not None and not isinstance(value, str):
        raise PermanentError("outcome optional text must be a string or nil")
    return value


def _binary_fields(raw: object) -> dict[bytes, bytes]:
    if not isinstance(raw, dict):
        raise PermanentError("outcome source fields must be a binary map")
    fields: dict[bytes, bytes] = {}
    for key, item in cast("dict[object, object]", raw).items():
        if not isinstance(key, bytes) or not isinstance(item, bytes):
            raise PermanentError("outcome source fields must remain binary")
        fields[key] = item
    return fields

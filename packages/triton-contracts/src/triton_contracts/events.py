"""Binary-safe image events, routing snapshots and inference outcomes."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

type Value = bool | int | float | str | bytes | list[Value] | tuple[Value, ...] | Mapping[str, Value] | None
type RawFields = Mapping[bytes, bytes]


@dataclass(frozen=True, slots=True)
class JpegBytes:
    """An encoded JPEG supplied directly by a producer."""

    data: bytes


@dataclass(frozen=True, slots=True)
class ImagePath:
    """A JPEG path accessible to the worker."""

    path: Path


type ImageSource = JpegBytes | ImagePath


class ImageEvent(Protocol):
    """Minimal structural contract; user events may expose any additional fields."""

    @property
    def image_source(self) -> ImageSource:
        """Return the encoded image or its filesystem reference."""
        ...

    @property
    def metadata(self) -> Mapping[str, Value]:
        """Return routing metadata without imposing a domain schema."""
        ...

    @property
    def timestamp_ms(self) -> int | None:
        """Return capture time, or None to use Redis enqueue time."""
        ...


@dataclass(frozen=True, slots=True)
class BasicImageEvent:
    """Default adapter result, independent of the untouched wire fields."""

    image_source: ImageSource
    metadata: Mapping[str, Value] = field(default_factory=dict[str, Value])
    timestamp_ms: int | None = None


@dataclass(frozen=True, slots=True)
class MessageRef:
    """Small queue record; it deliberately contains no image bytes."""

    stream: str
    entry_id: str
    enqueued_ms: int
    image_time_ms: int


@dataclass(frozen=True, slots=True)
class RawMessage:
    """A Redis stream entry with unmodified binary fields."""

    stream: str
    entry_id: str
    fields: RawFields

    @property
    def enqueued_ms(self) -> int:
        """Read Redis's millisecond enqueue timestamp."""
        return int(self.entry_id.partition("-")[0])

    def reference(self, image_time_ms: int | None = None) -> MessageRef:
        """Discard the payload when placing this message into a waiting queue."""
        return MessageRef(
            self.stream, self.entry_id, self.enqueued_ms, self.enqueued_ms if image_time_ms is None else image_time_ms
        )


@dataclass(frozen=True, slots=True)
class ModelTarget:
    """Configured model alias and optional version override."""

    model: str
    version: str = ""


@dataclass(frozen=True, slots=True)
class StateUpdate:
    """Latest state for one stream/key; None is a tombstone."""

    stream: str
    entry_id: str
    key: str
    value: Mapping[str, Value] | None


@dataclass(frozen=True, slots=True)
class RoutingSnapshot:
    """Immutable snapshot supplied to a router for one image."""

    values: Mapping[tuple[str, str], Mapping[str, Value]] = field(
        default_factory=dict[tuple[str, str], Mapping[str, Value]]
    )
    versions: Mapping[str, str] = field(default_factory=dict[str, str])


@dataclass(frozen=True, slots=True)
class ModelResult:
    """All decoded predictions or an explicit failure for a selected model."""

    model: str
    version: str
    kind: str
    predictions: tuple[Mapping[str, Value], ...] = ()
    error: str | None = None
    elapsed_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class Outcome:
    """One terminal image result, retaining its entire original message."""

    source: RawMessage
    status: Literal["completed", "partial", "error", "skipped"]
    results: tuple[ModelResult, ...] = ()
    reason: str | None = None
    routing_versions: Mapping[str, str] = field(default_factory=dict[str, str])
    completed_at_ms: int = 0


@dataclass(frozen=True, slots=True)
class Metric:
    """One numeric measurement with UTC epoch milliseconds."""

    component: str
    measure: str
    ts: int
    value: float

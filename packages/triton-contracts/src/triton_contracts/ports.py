"""Structural ports separating orchestration from network and filesystem effects."""

from collections.abc import Sequence
from typing import Protocol

from triton_contracts.events import (
    ImageEvent,
    ImageSource,
    MessageRef,
    Metric,
    ModelResult,
    ModelTarget,
    Outcome,
    RawMessage,
    RoutingSnapshot,
    StateUpdate,
)


class EventAdapter(Protocol):
    """Decode only the producer fields needed by the worker."""

    def decode(self, message: RawMessage) -> ImageEvent:
        """Validate required image fields and expose arbitrary metadata."""
        ...


class Router(Protocol):
    """Select zero or more configured targets without network effects."""

    def route(self, event: ImageEvent, state: RoutingSnapshot) -> tuple[ModelTarget, ...]:
        """Select models against one coherent state snapshot."""
        ...


class ImageLoader(Protocol):
    """Resolve bytes without blocking application scheduling."""

    async def load(self, source: ImageSource) -> bytes:
        """Read encoded JPEG bytes or raise an actionable input error."""
        ...


class InferenceClient(Protocol):
    """Request one target's predictions."""

    async def infer(self, target: ModelTarget, jpeg: bytes) -> ModelResult:
        """Infer and decode a model response; distinguish retryable failures."""
        ...


class StreamTransport(Protocol):
    """Owned consumer-group source with atomic terminal delivery."""

    async def start(self) -> None:
        """Acquire ownership and create the consumer group if necessary."""
        ...

    async def read(self, count: int, block_ms: int) -> Sequence[RawMessage]:
        """Read new entries owned by this consumer."""
        ...

    async def recover(self, count: int) -> Sequence[RawMessage]:
        """Recover pending work without stealing from a live owner."""
        ...

    async def fetch(self, reference: MessageRef) -> RawMessage | None:
        """Fetch a queued payload from its authoritative Redis stream."""
        ...

    async def commit(self, outcome: Outcome) -> bool:
        """Return success for new or already committed delivery; reject lost ownership."""
        ...

    async def heartbeat(self) -> None:
        """Refresh ownership or raise OwnershipLost."""
        ...

    async def close(self) -> None:
        """Release this process's resources and ownership."""
        ...


class StateSource(Protocol):
    """Per-process broadcast reader for retained routing state."""

    async def bootstrap(self) -> Sequence[StateUpdate]:
        """Replay through captured high-water marks before accepting images."""
        ...

    async def poll(self, block_ms: int) -> Sequence[StateUpdate]:
        """Read updates independently of every other worker."""
        ...

    async def close(self) -> None:
        """Close owned state-reader resources."""
        ...


class MetricsRecorder(Protocol):
    """Nonblocking recording of bounded in-memory measurements."""

    def increment(self, component: str, measure: str, value: float = 1.0) -> None:
        """Add to a cumulative counter."""
        ...

    def gauge(self, component: str, measure: str, value: float) -> None:
        """Replace a current measurement."""
        ...

    def observe(self, component: str, measure: str, value: float) -> None:
        """Record a bounded latency distribution."""
        ...


class MetricSink(Protocol):
    """Publish the exact four-field metric format."""

    async def write(self, metrics: Sequence[Metric]) -> None:
        """Publish measurements or report a transport failure."""
        ...

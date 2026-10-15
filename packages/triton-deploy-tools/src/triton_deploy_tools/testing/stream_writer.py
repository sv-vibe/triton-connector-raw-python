"""Binary-preserving synchronous Redis stream population boundary."""

import time
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel, Field

type StreamFields = Mapping[bytes | str, bytes | str | int | float]


class PopulateResult(BaseModel):
    """Identifiers and monotonic push timestamps for latency measurements."""

    count: int = 0
    message_ids: list[str] = Field(default_factory=list)
    push_times: dict[str, float] = Field(default_factory=dict)


def serialize_model(model: BaseModel) -> dict[str, bytes]:
    """Keep bytes unchanged; encode scalar metadata using its string representation."""
    return {
        key: value if isinstance(value, bytes) else str(value).encode()
        for key, value in model.model_dump(by_alias=True).items()
    }


def populate_stream(
    client: Any,  # noqa: ANN401 - redis-py sync/async union is checked at this SDK boundary.
    stream: str,
    entries: Iterable[BaseModel | StreamFields],
    *,
    maxlen: int | None = None,
) -> PopulateResult:
    """Consume a lazy iterable and append every event without a framework dependency."""
    result = PopulateResult()
    for entry in entries:
        fields = serialize_model(entry) if isinstance(entry, BaseModel) else entry
        pushed_at = time.monotonic()
        raw_id = client.xadd(name=stream, fields=fields, maxlen=maxlen, approximate=True)
        if not isinstance(raw_id, (bytes, str)):
            raise TypeError("Synchronous Redis XADD must return bytes or str")
        message_id = raw_id.decode() if isinstance(raw_id, bytes) else raw_id
        result.message_ids.append(message_id)
        result.push_times[message_id] = pushed_at
        result.count += 1
    return result

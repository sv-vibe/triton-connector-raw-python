"""Immutable latest-state views and configurable routing without external effects."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from triton_contracts.errors import PermanentError
from triton_contracts.events import ImageEvent, ModelTarget, RoutingSnapshot, StateUpdate, Value


def _freeze(value: Value) -> Value:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _entry_order(entry_id: str) -> tuple[int, int]:
    milliseconds, _, sequence = entry_id.partition("-")
    return int(milliseconds), int(sequence)


class StateStore:
    """Own retained state and reject replayed or out-of-order per-key updates."""

    def __init__(self, *, max_keys: int = 100_000) -> None:
        """Bound live keys plus tombstones, retaining replay protection."""
        if max_keys <= 0:
            raise ValueError("State capacity must be positive")
        self._max_keys = max_keys
        self._snapshot: RoutingSnapshot | None = None
        self._values: dict[tuple[str, str], Mapping[str, Value]] = {}
        self._entries: dict[tuple[str, str], str] = {}
        self._versions: dict[str, str] = {}

    def __len__(self) -> int:
        """Return live and tombstoned key count for capacity metrics."""
        return len(self._entries)

    def apply(self, updates: Sequence[StateUpdate]) -> None:
        """Apply updates, including tombstones, without retaining mutable inputs."""
        for update in updates:
            key = update.stream, update.key
            previous = self._entries.get(key)
            if previous is not None and _entry_order(update.entry_id) <= _entry_order(previous):
                continue
            if previous is None and len(self._entries) >= self._max_keys:
                raise PermanentError(f"Routing state capacity exhausted ({self._max_keys} keys)")
            self._snapshot = None
            self._entries[key] = update.entry_id
            version = self._versions.get(update.stream)
            if version is None or _entry_order(update.entry_id) > _entry_order(version):
                self._versions[update.stream] = update.entry_id
            if update.value is None:
                self._values.pop(key, None)
            else:
                self._values[key] = MappingProxyType({name: _freeze(value) for name, value in update.value.items()})

    def snapshot(self) -> RoutingSnapshot:
        """Capture a coherent, recursively immutable routing view."""
        if self._snapshot is None:
            self._snapshot = RoutingSnapshot(
                MappingProxyType(dict(self._values)), MappingProxyType(dict(self._versions))
            )
        return self._snapshot


@dataclass(frozen=True, slots=True)
class StaticRouter:
    """Always select the configured targets in deterministic order."""

    targets: tuple[ModelTarget, ...]

    def route(self, event: ImageEvent, state: RoutingSnapshot) -> tuple[ModelTarget, ...]:
        """Select targets independent of event metadata and retained state."""
        del event, state
        return tuple(dict.fromkeys(self.targets))


@dataclass(frozen=True, slots=True)
class RouteRule:
    """Metadata routes with optional latest-state alias-list override."""

    metadata_key: str = "camera_id"
    metadata_routes: Mapping[str, tuple[ModelTarget, ...]] = field(default_factory=dict[str, tuple[ModelTarget, ...]])
    default_targets: tuple[ModelTarget, ...] = ()
    state_stream: str | None = None
    state_key_field: str = "camera_id"
    state_targets_field: str = "models"
    require_state: bool = False


@dataclass(frozen=True, slots=True)
class MetadataStateRouter:
    """Resolve side-state aliases once for each image, overriding metadata routes."""

    rule: RouteRule
    targets: Mapping[str, ModelTarget]

    def route(self, event: ImageEvent, state: RoutingSnapshot) -> tuple[ModelTarget, ...]:
        """Reject malformed required state; preserve valid explicit empty routes."""
        if self.rule.state_stream is not None:
            state_key = event.metadata.get(self.rule.state_key_field)
            value = None if state_key is None else state.values.get((self.rule.state_stream, str(state_key)))
            if value is None:
                if self.rule.require_state:
                    raise PermanentError(f"Required routing state is missing for {state_key!r}")
            else:
                aliases = value.get(self.rule.state_targets_field)
                if not isinstance(aliases, (list, tuple)) or any(not isinstance(alias, str) for alias in aliases):
                    raise PermanentError("Routing state targets must be a list of configured model aliases")
                selected: list[ModelTarget] = []
                for alias in aliases:
                    if not isinstance(alias, str) or alias not in self.targets:
                        raise PermanentError(f"Unknown routing state model alias: {alias!r}")
                    selected.append(self.targets[alias])
                return tuple(dict.fromkeys(selected))
        metadata_value = event.metadata.get(self.rule.metadata_key)
        selected_targets = self.rule.metadata_routes.get(str(metadata_value), self.rule.default_targets)
        return tuple(dict.fromkeys(selected_targets))

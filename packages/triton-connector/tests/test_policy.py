"""Behavior of the effect-free scheduler and routing state."""

from types import MappingProxyType

import pytest
from triton_connector.policy import MetadataStateRouter, PriorityScheduler, RouteRule, StateStore, StaticRouter
from triton_contracts.errors import PermanentError
from triton_contracts.events import BasicImageEvent, JpegBytes, MessageRef, ModelTarget, StateUpdate


def ref(number: int, captured: int, enqueued: int | None = None) -> MessageRef:
    timestamp = captured if enqueued is None else enqueued
    return MessageRef("images", f"{timestamp}-{number}", timestamp, captured)


def test_recent_fifo_then_old_newest_and_aging() -> None:
    queue = PriorityScheduler()
    now = 100_000
    queue.enqueue(ref(1, 10_000), now)
    queue.enqueue(ref(2, 20_000), now)
    queue.enqueue(ref(3, 95_000), now)
    queue.enqueue(ref(4, 99_000), now)
    assert queue.pop(now).reference == ref(3, 95_000)
    assert queue.pop(now).reference == ref(4, 99_000)
    assert queue.pop(now).reference == ref(2, 20_000)
    assert queue.pop(now).reference == ref(1, 10_000)
    queue.enqueue(ref(5, 98_000), now)
    queue.enqueue(ref(6, 99_000), now)
    assert queue.pop(130_000).reference == ref(6, 99_000)
    assert queue.pop(130_000).reference == ref(5, 98_000)


def test_expiry_uses_redis_enqueue_and_boundary_and_capacity_uses_capture() -> None:
    queue = PriorityScheduler(max_pending=2)
    expired = ref(1, 2_000_000, 200_000)
    assert queue.enqueue(expired, 2_000_000)[0].reason == "expired"
    stale_capture = ref(2, 1, 1_999_000)
    fresh = ref(3, 1_999_000)
    newest = ref(4, 2_000_000)
    assert queue.enqueue(stale_capture, 2_000_000) == ()
    assert queue.enqueue(fresh, 2_000_000) == ()
    evictions = queue.enqueue(newest, 2_000_000)
    assert [(item.reference, item.reason) for item in evictions] == [(stale_capture, "capacity")]
    # A five minute old capture with a recent Redis timestamp is still eligible.
    old_capture = ref(5, 1_600_000, 2_000_001)
    queue = PriorityScheduler()
    queue.enqueue(old_capture, 2_000_001)
    assert queue.pop(2_000_001).reference == old_capture
    queue.enqueue(fresh, 2_000_000)
    decision = queue.pop(3_799_000)
    assert decision.reference is None
    assert decision.skipped[0].reason == "expired"


def test_duplicate_and_churn_are_bounded() -> None:
    queue = PriorityScheduler(max_pending=20)
    for number in range(10_000):
        item = ref(number, number + 1)
        queue.enqueue(item, number + 1)
        queue.enqueue(item, number + 1)
        assert len(queue) <= 20
        if number % 2:
            queue.pop(number + 1)
    assert queue.storage_size <= 6 * len(queue)
    seen: set[MessageRef] = set()
    while len(queue):
        item = queue.pop(10_001).reference
        assert item is not None
        assert item not in seen
        seen.add(item)
    assert queue.storage_size == 0


def test_state_snapshot_deep_immutable_and_out_of_order_updates() -> None:
    state = StateStore()
    value = {"model": "detector", "nested": {"labels": ["a", "b"]}}
    state.apply([StateUpdate("state", "10-1", "camera", value)])
    snapshot = state.snapshot()
    state.apply([StateUpdate("state", "10-0", "camera", {"model": "old"})])
    assert snapshot.values[("state", "camera")]["model"] == "detector"
    assert isinstance(snapshot.values, MappingProxyType)
    nested = snapshot.values[("state", "camera")]["nested"]
    assert isinstance(nested, MappingProxyType)
    assert nested["labels"] == ("a", "b")
    value["model"] = "changed"
    assert state.snapshot().values[("state", "camera")]["model"] == "detector"
    state.apply([StateUpdate("state", "11-0", "camera", None)])
    assert not state.snapshot().values
    assert snapshot.versions == {"state": "10-1"}


def test_metadata_and_latest_state_routing_deduplicates_targets() -> None:
    detection = ModelTarget("detector")
    classification = ModelTarget("classifier")
    state = StateStore()
    state.apply([StateUpdate("state", "1-0", "cam1", {"mode": "both"})])
    router = MetadataStateRouter(
        RouteRule(
            metadata_key="kind",
            metadata_routes={"photo": (detection,)},
            state_stream="state",
            state_key_field="camera",
            state_targets_field="models",
            require_state=True,
        ),
        targets={"detector": detection, "classifier": classification},
    )
    state.apply([StateUpdate("state", "2-0", "cam1", {"models": ["detector", "classifier", "detector"]})])
    event = BasicImageEvent(JpegBytes(b"jpeg"), {"kind": "photo", "camera": "cam1"})
    assert router.route(event, state.snapshot()) == (detection, classification)
    assert StaticRouter((detection,)).route(event, state.snapshot()) == (detection,)
    assert MetadataStateRouter(RouteRule(), {}).route(event, state.snapshot()) == ()
    with pytest.raises(PermanentError, match="state"):
        router.route(event, StateStore().snapshot())


def test_state_capacity_counts_tombstone_versions_to_bound_replay_memory() -> None:
    state = StateStore(max_keys=1)
    state.apply([StateUpdate("state", "1-0", "camera", {"models": ["a"]})])
    state.apply([StateUpdate("state", "2-0", "camera", None)])
    state.apply([StateUpdate("state", "3-0", "camera", {"models": ["b"]})])
    with pytest.raises(PermanentError, match="capacity"):
        state.apply([StateUpdate("state", "4-0", "other", {"models": []})])
    assert state.snapshot().values[("state", "camera")]["models"] == ("b",)


def test_optional_state_fallback_and_explicit_empty_override() -> None:
    target = ModelTarget("detector")
    router = MetadataStateRouter(
        RouteRule(metadata_routes={"cam1": (target,)}, default_targets=(ModelTarget("default"),), state_stream="state"),
        {"detector": target},
    )
    event = BasicImageEvent(JpegBytes(b"jpeg"), {"camera_id": "cam1"})
    state = StateStore()
    assert router.route(event, state.snapshot()) == (target,)
    assert router.route(BasicImageEvent(JpegBytes(b"jpeg")), state.snapshot()) == (ModelTarget("default"),)
    state.apply([StateUpdate("state", "1-0", "cam1", {"models": []})])
    assert router.route(event, state.snapshot()) == ()
    state.apply([StateUpdate("state", "2-0", "cam1", {"models": ["missing"]})])
    with pytest.raises(PermanentError, match="Unknown"):
        router.route(event, state.snapshot())
    state.apply([StateUpdate("state", "3-0", "cam1", {"models": "detector"})])
    with pytest.raises(PermanentError, match="list"):
        router.route(event, state.snapshot())

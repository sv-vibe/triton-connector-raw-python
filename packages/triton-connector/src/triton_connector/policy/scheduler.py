"""Bounded indexed queues implementing freshness ordering without payload storage."""

from dataclasses import dataclass

from triton_contracts.events import MessageRef


class _IndexedHeap:
    """Min heap with eager O(log n) removal, avoiding unbounded stale entries."""

    def __init__(self) -> None:
        self.items: list[tuple[tuple[int, int], int]] = []
        self.positions: dict[int, int] = {}

    def add(self, identifier: int, priority: tuple[int, int]) -> None:
        self.positions[identifier] = len(self.items)
        self.items.append((priority, identifier))
        self._up(len(self.items) - 1)

    def discard(self, identifier: int) -> None:
        index = self.positions.pop(identifier, None)
        if index is None:
            return
        last = self.items.pop()
        if index == len(self.items):
            return
        self.items[index] = last
        self.positions[last[1]] = index
        if index and self.items[index] < self.items[(index - 1) // 2]:
            self._up(index)
        else:
            self._down(index)

    def peek(self) -> int | None:
        return self.items[0][1] if self.items else None

    def _swap(self, left: int, right: int) -> None:
        self.items[left], self.items[right] = self.items[right], self.items[left]
        self.positions[self.items[left][1]] = left
        self.positions[self.items[right][1]] = right

    def _up(self, index: int) -> None:
        while index:
            parent = (index - 1) // 2
            if self.items[parent] <= self.items[index]:
                break
            self._swap(index, parent)
            index = parent

    def _down(self, index: int) -> None:
        while 2 * index + 1 < len(self.items):
            child = 2 * index + 1
            if child + 1 < len(self.items) and self.items[child + 1] < self.items[child]:
                child += 1
            if self.items[index] <= self.items[child]:
                break
            self._swap(index, child)
            index = child


@dataclass(frozen=True, slots=True)
class SkippedReference:
    """A terminal scheduling decision, requiring publication by the application."""

    reference: MessageRef
    reason: str


@dataclass(frozen=True, slots=True)
class Dispatch:
    """The next reference and any entries expired while choosing it."""

    reference: MessageRef | None
    skipped: tuple[SkippedReference, ...] = ()


class PriorityScheduler:
    """Recent captures FIFO; older captures newest first; Redis waiting expiry.

    All timestamps are supplied by the caller. Five eager indexes bound physical
    storage by five entries per live reference regardless of enqueue/evict churn.
    """

    def __init__(
        self,
        *,
        recent_window_ms: int = 30_000,
        max_wait_ms: int = 1_800_000,
        max_pending: int = 100_000,
    ) -> None:
        """Validate bounds and initialize eager indexes."""
        if recent_window_ms < 0 or max_wait_ms <= 0 or max_pending <= 0:
            raise ValueError("Window must be nonnegative; wait and capacity must be positive")
        self.recent_window_ms = recent_window_ms
        self.max_wait_ms = max_wait_ms
        self.max_pending = max_pending
        self._sequence = 0
        self._records: dict[int, MessageRef] = {}
        self._identities: dict[tuple[str, str], int] = {}
        self._recent = _IndexedHeap()
        self._aging = _IndexedHeap()
        self._old = _IndexedHeap()
        self._expiry = _IndexedHeap()
        self._capture = _IndexedHeap()

    def __len__(self) -> int:
        """Return the number of waiting references."""
        return len(self._records)

    @property
    def oldest_enqueue_ms(self) -> int | None:
        """Return the earliest enqueue timestamp without scanning the queue."""
        identifier = self._expiry.peek()
        return None if identifier is None else self._records[identifier].enqueued_ms

    @property
    def next_expiry_ms(self) -> int | None:
        """Return the next exact expiry deadline for an application timer."""
        oldest = self.oldest_enqueue_ms
        return None if oldest is None else oldest + self.max_wait_ms

    @property
    def storage_size(self) -> int:
        """Expose the number of physical index entries for boundedness checks."""
        return sum(len(heap.items) for heap in self._heaps)

    @property
    def _heaps(self) -> tuple[_IndexedHeap, ...]:
        return self._recent, self._aging, self._old, self._expiry, self._capture

    def enqueue(self, reference: MessageRef, now_ms: int) -> tuple[SkippedReference, ...]:
        """Add one reference, expiring first and evicting the oldest capture last."""
        if (reference.stream, reference.entry_id) in self._identities:
            return ()
        skipped = list(self.expire(now_ms))
        if now_ms - reference.enqueued_ms >= self.max_wait_ms:
            skipped.append(SkippedReference(reference, "expired"))
            return tuple(skipped)
        identifier = self._sequence
        self._sequence += 1
        self._records[identifier] = reference
        self._identities[reference.stream, reference.entry_id] = identifier
        self._expiry.add(identifier, (reference.enqueued_ms, identifier))
        self._capture.add(identifier, (reference.image_time_ms, identifier))
        if reference.image_time_ms > now_ms - self.recent_window_ms:
            self._recent.add(identifier, (identifier, identifier))
            self._aging.add(identifier, (reference.image_time_ms, identifier))
        else:
            self._old.add(identifier, (-reference.image_time_ms, identifier))
        while len(self) > self.max_pending:
            oldest = self._capture.peek()
            if oldest is None:
                raise RuntimeError("Capacity index lost a live reference")
            skipped.append(SkippedReference(self._remove(oldest), "capacity"))
        return tuple(skipped)

    def expire(self, now_ms: int) -> tuple[SkippedReference, ...]:
        """Remove every input waiting at least the configured Redis age."""
        skipped: list[SkippedReference] = []
        while (oldest := self._expiry.peek()) is not None:
            if now_ms - self._records[oldest].enqueued_ms < self.max_wait_ms:
                break
            skipped.append(SkippedReference(self._remove(oldest), "expired"))
        return tuple(skipped)

    def pop(self, now_ms: int) -> Dispatch:
        """Age the recent window and choose the next item in O(log n) per move."""
        skipped = self.expire(now_ms)
        while (identifier := self._aging.peek()) is not None:
            reference = self._records[identifier]
            if reference.image_time_ms > now_ms - self.recent_window_ms:
                break
            self._aging.discard(identifier)
            self._recent.discard(identifier)
            self._old.add(identifier, (-reference.image_time_ms, identifier))
        identifier = self._recent.peek()
        if identifier is None:
            identifier = self._old.peek()
        return Dispatch(None if identifier is None else self._remove(identifier), skipped)

    def _remove(self, identifier: int) -> MessageRef:
        reference = self._records.pop(identifier)
        del self._identities[reference.stream, reference.entry_id]
        for heap in self._heaps:
            heap.discard(identifier)
        return reference

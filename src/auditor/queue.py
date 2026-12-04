"""Bounded work queue with backpressure, plus a dead-letter queue.

Invariant 8 (bounded memory) is a property of this file: ``put`` awaits when
the queue is full, so a 10x burst blocks the producer instead of growing the
heap. Nothing is dropped silently — anything we refuse to process is counted
and written to the dead-letter queue.

``asyncio.Queue`` is an implementation detail behind the ``WorkQueue``
protocol; swapping in a Kafka consumer group changes this file and nothing else.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

T = TypeVar("T")


@dataclass
class QueueStats:
    enqueued: int = 0
    dequeued: int = 0
    high_water_mark: int = 0
    backpressure_waits: int = 0
    dropped: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "enqueued": self.enqueued,
            "dequeued": self.dequeued,
            "high_water_mark": self.high_water_mark,
            "backpressure_waits": self.backpressure_waits,
            "dropped": self.dropped,
        }


class BoundedQueue(Generic[T]):
    """asyncio.Queue plus the observability the invariants need."""

    def __init__(self, maxsize: int = 1024) -> None:
        if maxsize <= 0:
            raise ValueError("maxsize must be positive: an unbounded queue has no backpressure")
        self._q: asyncio.Queue[T | None] = asyncio.Queue(maxsize=maxsize)
        self._maxsize = maxsize
        self.stats = QueueStats()

    @property
    def maxsize(self) -> int:
        return self._maxsize

    def qsize(self) -> int:
        return self._q.qsize()

    async def put(self, item: T) -> None:
        if self._q.full():
            self.stats.backpressure_waits += 1
        await self._q.put(item)
        self.stats.enqueued += 1
        self.stats.high_water_mark = max(self.stats.high_water_mark, self._q.qsize())

    def put_nowait(self, item: T) -> None:
        self._q.put_nowait(item)
        self.stats.enqueued += 1
        self.stats.high_water_mark = max(self.stats.high_water_mark, self._q.qsize())

    async def get(self) -> T | None:
        item = await self._q.get()
        if item is not None:
            self.stats.dequeued += 1
        return item

    def task_done(self) -> None:
        self._q.task_done()

    async def join(self) -> None:
        await self._q.join()

    async def close(self, n_consumers: int) -> None:
        """Send one poison pill per consumer so workers exit deterministically."""
        for _ in range(n_consumers):
            await self._q.put(None)


@dataclass
class DeadLetter:
    call_id: str
    stage: str
    error: str


@dataclass
class DeadLetterQueue:
    """In-memory DLQ; the store persists each entry as it is appended."""

    items: list[DeadLetter] = field(default_factory=list)

    def append(self, call_id: str, stage: str, error: str) -> None:
        self.items.append(DeadLetter(call_id=call_id, stage=stage, error=str(error)[:500]))

    def __len__(self) -> int:
        return len(self.items)

    def as_dicts(self) -> list[dict[str, Any]]:
        return [{"call_id": d.call_id, "stage": d.stage, "error": d.error} for d in self.items]

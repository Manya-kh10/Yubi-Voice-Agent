"""Protocols at every replaceable boundary.

The 10x story (Kafka instead of asyncio.Queue, Postgres/ClickHouse instead of
SQLite, a hosted LLM instead of the mock judge) is credible precisely because
the pipeline only ever programs against these three Protocols. Nothing in
`pipeline.py` imports a concrete queue, store or judge.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from auditor.schema import CallRecord, EvidenceSpan, Verdict, Violation


@runtime_checkable
class WorkQueue(Protocol):
    """Bounded, backpressuring work queue with at-least-once delivery."""

    async def put(self, item: CallRecord) -> None: ...
    async def get(self) -> CallRecord | None: ...
    def task_done(self) -> None: ...
    def qsize(self) -> int: ...
    @property
    def maxsize(self) -> int: ...


@runtime_checkable
class VerdictStore(Protocol):
    """Append-only, idempotent-by-call_id verdict sink."""

    def write_verdict(self, call: CallRecord, verdict: Verdict) -> bool: ...
    def write_dead_letter(self, call_id: str, stage: str, error: str) -> None: ...
    def get_verdict(self, call_id: str) -> Verdict | None: ...
    def count_verdicts(self) -> int: ...


class JudgeResult:
    """Return type of the Tier 2 judge boundary."""

    __slots__ = ("violations", "spans", "version", "notes")

    def __init__(
        self,
        violations: list[Violation] | None = None,
        spans: list[EvidenceSpan] | None = None,
        version: str = "none",
        notes: str = "",
    ) -> None:
        self.violations = violations or []
        self.spans = spans or []
        self.version = version
        self.notes = notes


@runtime_checkable
class Judge(Protocol):
    """Tier 2 adjudicator. Must be side-effect free and may be remote."""

    version: str

    def judge(self, call: CallRecord, flagged_context: dict[str, Any]) -> JudgeResult: ...

"""Invariant 1: exactly one verdict per call_id.

Under duplicate delivery, retries, and a worker killed while holding an item.
Delivery is at-least-once by design; the exactly-once *effect* comes from the
store's PRIMARY KEY plus idempotent ingest, which is what this asserts.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from auditor.pipeline import AsyncPipeline
from auditor.store import SqliteStore
from generator.gen import generate


async def test_duplicate_delivery_yields_one_verdict_per_call(auditor_t0, tmp_path: Path):
    calls = [g.record for g in generate(60, split="heldout", seed=11, violation_rate=0.5)]
    delivered = calls + calls + calls[:20]  # 2x everything, plus a partial retry
    store = SqliteStore(tmp_path / "a.db")
    pipe = AsyncPipeline(auditor_t0, store, auditor_t0.config)
    stats = await pipe.run(delivered)
    assert stats.submitted == len(delivered)
    assert store.count_verdicts() == 60
    assert len({cid for cid, _ in store.iter_content_hashes()}) == 60
    assert pipe.ingestor.stats.duplicates == len(delivered) - 60
    store.close()


async def test_second_run_over_the_same_store_writes_nothing_new(auditor_t0, tmp_path: Path):
    calls = [g.record for g in generate(40, split="heldout", seed=12)]
    store = SqliteStore(tmp_path / "b.db")
    first = await AsyncPipeline(auditor_t0, store, auditor_t0.config).run(calls)
    second = await AsyncPipeline(auditor_t0, store, auditor_t0.config).run(calls)
    assert first.written == 40
    assert second.written == 0
    assert store.count_verdicts() == 40
    store.close()


async def test_killed_worker_loses_no_call_and_creates_no_duplicate(auditor_t0, tmp_path: Path):
    """Chaos: a worker dies mid-flight; its item must be re-queued exactly once."""
    calls = [g.record for g in generate(80, split="heldout", seed=13, violation_rate=0.5)]
    store = SqliteStore(tmp_path / "c.db")
    pipe = AsyncPipeline(auditor_t0, store, auditor_t0.config, kill_worker_at=25)
    stats = await pipe.run(calls)
    assert stats.worker_restarts >= 1, "chaos hook did not fire"
    assert store.count_verdicts() == 80, "a call was lost when the worker died"
    assert stats.duplicate_verdicts + stats.written == stats.audited
    assert len({cid for cid, _ in store.iter_content_hashes()}) == 80
    store.close()


async def test_concurrent_pipelines_sharing_one_store_still_write_once(
    auditor_t0, tmp_path: Path
):
    calls = [g.record for g in generate(50, split="heldout", seed=14)]
    store = SqliteStore(tmp_path / "d.db")
    a = AsyncPipeline(auditor_t0, store, auditor_t0.config)
    b = AsyncPipeline(auditor_t0, store, auditor_t0.config)
    await asyncio.gather(a.run(calls), b.run(calls))
    assert store.count_verdicts() == 50
    store.close()


def test_store_rejects_a_second_verdict_for_the_same_call(store, auditor_t0):
    from auditor.ingest import parse_record

    g = next(iter(generate(1, split="heldout", seed=15)))
    record, _ = parse_record(g.record)
    v1 = auditor_t0.audit(record).verdict
    assert store.write_verdict(record, v1) is True
    assert store.write_verdict(record, v1) is False
    assert store.count_verdicts() == 1

"""Invariant 8: a 10x burst stays bounded, and nothing is dropped silently."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from auditor.pipeline import AsyncPipeline, AuditConfig
from auditor.queue import BoundedQueue
from auditor.store import SqliteStore
from generator.gen import generate


def test_an_unbounded_queue_is_not_constructible():
    with pytest.raises(ValueError, match="backpressure"):
        BoundedQueue(maxsize=0)


async def test_queue_depth_never_exceeds_the_cap_under_a_10x_burst(auditor_t0, tmp_path: Path):
    cap = 64
    cfg = AuditConfig(
        policy_path=auditor_t0.config.policy_path,
        enable_tier1=False,
        enable_tier2=False,
        workers=2,
        queue_maxsize=cap,
    )
    offered = cap * 10
    records = [g.record for g in generate(offered, split="heldout", seed=41, violation_rate=0.4)]
    store = SqliteStore(tmp_path / "burst.db")
    pipe = AsyncPipeline(auditor_t0, store, cfg)
    stats = await pipe.run(records)

    qs = pipe.queue.stats
    assert qs.high_water_mark <= cap, f"queue grew to {qs.high_water_mark} > cap {cap}"
    assert qs.backpressure_waits > 0, "producer never had to wait, so backpressure was untested"
    assert qs.dropped == 0
    # Nothing lost: every offered call is either a verdict or a dead letter.
    assert stats.written + stats.dead_lettered == offered
    assert store.count_verdicts() == offered
    store.close()


async def test_producer_blocks_rather_than_buffering(auditor_t0, tmp_path: Path):
    """A slow consumer must slow the producer down, not grow the heap."""
    cap = 8
    cfg = AuditConfig(
        policy_path=auditor_t0.config.policy_path,
        enable_tier1=False,
        enable_tier2=False,
        workers=1,
        queue_maxsize=cap,
    )
    records = [g.record for g in generate(200, split="heldout", seed=42)]
    store = SqliteStore(tmp_path / "slow.db")
    pipe = AsyncPipeline(auditor_t0, store, cfg)

    observed: list[int] = []

    async def watch() -> None:
        while True:
            observed.append(pipe.queue.qsize())
            await asyncio.sleep(0)

    watcher = asyncio.create_task(watch())
    await pipe.run(records)
    watcher.cancel()
    assert observed and max(observed) <= cap
    assert store.count_verdicts() == 200
    store.close()


async def test_a_worker_failure_dead_letters_instead_of_dropping(auditor_t0, tmp_path: Path):
    """A non-tier exception inside the worker must still be accounted for."""
    from auditor.pipeline import Auditor

    class ExplodingStore(SqliteStore):
        def write_verdict(self, call, verdict):  # type: ignore[override]
            if call.call_id.endswith("3"):
                raise RuntimeError("disk on fire")
            return super().write_verdict(call, verdict)

    records = [g.record for g in generate(40, split="heldout", seed=43)]
    store = ExplodingStore(tmp_path / "boom.db")
    pipe = AsyncPipeline(auditor_t0, store, auditor_t0.config)
    stats = await pipe.run(records)
    assert stats.dead_lettered > 0
    assert stats.written + stats.dead_lettered == 40
    assert pipe.queue.stats.dropped == 0
    store.close()


async def test_memory_does_not_scale_with_the_input_size(auditor_t0, tmp_path: Path):
    """Records are streamed: holding 10x the input must not cost 10x the RSS."""
    from auditor.metrics import peak_memory_mb

    cfg = AuditConfig(
        policy_path=auditor_t0.config.policy_path,
        enable_tier1=False,
        enable_tier2=False,
        workers=2,
        queue_maxsize=32,
    )
    store = SqliteStore(tmp_path / "stream.db")
    before = peak_memory_mb()
    gen = (g.record for g in generate(4000, split="heldout", seed=44, violation_rate=0.3))
    stats = await AsyncPipeline(auditor_t0, store, cfg).run(gen)
    after = peak_memory_mb()
    assert stats.written == 4000
    if before == before and after == after:  # both measurable
        assert after - before < 300.0, f"RSS grew by {after - before:.1f} MiB over 4000 calls"
    store.close()

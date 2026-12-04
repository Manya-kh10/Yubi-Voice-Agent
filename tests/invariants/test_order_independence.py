"""Invariant 3: arrival order must not change any per-call verdict."""

from __future__ import annotations

import random
from pathlib import Path

from auditor.pipeline import AsyncPipeline, AuditConfig
from auditor.store import SqliteStore
from generator.gen import generate


async def _hashes(auditor, records, db: Path, workers: int) -> dict[str, str]:
    cfg = AuditConfig(
        policy_path=auditor.config.policy_path,
        tier1_artifact=auditor.config.tier1_artifact,
        enable_tier1=auditor.config.enable_tier1,
        enable_tier2=auditor.config.enable_tier2,
        workers=workers,
        queue_maxsize=32,
    )
    store = SqliteStore(db)
    await AsyncPipeline(auditor, store, cfg).run(records)
    out = dict(store.iter_content_hashes())
    store.close()
    return out


async def test_shuffled_arrival_gives_identical_verdicts(auditor, tmp_path: Path):
    records = [g.record for g in generate(120, split="heldout", seed=21, violation_rate=0.6)]
    shuffled = list(records)
    random.Random(5).shuffle(shuffled)
    ordered = await _hashes(auditor, records, tmp_path / "in-order.db", workers=1)
    out_of_order = await _hashes(auditor, shuffled, tmp_path / "shuffled.db", workers=4)
    assert ordered == out_of_order


async def test_worker_count_does_not_change_verdicts(auditor, tmp_path: Path):
    records = [g.record for g in generate(80, split="heldout", seed=22, violation_rate=0.6)]
    one = await _hashes(auditor, records, tmp_path / "w1.db", workers=1)
    eight = await _hashes(auditor, records, tmp_path / "w8.db", workers=8)
    assert one == eight


def test_multiprocess_path_agrees_with_in_process_path(auditor, full_config):
    """The bench driver and the async driver must not disagree."""
    from auditor.ingest import parse_record
    from auditor.pipeline import run_multiprocess

    calls = list(generate(60, split="heldout", seed=23, violation_rate=0.6))
    records = [g.record for g in calls]
    expected = {}
    for raw in records:
        record, _ = parse_record(raw)
        expected[record.call_id] = auditor.audit(record).verdict.content_hash
    results, _ = run_multiprocess(records, full_config, processes=2, chunk_size=10)
    got = {r["call_id"]: r["content_hash"] for r in results if "content_hash" in r}
    assert got == expected


def test_turn_order_within_a_call_does_matter(auditor_t0, call_builder):
    """Sanity check on the above: ordering rules are genuinely order-sensitive."""
    verified_first = call_builder(
        [
            ("agent", "Thank you for confirming your details, verification complete"),
            ("agent", "Your outstanding amount is Rs 42,500 as of today"),
        ]
    )
    disclosed_first = call_builder(
        [
            ("agent", "Your outstanding amount is Rs 42,500 as of today"),
            ("agent", "Thank you for confirming your details, verification complete"),
        ]
    )
    a = {v.rule_id for v in auditor_t0.audit(verified_first).verdict.violations}
    b = {v.rule_id for v in auditor_t0.audit(disclosed_first).verdict.violations}
    assert "IDENTITY_BEFORE_DEBT_DISCLOSURE" not in a
    assert "IDENTITY_BEFORE_DEBT_DISCLOSURE" in b

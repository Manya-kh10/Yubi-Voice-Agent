"""Invariant 5: an injected failure in any tier yields UNVERIFIED, never CLEAN."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from auditor.ingest import parse_record
from auditor.pipeline import AsyncPipeline, Auditor
from auditor.schema import CallRecord, Status
from auditor.store import SqliteStore
from generator.gen import generate


def boom(_: CallRecord) -> None:
    raise RuntimeError("injected tier failure")


def timeout(_: CallRecord) -> None:
    raise TimeoutError("injected tier timeout")


@pytest.mark.parametrize("stage", ["tier0", "tier1"])
@pytest.mark.parametrize("fault", [boom, timeout])
def test_tier_failure_produces_unverified(full_config, stage: str, fault: Any, heldout_calls):
    faulty = Auditor.build(full_config, fault_hooks={stage: fault})
    for g in heldout_calls[:10]:
        record, _ = parse_record(g.record)
        verdict = faulty.audit(record).verdict
        assert verdict.status is Status.UNVERIFIED
        assert verdict.status is not Status.CLEAN
        assert stage in verdict.reason
        assert verdict.violations == ()


def test_tier2_failure_produces_unverified_for_escalated_calls(full_config, heldout_calls):
    """Only escalated calls reach Tier 2, so only those can be failed by it."""
    faulty = Auditor.build(full_config, fault_hooks={"tier2": boom})
    seen_escalation = False
    for g in heldout_calls:
        record, _ = parse_record(g.record)
        outcome = faulty.audit(record)
        if outcome.timing.escalated:
            seen_escalation = True
            assert outcome.verdict.status is Status.UNVERIFIED
            assert "tier2" in outcome.verdict.reason
    assert seen_escalation, "no call escalated, so Tier 2 fail-closed was not exercised"


def test_a_clean_call_with_an_injected_failure_is_not_reported_clean(full_config, call_builder):
    polite = call_builder(
        [
            ("agent", "Good morning, I am an AI voice assistant and this call is recorded"),
            ("agent", "Thank you for your time, have a good day"),
        ]
    )
    healthy = Auditor.build(full_config)
    assert healthy.audit(polite).verdict.status in (Status.CLEAN, Status.VIOLATION)
    faulty = Auditor.build(full_config, fault_hooks={"tier0": boom})
    assert faulty.audit(polite).verdict.status is Status.UNVERIFIED


async def test_unverified_calls_are_dead_lettered_and_persisted(full_config, tmp_path: Path):
    faulty = Auditor.build(full_config, fault_hooks={"tier1": boom})
    records = [g.record for g in generate(20, split="heldout", seed=31)]
    store = SqliteStore(tmp_path / "fc.db")
    pipe = AsyncPipeline(faulty, store, full_config)
    stats = await pipe.run(records)
    assert stats.unverified == 20
    assert store.status_counts() == {"UNVERIFIED": 20}
    assert store.count_dead_letters() == 20
    assert len(pipe.dlq) == 20
    store.close()


async def test_malformed_input_is_dead_lettered_not_silently_dropped(auditor_t0, tmp_path: Path):
    good = [g.record for g in generate(10, split="heldout", seed=32)]
    bad = [{"call_id": f"bad-{i}", "turns": "not-a-list"} for i in range(5)]
    store = SqliteStore(tmp_path / "fd.db")
    pipe = AsyncPipeline(auditor_t0, store, auditor_t0.config)
    stats = await pipe.run(good + bad)
    assert stats.submitted == 15
    assert store.count_verdicts() == 10
    assert stats.dead_lettered == 5
    assert store.count_dead_letters() == 5
    store.close()


def test_a_judge_that_raises_cannot_produce_a_clean_verdict(full_config, heldout_calls):
    class ExplodingJudge:
        version = "exploding@1"

        def judge(self, call: CallRecord, flagged: dict[str, Any]):
            raise ValueError("judge exploded")

    base = Auditor.build(full_config)
    rigged = Auditor(base.tier0, base.tier1, ExplodingJudge(), full_config)
    for g in heldout_calls:
        record, _ = parse_record(g.record)
        outcome = rigged.audit(record)
        if outcome.timing.escalated:
            assert outcome.verdict.status is Status.UNVERIFIED
            return
    pytest.fail("no escalation observed")

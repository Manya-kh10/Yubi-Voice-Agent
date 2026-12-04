"""Invariant 10: replaying the same input over the same store changes nothing."""

from __future__ import annotations

from pathlib import Path

from auditor.pipeline import AsyncPipeline
from auditor.store import SqliteStore
from generator.gen import generate


async def test_replay_leaves_the_database_logically_unchanged(auditor, tmp_path: Path):
    records = [g.record for g in generate(100, split="heldout", seed=51, violation_rate=0.6)]
    store = SqliteStore(tmp_path / "replay.db")

    first = await AsyncPipeline(auditor, store, auditor.config).run(records)
    fingerprint = store.fingerprint()
    rows = store.count_verdicts()

    second = await AsyncPipeline(auditor, store, auditor.config).run(records)
    assert second.written == 0
    assert store.fingerprint() == fingerprint
    assert store.count_verdicts() == rows == first.written
    store.close()


async def test_replay_in_a_different_order_is_also_a_no_op(auditor_t0, tmp_path: Path):
    import random

    records = [g.record for g in generate(80, split="heldout", seed=52)]
    store = SqliteStore(tmp_path / "replay2.db")
    await AsyncPipeline(auditor_t0, store, auditor_t0.config).run(records)
    fingerprint = store.fingerprint()

    shuffled = list(records)
    random.Random(9).shuffle(shuffled)
    await AsyncPipeline(auditor_t0, store, auditor_t0.config).run(shuffled)
    assert store.fingerprint() == fingerprint
    store.close()


async def test_a_restarted_process_resumes_without_re_auditing(auditor_t0, tmp_path: Path):
    """Ingest is seeded from the store, so a restart skips what is already done."""
    records = [g.record for g in generate(60, split="heldout", seed=53)]
    db = tmp_path / "resume.db"

    store = SqliteStore(db)
    await AsyncPipeline(auditor_t0, store, auditor_t0.config).run(records[:30])
    store.close()

    reopened = SqliteStore(db)
    pipe = AsyncPipeline(auditor_t0, reopened, auditor_t0.config)
    stats = await pipe.run(records)
    assert stats.audited == 30, "already-audited calls were re-processed"
    assert pipe.ingestor.stats.duplicates == 30
    assert reopened.count_verdicts() == 60
    reopened.close()


async def test_run_metadata_is_recorded_idempotently(auditor_t0, tmp_path: Path):
    store = SqliteStore(tmp_path / "runs.db")
    store.record_run("run-a", {"seed": 1, "workers": 2})
    before = store.fingerprint()
    store.record_run("run-a", {"seed": 1, "workers": 2})
    assert store.fingerprint() == before
    store.record_run("run-b", {"seed": 2, "workers": 2})
    assert store.fingerprint() != before
    store.close()


async def test_a_rule_pack_version_bump_changes_the_content_hash(
    auditor_t0, full_config, tmp_path: Path
):
    """Replay is a no-op *for the same versions*; a policy change must be visible."""
    import yaml

    from auditor.ingest import parse_record
    from auditor.pipeline import AuditConfig, Auditor

    record, _ = parse_record(next(iter(generate(1, split="heldout", seed=54))).record)
    original = auditor_t0.audit(record).verdict

    pack = yaml.safe_load(Path(auditor_t0.config.policy_path).read_text(encoding="utf-8"))
    pack["version"] = "999.0.0"
    bumped = tmp_path / "bumped.yaml"
    bumped.write_text(yaml.safe_dump(pack, sort_keys=False), encoding="utf-8")

    other = Auditor.build(
        AuditConfig(policy_path=str(bumped), enable_tier1=False, enable_tier2=False)
    )
    assert other.audit(record).verdict.content_hash != original.content_hash

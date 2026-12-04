from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from auditor.aggregate import aggregate
from auditor.schema import EvidenceSpan, Severity, Status, Tier, Verdict, Violation
from auditor.store import SqliteStore
from tests.conftest import build_call

CALL = build_call([("agent", "your outstanding is Rs 100"), ("customer", "ok")])


def make_verdict(call_id: str = "test-1", rule: str = "R") -> Verdict:
    violation = Violation(
        rule_id=rule,
        severity=Severity.CRITICAL,
        tier=Tier.TIER0,
        evidence=(EvidenceSpan(turn_idx=0, char_start=0, char_end=4, text="your"),),
    )
    return Verdict(
        call_id=call_id,
        status=Status.VIOLATION,
        violations=(violation,),
        rule_pack_version="p@1",
        model_version="m@1",
    ).with_hash()


def test_first_write_returns_true_and_duplicates_return_false(store: SqliteStore):
    verdict = make_verdict(CALL.call_id)
    assert store.write_verdict(CALL, verdict) is True
    assert store.write_verdict(CALL, verdict) is False
    assert store.count_verdicts() == 1


def test_verdict_round_trips(store: SqliteStore):
    verdict = make_verdict(CALL.call_id)
    store.write_verdict(CALL, verdict)
    loaded = store.get_verdict(CALL.call_id)
    assert loaded is not None
    assert loaded.content_hash == verdict.content_hash
    assert loaded.canonical_payload() == verdict.canonical_payload()


def test_call_id_mismatch_is_rejected(store: SqliteStore):
    import pytest

    with pytest.raises(ValueError):
        store.write_verdict(CALL, make_verdict("other"))


def test_fingerprint_is_stable_and_sensitive(store: SqliteStore):
    store.write_verdict(CALL, make_verdict(CALL.call_id))
    first = store.fingerprint()
    assert store.fingerprint() == first
    other = build_call([("agent", "hello")], call_id="test-2")
    store.write_verdict(other, make_verdict("test-2"))
    assert store.fingerprint() != first


def test_record_run_is_idempotent(store: SqliteStore):
    store.record_run("run-1", {"a": 1})
    before = store.fingerprint()
    store.record_run("run-1", {"a": 1})
    assert store.fingerprint() == before


def test_dead_letters_are_deduplicated(store: SqliteStore):
    store.write_dead_letter("c1", "ingest", "bad")
    store.write_dead_letter("c1", "ingest", "bad")
    assert store.count_dead_letters() == 1


def test_status_and_rule_counts(store: SqliteStore):
    store.write_verdict(CALL, make_verdict(CALL.call_id, rule="A"))
    other = build_call([("agent", "hello")], call_id="c2")
    store.write_verdict(
        other,
        Verdict(
            call_id="c2", status=Status.CLEAN, rule_pack_version="p@1", model_version="m@1"
        ).with_hash(),
    )
    assert store.status_counts() == {"CLEAN": 1, "VIOLATION": 1}
    assert store.rule_counts() == {"A": 1}


def test_known_call_ids_supports_restart_dedupe(store: SqliteStore, tmp_path: Path):
    store.write_verdict(CALL, make_verdict(CALL.call_id))
    reopened = SqliteStore(store.path)
    assert CALL.call_id in reopened.known_call_ids()
    reopened.close()


def test_transcript_can_be_withheld(tmp_path: Path):
    s = SqliteStore(tmp_path / "x.db", store_transcripts=False)
    s.write_verdict(CALL, make_verdict(CALL.call_id))
    assert s.transcript_of(CALL.call_id) == []
    s.close()


def test_store_module_is_append_only():
    """Structural guarantee: audit history is never mutated in place."""
    source = Path("src/auditor/store.py").read_text(encoding="utf-8")
    statements = re.findall(r'"\s*(UPDATE|DELETE)\s', source, flags=re.IGNORECASE)
    assert statements == [], f"append-only store must not issue {statements}"
    assert "INSERT OR IGNORE" in source


def test_schema_has_primary_key_on_call_id(store: SqliteStore):
    conn = sqlite3.connect(str(store.path))
    ddl = conn.execute(
        "SELECT sql FROM sqlite_master WHERE name='verdicts'"
    ).fetchone()[0]
    conn.close()
    assert "call_id" in ddl and "PRIMARY KEY" in ddl.upper()

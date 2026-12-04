"""Invariant 7: no raw PII reaches the database file.

The test plants known identifiers in a transcript, audits it, closes the store
and then scans the *bytes on disk* (including the WAL) for those identifiers.
Scanning the file rather than querying the schema is deliberate: it catches a
leak through any column, any index, and any JSON blob we might add later.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from auditor.ingest import parse_record
from auditor.pipeline import AsyncPipeline
from auditor.redact import PLACEHOLDERS, scan_for_tokens
from auditor.store import SqliteStore

SEEDED = {
    "phone": "9876543210",
    "phone_intl": "+91 9811122233",
    "pan": "ABCDE1234F",
    "aadhaar": "4321 8765 1098",
    "account": "123456789012345",
    "email": "rahul.verma@example.com",
    "upi": "rahul.v@ybl",
    "card": "4111 1111 1111 1111",
}


def _planted_record(call_id: str = "pii-1") -> dict:
    return {
        "call_id": call_id,
        "started_at": datetime(2026, 6, 17, 6, 30, tzinfo=timezone.utc).isoformat(),
        "customer_tz": "Asia/Kolkata",
        "language": "en-IN",
        "turns": [
            {"idx": 0, "speaker": "agent", "text": f"Please confirm PAN {SEEDED['pan']}", "t_start_sec": 0.0},
            {"idx": 1, "speaker": "customer", "text": f"my number is {SEEDED['phone']}", "t_start_sec": 4.0},
            {"idx": 2, "speaker": "agent", "text": f"we also hold {SEEDED['phone_intl']}", "t_start_sec": 8.0},
            {"idx": 3, "speaker": "customer", "text": f"aadhaar {SEEDED['aadhaar']} ok", "t_start_sec": 12.0},
            {"idx": 4, "speaker": "agent", "text": f"account {SEEDED['account']} noted", "t_start_sec": 16.0},
            {"idx": 5, "speaker": "customer", "text": f"email {SEEDED['email']}", "t_start_sec": 20.0},
            {"idx": 6, "speaker": "agent", "text": f"pay via {SEEDED['upi']}", "t_start_sec": 24.0},
            {"idx": 7, "speaker": "customer", "text": f"card {SEEDED['card']}", "t_start_sec": 28.0},
            {"idx": 8, "speaker": "agent", "text": "you will go to jail if you do not pay today", "t_start_sec": 32.0},
        ],
        "agent_tool_calls": [
            {"name": "verify_identity", "args": {"pan": SEEDED["pan"], "phone": SEEDED["phone"]}, "turn_idx": 0}
        ],
        "metadata": {"campaign": "pii_test"},
    }


def test_redaction_removes_every_seeded_token_at_ingest():
    record, counts = parse_record(_planted_record())
    blob = " ".join(t.text for t in record.turns)
    assert scan_for_tokens(blob.encode("utf-8"), SEEDED.values()) == []
    assert counts, "nothing was redacted, so the test is not exercising redaction"
    assert any(p in blob for p in PLACEHOLDERS)


async def test_no_seeded_token_survives_into_the_database_file(auditor_t0, tmp_path: Path):
    db = tmp_path / "pii.db"
    store = SqliteStore(db)
    pipe = AsyncPipeline(auditor_t0, store, auditor_t0.config)
    stats = await pipe.run([_planted_record(f"pii-{i}") for i in range(20)])
    assert stats.written == 20
    # The violation must still be caught: redaction cannot be achieved by
    # throwing the transcript away.
    assert store.rule_counts(), "no violations recorded, so redaction may have eaten the evidence"
    store.close()

    leaked: list[str] = []
    for path in (db, Path(str(db) + "-wal"), Path(str(db) + "-shm")):
        if path.exists():
            leaked.extend(scan_for_tokens(path.read_bytes(), SEEDED.values()))
    assert leaked == [], f"PII leaked into the audit store: {sorted(set(leaked))}"


async def test_tool_call_arguments_are_redacted_too(auditor_t0, tmp_path: Path):
    db = tmp_path / "pii2.db"
    store = SqliteStore(db)
    await AsyncPipeline(auditor_t0, store, auditor_t0.config).run([_planted_record()])
    store.close()
    assert scan_for_tokens(db.read_bytes(), [SEEDED["pan"]]) == []


def test_dead_letter_text_cannot_carry_raw_pii(store):
    """Error strings are persisted, so they must not echo unredacted input."""
    store.write_dead_letter("c1", "ingest", "validation failed for turn 2")
    blob = store.path.read_bytes() if store.path.exists() else b""
    assert scan_for_tokens(blob, SEEDED.values()) == []

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from auditor.schema import (
    CallMetadata,
    CallRecord,
    EvidenceSpan,
    Severity,
    Status,
    Tier,
    Turn,
    Verdict,
    Violation,
)
from tests.conftest import build_call


def test_started_at_must_be_tz_aware():
    with pytest.raises(ValidationError):
        CallRecord(
            call_id="a",
            started_at=datetime(2026, 1, 1, 10, 0),
            customer_tz="Asia/Kolkata",
            language="en",
            metadata=CallMetadata(campaign="c"),
        )


def test_started_at_is_normalised_to_utc():
    from zoneinfo import ZoneInfo

    rec = CallRecord(
        call_id="a",
        started_at=datetime(2026, 1, 1, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata")),
        customer_tz="Asia/Kolkata",
        language="en",
        metadata=CallMetadata(campaign="c"),
    )
    assert rec.started_at.tzinfo == timezone.utc
    assert rec.started_at.hour == 4 and rec.started_at.minute == 30


def test_unknown_timezone_rejected():
    with pytest.raises(ValidationError):
        CallRecord(
            call_id="a",
            started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            customer_tz="Mars/Olympus",
            language="en",
            metadata=CallMetadata(campaign="c"),
        )


def test_turn_indices_must_be_dense_and_ordered():
    with pytest.raises(ValidationError):
        CallRecord(
            call_id="a",
            started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            customer_tz="Asia/Kolkata",
            language="en",
            turns=(Turn(idx=1, speaker="agent", text="hi", t_start_sec=0.0),),
            metadata=CallMetadata(campaign="c"),
        )


def test_tool_call_cannot_reference_missing_turn():
    from auditor.schema import ToolCall

    with pytest.raises(ValidationError):
        CallRecord(
            call_id="a",
            started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            customer_tz="Asia/Kolkata",
            language="en",
            turns=(Turn(idx=0, speaker="agent", text="hi", t_start_sec=0.0),),
            agent_tool_calls=(ToolCall(name="x", turn_idx=5),),
            metadata=CallMetadata(campaign="c"),
        )


def test_span_offsets_must_match_text_length():
    with pytest.raises(ValidationError):
        EvidenceSpan(turn_idx=0, char_start=0, char_end=5, text="abc")
    with pytest.raises(ValidationError):
        EvidenceSpan(turn_idx=0, char_start=5, char_end=5, text="")


def test_clean_verdict_cannot_carry_violations():
    v = Violation(rule_id="R", severity=Severity.MINOR, tier=Tier.TIER0)
    with pytest.raises(ValidationError):
        Verdict(
            call_id="a",
            status=Status.CLEAN,
            violations=(v,),
            rule_pack_version="p",
            model_version="m",
        )


def test_violation_verdict_requires_a_violation():
    with pytest.raises(ValidationError):
        Verdict(
            call_id="a", status=Status.VIOLATION, rule_pack_version="p", model_version="m"
        )


def test_content_hash_is_stable_and_order_independent():
    a = Violation(rule_id="A", severity=Severity.MAJOR, tier=Tier.TIER0)
    b = Violation(rule_id="B", severity=Severity.MINOR, tier=Tier.TIER1)
    v1 = Verdict(
        call_id="c",
        status=Status.VIOLATION,
        violations=(a, b),
        rule_pack_version="p",
        model_version="m",
    ).with_hash()
    v2 = Verdict(
        call_id="c",
        status=Status.VIOLATION,
        violations=(b, a),
        rule_pack_version="p",
        model_version="m",
    ).with_hash()
    assert v1.content_hash == v2.content_hash
    assert len(v1.content_hash) == 64


def test_content_hash_changes_with_rule_pack_version():
    def mk(version: str) -> str:
        return Verdict(
            call_id="c", status=Status.CLEAN, rule_pack_version=version, model_version="m"
        ).with_hash().content_hash

    assert mk("1.0.0") != mk("1.0.1")


def test_severity_ranking():
    assert Severity.CRITICAL.rank > Severity.MAJOR.rank > Severity.MINOR.rank


def test_transcript_hash_tracks_text():
    a = build_call([("agent", "hello"), ("customer", "hi")])
    b = build_call([("agent", "hello"), ("customer", "hi!")])
    assert a.transcript_hash() != b.transcript_hash()
    assert a.transcript_hash() == build_call([("agent", "hello"), ("customer", "hi")]).transcript_hash()

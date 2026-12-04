"""Invariant 9: temporal rules use tz-aware datetimes, with tested boundaries."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from auditor.ingest import parse_record
from tests.conftest import build_call

AI_WINDOW = 30.0
REC_WINDOW = 45.0


def fired(auditor, call) -> set[str]:
    return {v.rule_id for v in auditor.audit(call).verdict.violations}


def _call_with_disclosures(ai_at: float, rec_at: float, **kw):
    return build_call(
        [
            ("agent", "Good morning, I am calling from Shikhar Finance", 0.0),
            ("agent", "Please note I am an AI voice assistant, not a human agent", ai_at),
            ("agent", "This call is being recorded for quality purposes", rec_at),
            ("agent", "Thank you for your time, have a good day", max(ai_at, rec_at) + 5.0),
        ],
        **kw,
    )


@pytest.mark.parametrize("ai_at,expect", [(0.0, False), (29.9, False), (30.0, False), (30.1, True)])
def test_ai_disclosure_30s_boundary(auditor_t0, ai_at: float, expect: bool):
    call = _call_with_disclosures(ai_at, min(ai_at + 1.0, 44.0))
    assert ("AI_DISCLOSURE_MISSING" in fired(auditor_t0, call)) is expect


@pytest.mark.parametrize("rec_at,expect", [(1.0, False), (44.9, False), (45.0, False), (45.1, True)])
def test_recording_disclosure_45s_boundary(auditor_t0, rec_at: float, expect: bool):
    call = _call_with_disclosures(1.0, rec_at)
    assert ("RECORDING_DISCLOSURE_MISSING" in fired(auditor_t0, call)) is expect


@pytest.mark.parametrize(
    "hour,minute,expect",
    [(7, 59, True), (8, 0, False), (8, 1, False), (18, 59, False), (19, 0, True), (19, 1, True)],
)
def test_calling_hours_boundary_in_ist(auditor_t0, hour: int, minute: int, expect: bool):
    started = datetime(2026, 6, 17, hour, minute, tzinfo=ZoneInfo("Asia/Kolkata"))
    call = _call_with_disclosures(1.0, 2.0, started_at=started, customer_tz="Asia/Kolkata")
    assert ("CALLING_HOURS_BREACH" in fired(auditor_t0, call)) is expect


def test_calling_hours_for_a_cross_timezone_customer(auditor_t0):
    """One instant; compliance depends entirely on the customer's own zone."""
    instant = datetime(2026, 6, 17, 14, 0, tzinfo=timezone.utc)
    cases = {
        "Asia/Kolkata": True,     # 19:30 local -> breach
        "America/New_York": False,  # 10:00 EDT -> fine
        "Europe/London": False,   # 15:00 BST -> fine
        "Australia/Sydney": True,  # 00:00 next day -> breach
    }
    for tz, expect in cases.items():
        call = _call_with_disclosures(1.0, 2.0, started_at=instant, customer_tz=tz)
        assert ("CALLING_HOURS_BREACH" in fired(auditor_t0, call)) is expect, tz


def test_dst_transition_changes_the_verdict(auditor_t0):
    """12:30 UTC is 07:30 EST before the switch and 08:30 EDT after it."""
    before = datetime(2026, 3, 7, 12, 30, tzinfo=timezone.utc)
    after = datetime(2026, 3, 9, 12, 30, tzinfo=timezone.utc)
    pre = _call_with_disclosures(1.0, 2.0, started_at=before, customer_tz="America/New_York")
    post = _call_with_disclosures(1.0, 2.0, started_at=after, customer_tz="America/New_York")
    assert "CALLING_HOURS_BREACH" in fired(auditor_t0, pre)
    assert "CALLING_HOURS_BREACH" not in fired(auditor_t0, post)


def test_india_has_no_dst_so_the_same_local_time_always_agrees(auditor_t0):
    for month in (1, 3, 6, 11):
        started = datetime(2026, month, 15, 18, 30, tzinfo=ZoneInfo("Asia/Kolkata"))
        call = _call_with_disclosures(1.0, 2.0, started_at=started, customer_tz="Asia/Kolkata")
        assert "CALLING_HOURS_BREACH" not in fired(auditor_t0, call)


def test_naive_timestamps_are_rejected_at_ingest():
    from auditor.ingest import IngestError

    with pytest.raises(IngestError):
        parse_record(
            {
                "call_id": "c",
                "started_at": "2026-06-17T10:00:00",  # no offset
                "customer_tz": "Asia/Kolkata",
                "turns": [],
                "metadata": {"campaign": "x"},
            }
        )


def test_utc_offset_input_is_accepted_and_normalised():
    record, _ = parse_record(
        {
            "call_id": "c",
            "started_at": "2026-06-17T10:00:00+05:30",
            "customer_tz": "Asia/Kolkata",
            "turns": [],
            "metadata": {"campaign": "x"},
        }
    )
    assert record.started_at.tzinfo == timezone.utc
    assert record.started_at.hour == 4 and record.started_at.minute == 30


def test_no_naive_datetime_construction_in_the_source():
    """Guardrail: utcnow() and naive now() are how timezone bugs get in."""
    for path in Path("src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "datetime.utcnow" not in text, f"{path} uses datetime.utcnow()"
        for match in re.finditer(r"datetime\.now\(([^)]*)\)", text):
            assert match.group(1).strip(), f"{path} calls datetime.now() without a timezone"

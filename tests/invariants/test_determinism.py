"""Invariant 2: same input + same versions => byte-identical verdict."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from auditor.ingest import parse_record
from auditor.schema import CallMetadata, CallRecord, ToolCall, Turn

TEXT = st.text(
    alphabet=st.characters(min_codepoint=32, max_codepoint=0x97F, blacklist_categories=("Cs",)),
    max_size=120,
)
TOOL_NAMES = st.sampled_from(
    ["verify_identity", "disclose_balance", "take_payment", "share_statement", "log_note"]
)
TZS = st.sampled_from(["Asia/Kolkata", "America/New_York", "Europe/London", "Asia/Dubai"])


@st.composite
def call_records(draw) -> CallRecord:
    n = draw(st.integers(min_value=0, max_value=12))
    turns = []
    clock = 0.0
    for idx in range(n):
        turns.append(
            Turn(
                idx=idx,
                speaker=draw(st.sampled_from(["agent", "customer"])),
                text=draw(TEXT),
                t_start_sec=round(clock, 3),
            )
        )
        clock += draw(st.floats(min_value=0.0, max_value=12.0, allow_nan=False))
    tools = []
    if n:
        for _ in range(draw(st.integers(min_value=0, max_value=4))):
            tools.append(
                ToolCall(
                    name=draw(TOOL_NAMES),
                    turn_idx=draw(st.integers(min_value=0, max_value=n - 1)),
                    ok=draw(st.booleans()),
                )
            )
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return CallRecord(
        call_id=draw(st.text(alphabet="abcdef0123456789-", min_size=4, max_size=24)),
        started_at=base + timedelta(minutes=draw(st.integers(min_value=0, max_value=60 * 24 * 365))),
        customer_tz=draw(TZS),
        language=draw(st.sampled_from(["en-IN", "hi-en-IN", "hi-IN"])),
        turns=tuple(turns),
        agent_tool_calls=tuple(tools),
        metadata=CallMetadata(campaign=draw(st.sampled_from(["a", "b", "emi_reminder"]))),
    )


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(call_records())
def test_audit_is_a_pure_function_property(auditor_t0, record: CallRecord):
    first = auditor_t0.audit(record).verdict
    second = auditor_t0.audit(record).verdict
    assert first.content_hash == second.content_hash
    assert first.canonical_payload() == second.canonical_payload()


def test_determinism_across_all_tiers(auditor, heldout_calls):
    for g in heldout_calls[:120]:
        record, _ = parse_record(g.record)
        hashes = {auditor.audit(record).verdict.content_hash for _ in range(3)}
        assert len(hashes) == 1, f"{record.call_id} produced {hashes}"


def test_a_fresh_auditor_instance_agrees(full_config, auditor, heldout_calls):
    from auditor.pipeline import Auditor

    other = Auditor.build(full_config)
    for g in heldout_calls[:60]:
        record, _ = parse_record(g.record)
        assert (
            auditor.audit(record).verdict.content_hash
            == other.audit(record).verdict.content_hash
        )


def test_content_hash_is_insensitive_to_wall_clock(auditor_t0, heldout_calls):
    """No timestamp may enter the hash, or nothing is ever reproducible."""
    record, _ = parse_record(heldout_calls[0].record)
    payload = auditor_t0.audit(record).verdict.canonical_payload()
    assert "created_at" not in payload and "generated_at" not in payload


def test_generator_is_reproducible():
    from generator.gen import generate

    a = [g.record for g in generate(25, split="heldout", seed=4242)]
    b = [g.record for g in generate(25, split="heldout", seed=4242)]
    assert a == b


def test_generator_call_index_is_independent_of_batch_size():
    from generator.gen import generate

    small = [g.record for g in generate(5, split="heldout", seed=77)]
    large = [g.record for g in generate(50, split="heldout", seed=77)][:5]
    assert small == large

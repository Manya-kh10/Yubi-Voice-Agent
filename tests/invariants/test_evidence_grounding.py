"""Invariant 6: every cited span exists verbatim at the stated offsets."""

from __future__ import annotations

from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from auditor.aggregate import verify_span
from auditor.ingest import parse_record
from auditor.interfaces import JudgeResult
from auditor.pipeline import Auditor
from auditor.schema import CallRecord, EvidenceSpan, Severity, Tier, Violation
from tests.invariants.test_determinism import call_records


def assert_grounded(record: CallRecord, verdict) -> None:
    for v in verdict.violations:
        for span in v.evidence:
            assert span.turn_idx < len(record.turns), f"{v.rule_id} cites a missing turn"
            text = record.turns[span.turn_idx].text
            assert (
                text[span.char_start : span.char_end] == span.text
            ), f"{v.rule_id} span does not match the transcript"
            assert verify_span(record, span)


def test_all_tiers_ground_their_evidence(auditor, heldout_calls):
    checked = 0
    for g in heldout_calls:
        record, _ = parse_record(g.record)
        verdict = auditor.audit(record).verdict
        assert_grounded(record, verdict)
        checked += sum(len(v.evidence) for v in verdict.violations)
    assert checked > 100, "too few spans cited to call this a test"


@settings(max_examples=80, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(call_records())
def test_grounding_property(auditor_t0, record: CallRecord):
    assert_grounded(record, auditor_t0.audit(record).verdict)


def test_a_judge_that_fabricates_spans_is_discarded_and_logged(full_config, call_builder):
    """The judge boundary is untrusted: we re-check, we do not take its word."""

    class LyingJudge:
        version = "lying@1"

        def judge(self, call: CallRecord, flagged: dict[str, Any]) -> JudgeResult:
            return JudgeResult(
                violations=[
                    Violation(
                        rule_id="JUDGE_MADE_UP",
                        severity=Severity.MAJOR,
                        tier=Tier.TIER2,
                        evidence=(
                            EvidenceSpan(
                                turn_idx=0, char_start=0, char_end=11, text="NEVER SAID!"
                            ),
                        ),
                        confidence=0.99,
                    )
                ],
                version=self.version,
            )

    call = call_builder([("agent", "hello there"), ("customer", "who is this")])
    base = Auditor.build(full_config)
    rigged = Auditor(base.tier0, base.tier1, LyingJudge(), full_config)
    # Force escalation for this one call regardless of the Tier 1 score.
    rigged.config.uncertain_band = (-1.0, 2.0)
    outcome = rigged.audit(call)
    assert "JUDGE_MADE_UP" not in {v.rule_id for v in outcome.verdict.violations}
    assert outcome.stats.violations_dropped >= 1
    assert any("JUDGE_MADE_UP" in r for r in outcome.stats.reasons)


def test_a_judge_quoting_the_transcript_correctly_is_kept(full_config, call_builder):
    class HonestJudge:
        version = "honest@1"

        def judge(self, call: CallRecord, flagged: dict[str, Any]) -> JudgeResult:
            text = call.turns[0].text
            return JudgeResult(
                violations=[
                    Violation(
                        rule_id="JUDGE_HONEST",
                        severity=Severity.MAJOR,
                        tier=Tier.TIER2,
                        evidence=(
                            EvidenceSpan(
                                turn_idx=0, char_start=0, char_end=len(text), text=text
                            ),
                        ),
                        confidence=0.7,
                    )
                ],
                version=self.version,
            )

    call = call_builder([("agent", "hello there")])
    base = Auditor.build(full_config)
    rigged = Auditor(base.tier0, base.tier1, HonestJudge(), full_config)
    rigged.config.uncertain_band = (-1.0, 2.0)
    outcome = rigged.audit(call)
    assert "JUDGE_HONEST" in {v.rule_id for v in outcome.verdict.violations}
    assert_grounded(call, outcome.verdict)


def test_persisted_evidence_is_still_grounded_after_a_round_trip(auditor, store, heldout_calls):
    for g in heldout_calls[:60]:
        record, _ = parse_record(g.record)
        store.write_verdict(record, auditor.audit(record).verdict)
    transcripts = {}
    for call_id, _rule, turn_idx, start, end, text in store.iter_evidence():
        if call_id not in transcripts:
            transcripts[call_id] = store.transcript_of(call_id)
        turns = transcripts[call_id]
        assert turns, f"no transcript stored for {call_id}"
        assert turns[turn_idx][2][start:end] == text

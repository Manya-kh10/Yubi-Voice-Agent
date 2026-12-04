from __future__ import annotations

from auditor.aggregate import (
    AggregateStats,
    aggregate,
    clamp,
    ground_violation,
    merge,
    unverified,
    verify_span,
)
from auditor.schema import EvidenceSpan, Severity, Status, Tier, Violation
from tests.conftest import build_call

CALL = build_call([("agent", "hello there"), ("customer", "who is this")])


def span(turn: int, a: int, b: int, text: str) -> EvidenceSpan:
    return EvidenceSpan(turn_idx=turn, char_start=a, char_end=b, text=text)


def v(rule_id="R", severity=Severity.MAJOR, tier=Tier.TIER0, evidence=(), confidence=1.0):
    return Violation(
        rule_id=rule_id, severity=severity, tier=tier, evidence=tuple(evidence),
        confidence=confidence,
    )


def test_verify_span_accepts_exact_quotes_and_rejects_everything_else():
    assert verify_span(CALL, span(0, 0, 5, "hello"))
    assert not verify_span(CALL, span(0, 0, 5, "HELLO"))
    assert not verify_span(CALL, span(0, 1, 6, "hello"))
    assert not verify_span(CALL, span(9, 0, 5, "hello"))
    # Offsets past the end of the turn. (A span whose text length disagrees with
    # its offsets cannot even be constructed -- the schema rejects it -- so the
    # only way to overrun a turn is a correctly-sized span that is too long.)
    assert not verify_span(CALL, span(0, 0, 40, "x" * 40))


def test_tier2_violation_with_only_ungrounded_spans_is_discarded():
    stats = AggregateStats()
    bad = v(tier=Tier.TIER2, evidence=[span(0, 0, 5, "WRONG")])
    assert ground_violation(CALL, bad, stats) is None
    assert stats.violations_dropped == 1


def test_tier2_violation_without_any_evidence_is_discarded():
    stats = AggregateStats()
    assert ground_violation(CALL, v(tier=Tier.TIER2), stats) is None


def test_tier0_violation_without_evidence_is_kept():
    """Absence rules (a missing disclosure, calling hours) have nothing to quote."""
    stats = AggregateStats()
    kept = ground_violation(CALL, v(tier=Tier.TIER0), stats)
    assert kept is not None and stats.violations_dropped == 0


def test_mixed_evidence_keeps_only_the_grounded_spans():
    stats = AggregateStats()
    mixed = v(tier=Tier.TIER1, evidence=[span(0, 0, 5, "hello"), span(0, 0, 5, "WRONG")])
    kept = ground_violation(CALL, mixed, stats)
    assert kept is not None and len(kept.evidence) == 1 and stats.spans_dropped == 1


def test_probabilistic_tiers_cannot_emit_critical():
    stats = AggregateStats()
    assert clamp(v(severity=Severity.CRITICAL, tier=Tier.TIER1), stats).severity is Severity.MAJOR
    assert clamp(v(severity=Severity.CRITICAL, tier=Tier.TIER2), stats).severity is Severity.MAJOR
    assert clamp(v(severity=Severity.CRITICAL, tier=Tier.TIER0), stats).severity is Severity.CRITICAL
    assert stats.severities_clamped == 2


def test_merge_takes_max_severity_and_most_authoritative_tier():
    merged = merge([
        v(rule_id="R", severity=Severity.CRITICAL, tier=Tier.TIER0),
        v(rule_id="R", severity=Severity.MINOR, tier=Tier.TIER1),
    ])
    assert len(merged) == 1
    assert merged[0].severity is Severity.CRITICAL and merged[0].tier is Tier.TIER0


def test_merge_unions_evidence_and_dedupes():
    merged = merge([
        v(rule_id="R", evidence=[span(0, 0, 5, "hello")]),
        v(rule_id="R", tier=Tier.TIER1, evidence=[span(0, 0, 5, "hello"), span(0, 6, 11, "there")]),
    ])
    assert len(merged[0].evidence) == 2


def test_merge_keeps_max_confidence():
    merged = merge([v(rule_id="R", confidence=0.2), v(rule_id="R", tier=Tier.TIER1, confidence=0.9)])
    assert merged[0].confidence == 0.9


def test_aggregate_clean_when_nothing_fires():
    verdict, _ = aggregate(CALL, [], [], [], "p", "m")
    assert verdict.status is Status.CLEAN and verdict.content_hash


def test_aggregate_violation_sorted_and_hashed():
    verdict, _ = aggregate(
        CALL, [v(rule_id="B"), v(rule_id="A", severity=Severity.CRITICAL)], [], [], "p", "m"
    )
    assert verdict.status is Status.VIOLATION
    assert [x.rule_id for x in verdict.violations] == ["A", "B"]


def test_any_failure_yields_unverified_not_clean():
    verdict, _ = aggregate(CALL, [], [], [], "p", "m", failures=["tier1: boom"])
    assert verdict.status is Status.UNVERIFIED and "boom" in verdict.reason


def test_failure_suppresses_findings_rather_than_reporting_a_partial_audit():
    verdict, _ = aggregate(
        CALL, [v(severity=Severity.CRITICAL)], [], [], "p", "m", failures=["tier2: timeout"]
    )
    assert verdict.status is Status.UNVERIFIED and verdict.violations == ()


def test_unverified_helper_is_hashed():
    u = unverified("c1", "unparseable", "p", "m")
    assert u.status is Status.UNVERIFIED and len(u.content_hash) == 64

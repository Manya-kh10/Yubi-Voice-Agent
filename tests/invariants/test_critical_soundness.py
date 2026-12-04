"""Invariant 4: critical-rule soundness.

Two separate claims:

1. On spec-clean HELDOUT transcripts, Tier 0 recall for every critical rule is
   100%. "Spec-clean" means HELDOUT template families and HELDOUT phrasing
   frames with no ASR corruption applied -- i.e. genuinely out of sample, but
   not deliberately garbled. Degradation under corruption is *measured*
   (see ``tests/test_generalization.py`` and ``make bench``), not asserted.
2. No probabilistic tier can downgrade, soften or remove a Tier 0 finding.
"""

from __future__ import annotations

import collections

from auditor.aggregate import aggregate
from auditor.ingest import parse_record
from auditor.schema import EvidenceSpan, Severity, Status, Tier, Violation
from generator.gen import generate


def test_tier0_has_full_recall_on_spec_clean_heldout_criticals(auditor_t0, heldout_clean_calls):
    critical = auditor_t0.tier0.critical_rule_ids
    missed: collections.Counter[str] = collections.Counter()
    support: collections.Counter[str] = collections.Counter()
    for g in heldout_clean_calls:
        record, _ = parse_record(g.record)
        found = {v.rule_id for v in auditor_t0.audit(record).verdict.violations}
        for rule in g.labels & critical:
            support[rule] += 1
            if rule not in found:
                missed[rule] += 1
    assert sum(support.values()) > 100, "test corpus has too few critical violations to be meaningful"
    assert missed == collections.Counter(), f"missed critical violations: {dict(missed)}"
    # Every critical rule must actually be exercised, or "100% recall" is empty.
    assert set(support) == set(critical), f"unexercised critical rules: {critical - set(support)}"


def test_full_stack_keeps_every_tier0_critical(auditor, heldout_clean_calls):
    for g in heldout_clean_calls[:200]:
        record, _ = parse_record(g.record)
        tier0_only = {v.rule_id for v in auditor.tier0.evaluate(record)}
        full = {v.rule_id for v in auditor.audit(record).verdict.violations}
        assert tier0_only <= full, f"{record.call_id}: tiers 1/2 removed {tier0_only - full}"


def test_tier0_critical_severity_survives_aggregation(call_builder):
    call = call_builder([("agent", "you will go to jail if you do not pay")])
    tier0 = [
        Violation(
            rule_id="SHARED_RULE",
            severity=Severity.CRITICAL,
            tier=Tier.TIER0,
            evidence=(EvidenceSpan(turn_idx=0, char_start=16, char_end=20, text="jail"),),
        )
    ]
    # A Tier 1 and a Tier 2 opinion on the SAME rule id, both weaker.
    weaker = [
        Violation(rule_id="SHARED_RULE", severity=Severity.MINOR, tier=Tier.TIER1,
                  evidence=(EvidenceSpan(turn_idx=0, char_start=0, char_end=3, text="you"),)),
    ]
    weakest = [
        Violation(rule_id="SHARED_RULE", severity=Severity.MINOR, tier=Tier.TIER2,
                  evidence=(EvidenceSpan(turn_idx=0, char_start=0, char_end=3, text="you"),)),
    ]
    verdict, _ = aggregate(call, tier0, weaker, weakest, "p", "m")
    assert verdict.status is Status.VIOLATION
    (merged,) = verdict.violations
    assert merged.severity is Severity.CRITICAL and merged.tier is Tier.TIER0


def test_no_tier1_or_tier2_violation_is_ever_critical(auditor, heldout_calls):
    for g in heldout_calls:
        record, _ = parse_record(g.record)
        for v in auditor.audit(record).verdict.violations:
            if v.tier is not Tier.TIER0:
                assert v.severity is not Severity.CRITICAL, f"{v.rule_id} escalated to critical"


def test_tier1_and_tier2_rule_ids_are_namespaced_apart_from_tier0(auditor, heldout_calls):
    """A probabilistic tier must not be able to impersonate a policy rule id."""
    tier0_ids = set(auditor.tier0.rule_by_id)
    for g in heldout_calls[:150]:
        record, _ = parse_record(g.record)
        for v in auditor.audit(record).verdict.violations:
            if v.tier is not Tier.TIER0:
                assert v.rule_id not in tier0_ids


def test_disabling_tier1_never_removes_a_critical_finding(auditor, full_config, heldout_calls):
    from auditor.pipeline import AuditConfig, Auditor

    bare = Auditor.build(
        AuditConfig(
            policy_path=full_config.policy_path, enable_tier1=False, enable_tier2=False
        )
    )
    for g in heldout_calls[:120]:
        record, _ = parse_record(g.record)
        with_tiers = {
            v.rule_id
            for v in auditor.audit(record).verdict.violations
            if v.severity is Severity.CRITICAL
        }
        without = {
            v.rule_id
            for v in bare.audit(record).verdict.violations
            if v.severity is Severity.CRITICAL
        }
        assert without == with_tiers

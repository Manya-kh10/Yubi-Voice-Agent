"""Verdict aggregation: precedence, evidence verification, fail-closed.

Three guarantees live here, and all three are asserted by tests:

1. **Tier 0 criticals are final.** Tier 1 and Tier 2 severities are clamped to
   at most MAJOR before merging, and merging takes the *maximum* severity per
   rule id. There is therefore no code path by which a probabilistic tier can
   downgrade, soften or remove a deterministic finding (invariant 4).
2. **Evidence is verified, not trusted.** Every span is re-checked against the
   canonical transcript at its stated offsets. A span that does not match
   verbatim is discarded and counted; a non-Tier-0 violation left with no
   evidence at all is discarded too (invariant 6).
3. **Fail-closed.** Any error, timeout or schema failure anywhere in the
   pipeline produces UNVERIFIED with a reason, never CLEAN (invariant 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from auditor.schema import (
    CallRecord,
    EvidenceSpan,
    Severity,
    Status,
    Tier,
    Verdict,
    Violation,
)

#: Probabilistic tiers may flag, but never at critical severity.
MAX_NON_TIER0_SEVERITY = Severity.MAJOR


@dataclass
class AggregateStats:
    spans_dropped: int = 0
    violations_dropped: int = 0
    severities_clamped: int = 0
    reasons: list[str] = field(default_factory=list)


def verify_span(call: CallRecord, span: EvidenceSpan) -> bool:
    """A span is grounded iff the transcript really says that, right there."""
    if span.turn_idx >= len(call.turns):
        return False
    text = call.turns[span.turn_idx].text
    if span.char_end > len(text) or span.char_start >= span.char_end:
        return False
    return text[span.char_start : span.char_end] == span.text


def ground_violation(call: CallRecord, v: Violation, stats: AggregateStats) -> Violation | None:
    """Drop ungrounded spans; drop the violation if that leaves it unsupported."""
    kept = tuple(s for s in v.evidence if verify_span(call, s))
    dropped = len(v.evidence) - len(kept)
    if dropped:
        stats.spans_dropped += dropped
        stats.reasons.append(f"{v.rule_id}:{v.tier.value} dropped {dropped} ungrounded span(s)")
    if not kept and v.tier is not Tier.TIER0 and v.evidence:
        # The tier claimed evidence and every claim was false: do not keep it.
        stats.violations_dropped += 1
        stats.reasons.append(f"{v.rule_id}:{v.tier.value} discarded (no grounded evidence)")
        return None
    if not kept and v.tier is not Tier.TIER0 and not v.evidence:
        stats.violations_dropped += 1
        stats.reasons.append(f"{v.rule_id}:{v.tier.value} discarded (no evidence offered)")
        return None
    return v.model_copy(update={"evidence": kept}) if dropped else v


def clamp(v: Violation, stats: AggregateStats) -> Violation:
    if v.tier is Tier.TIER0 or v.severity.rank <= MAX_NON_TIER0_SEVERITY.rank:
        return v
    stats.severities_clamped += 1
    stats.reasons.append(f"{v.rule_id}:{v.tier.value} severity clamped to major")
    return v.model_copy(update={"severity": MAX_NON_TIER0_SEVERITY})


def merge(violations: list[Violation]) -> list[Violation]:
    """One violation per rule id: max severity, most authoritative tier, all evidence."""
    by_rule: dict[str, Violation] = {}
    for v in violations:
        cur = by_rule.get(v.rule_id)
        if cur is None:
            by_rule[v.rule_id] = v
            continue
        severity = cur.severity if cur.severity.rank >= v.severity.rank else v.severity
        tier = cur.tier if _tier_rank(cur.tier) <= _tier_rank(v.tier) else v.tier
        seen: dict[tuple[int, int, int], EvidenceSpan] = {s.key(): s for s in cur.evidence}
        for s in v.evidence:
            seen.setdefault(s.key(), s)
        details = [d for d in (cur.detail, v.detail) if d]
        by_rule[v.rule_id] = cur.model_copy(
            update={
                "severity": severity,
                "tier": tier,
                "evidence": tuple(sorted(seen.values(), key=lambda s: s.key())),
                "confidence": max(cur.confidence, v.confidence),
                "detail": " | ".join(dict.fromkeys(details)),
            }
        )
    return sorted(by_rule.values(), key=lambda v: v.sort_key())


def _tier_rank(t: Tier) -> int:
    return {Tier.TIER0: 0, Tier.TIER1: 1, Tier.TIER2: 2}[t]


def aggregate(
    call: CallRecord,
    tier0: list[Violation],
    tier1: list[Violation],
    tier2: list[Violation],
    rule_pack_version: str,
    model_version: str,
    judge_version: str = "none",
    escalated: bool = False,
    failures: list[str] | None = None,
) -> tuple[Verdict, AggregateStats]:
    stats = AggregateStats()
    failures = list(failures or [])

    if failures:
        # Fail closed: we did not finish auditing this call, so we cannot clear it.
        return (
            Verdict(
                call_id=call.call_id,
                status=Status.UNVERIFIED,
                violations=(),
                rule_pack_version=rule_pack_version,
                model_version=model_version,
                judge_version=judge_version,
                escalated=escalated,
                reason="; ".join(failures)[:800],
            ).with_hash(),
            stats,
        )

    candidates: list[Violation] = []
    for v in (*tier0, *tier1, *tier2):
        grounded = ground_violation(call, clamp(v, stats), stats)
        if grounded is not None:
            candidates.append(grounded)

    merged = merge(candidates)
    status = Status.VIOLATION if merged else Status.CLEAN
    verdict = Verdict(
        call_id=call.call_id,
        status=status,
        violations=tuple(merged),
        rule_pack_version=rule_pack_version,
        model_version=model_version,
        judge_version=judge_version,
        escalated=escalated,
        reason="",
    ).with_hash()
    return verdict, stats


def unverified(
    call_id: str,
    reason: str,
    rule_pack_version: str,
    model_version: str,
    judge_version: str = "none",
) -> Verdict:
    """Build the fail-closed verdict for a call we could not even parse."""
    return Verdict(
        call_id=call_id,
        status=Status.UNVERIFIED,
        violations=(),
        rule_pack_version=rule_pack_version,
        model_version=model_version,
        judge_version=judge_version,
        reason=reason[:800],
    ).with_hash()

"""Out-of-sample evaluation: generalisation, metamorphic robustness, calibration.

Every number this module produces comes from HELDOUT template families and
HELDOUT phrasing frames. Nothing here reads TRAIN data, and the disjointness is
asserted separately in ``tests/test_generalization.py`` so a future edit that
quietly merges the splits fails the suite rather than inflating the metrics.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from auditor.ingest import parse_record
from auditor.metrics import (
    average_precision,
    expected_calibration_error,
    micro_average,
    score_rules,
)
from auditor.pipeline import Auditor
from auditor.sampling import ReviewItem, estimate_miss_rate
from auditor.schema import Severity, Status
from auditor.tiers.tier1 import CLASS_ORDER, SEMANTIC_CLASSES
from generator import mutate
from generator.families import FAMILIES_BY_SPLIT, HELDOUT
from generator.gen import GeneratedCall, generate


@dataclass
class EvalRow:
    call_id: str
    family_id: str
    expected: set[str]
    predicted: set[str]
    expected_critical: set[str]
    predicted_critical: set[str]
    tier1_scores: dict[str, float] = field(default_factory=dict)
    escalated: bool = False
    status: str = "CLEAN"
    labels: frozenset[str] = frozenset()


def _critical_ids(auditor: Auditor) -> frozenset[str]:
    return auditor.tier0.critical_rule_ids


def audit_generated(
    auditor: Auditor, calls: Sequence[GeneratedCall]
) -> list[EvalRow]:
    crit = _critical_ids(auditor)
    rows: list[EvalRow] = []
    for g in calls:
        record, _ = parse_record(g.record)
        outcome = auditor.audit(record)
        predicted = {v.rule_id for v in outcome.verdict.violations}
        pred_crit = {
            v.rule_id for v in outcome.verdict.violations if v.severity is Severity.CRITICAL
        }
        rows.append(
            EvalRow(
                call_id=record.call_id,
                family_id=g.family_id,
                expected=set(g.labels),
                predicted=predicted,
                expected_critical=set(g.labels) & crit,
                predicted_critical=pred_crit,
                tier1_scores=dict(outcome.tier1_scores),
                escalated=outcome.timing.escalated,
                status=outcome.verdict.status.value,
                labels=g.labels,
            )
        )
    return rows


def per_rule_metrics(rows: Sequence[EvalRow], rule_ids: Sequence[str]) -> dict[str, Any]:
    scores = score_rules(((r.expected, r.predicted) for r in rows), rule_ids)
    return {
        "per_rule": [scores[r].as_dict() for r in rule_ids],
        "micro": micro_average(scores),
    }


def per_family_metrics(rows: Sequence[EvalRow], rule_ids: Sequence[str]) -> list[dict[str, Any]]:
    families = sorted({r.family_id for r in rows})
    out: list[dict[str, Any]] = []
    for fam in families:
        subset = [r for r in rows if r.family_id == fam]
        scores = score_rules(((r.expected, r.predicted) for r in subset), rule_ids)
        micro = micro_average(scores)
        crit_tp = sum(len(r.expected_critical & r.predicted_critical) for r in subset)
        crit_support = sum(len(r.expected_critical) for r in subset)
        out.append(
            {
                "family": fam,
                "n_calls": len(subset),
                "micro_precision": micro["precision"],
                "micro_recall": micro["recall"],
                "micro_f1": micro["f1"],
                "critical_support": crit_support,
                "critical_recall": round(crit_tp / crit_support, 4) if crit_support else None,
            }
        )
    return out


def critical_recall(rows: Iterable[EvalRow]) -> dict[str, Any]:
    tp = 0
    support = 0
    missed: list[dict[str, Any]] = []
    for r in rows:
        support += len(r.expected_critical)
        hit = r.expected_critical & r.predicted_critical
        tp += len(hit)
        for rule in sorted(r.expected_critical - r.predicted_critical):
            if len(missed) < 20:
                missed.append({"call_id": r.call_id, "family": r.family_id, "rule_id": rule})
    from auditor.metrics import wilson_interval

    lo, hi = wilson_interval(tp, support)
    return {
        "support": support,
        "detected": tp,
        "recall": round(tp / support, 6) if support else None,
        "recall_ci95": [round(lo, 4), round(hi, 4)],
        "examples_missed": missed,
    }


# ---------------------------------------------------------------------------
# Metamorphic robustness
# ---------------------------------------------------------------------------
def metamorphic_report(
    auditor: Auditor, calls: Sequence[GeneratedCall], seed: int = 4242
) -> dict[str, Any]:
    """Recall under each perturbation, plus invariance checks where claimed."""
    base_rows = {r.call_id: r for r in audit_generated(auditor, calls)}
    out: dict[str, Any] = {"baseline_critical_recall": critical_recall(base_rows.values())}
    sections: list[dict[str, Any]] = []
    for name, fn in mutate.ALL_PERTURBATIONS.items():
        rnd = random.Random(f"{seed}:{name}")
        perturbed = [g.with_record(fn(g.record, g.causal, rnd)) for g in calls]
        rows = audit_generated(auditor, perturbed)
        invariance_breaks = 0
        for r in rows:
            base = base_rows.get(r.call_id)
            if base is not None and base.predicted_critical != r.predicted_critical:
                invariance_breaks += 1
        sections.append(
            {
                "perturbation": name,
                "claimed_invariant": name in mutate.INVARIANT_PERTURBATIONS,
                "critical_recall": critical_recall(rows)["recall"],
                "critical_verdict_changes": invariance_breaks,
                "n_calls": len(rows),
            }
        )
    out["perturbations"] = sections
    return out


# ---------------------------------------------------------------------------
# Tier 1 calibration
# ---------------------------------------------------------------------------
def tier1_calibration(rows: Sequence[EvalRow], bins: int = 10) -> dict[str, Any]:
    out: dict[str, Any] = {"classes": []}
    for cls in CLASS_ORDER:
        probs = [r.tier1_scores.get(cls, 0.0) for r in rows]
        labels = [1 if (r.labels & SEMANTIC_CLASSES[cls][1]) else 0 for r in rows]
        ece, table = expected_calibration_error(probs, labels, bins=bins)
        out["classes"].append(
            {
                "class": cls,
                "emits_rule": SEMANTIC_CLASSES[cls][0],
                "prevalence": round(sum(labels) / len(labels), 6) if labels else None,
                "ece": ece,
                "average_precision": (
                    round(average_precision(probs, labels), 4)
                    if sum(labels) not in (0, len(labels))
                    else None
                ),
                "reliability": table,
            }
        )
    return out


# ---------------------------------------------------------------------------
# Tier 2 escalation + cost model
# ---------------------------------------------------------------------------
def escalation_report(
    rows: Sequence[EvalRow],
    judge_cost_usd: float = 0.004,
    daily_volume: int = 100_000,
) -> dict[str, Any]:
    n = len(rows)
    esc = sum(1 for r in rows if r.escalated)
    rate = esc / n if n else 0.0
    return {
        "n_calls": n,
        "escalated": esc,
        "escalation_rate": round(rate, 6),
        "assumptions": {
            "judge_cost_usd_per_call": judge_cost_usd,
            "daily_volume": daily_volume,
            "note": "cost of the deterministic MockJudge is ~0; this models a hosted LLM judge",
        },
        "implied_daily_judge_calls": int(round(rate * daily_volume)),
        "implied_daily_judge_cost_usd": round(rate * daily_volume * judge_cost_usd, 2),
    }


# ---------------------------------------------------------------------------
# Review-sampling estimator
# ---------------------------------------------------------------------------
def review_estimate(rows: Sequence[EvalRow], per_stratum: int = 200) -> dict[str, Any]:
    items = [
        ReviewItem(
            call_id=r.call_id,
            flagged_critical=bool(r.predicted_critical),
            flagged_any=bool(r.predicted),
            max_score=max(r.tier1_scores.values()) if r.tier1_scores else 0.0,
            truly_critical=bool(r.expected_critical),
            detected_rules=frozenset(r.predicted),
            true_rules=frozenset(r.expected),
        )
        for r in rows
    ]
    est = estimate_miss_rate(items, per_stratum=per_stratum)
    payload = est.as_dict()
    payload["statement"] = est.statement()
    return payload


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------
def run_evaluation(
    auditor: Auditor,
    n_calls: int = 4000,
    seed: int = 31337,
    violation_rate: float = 0.5,
    metamorphic_n: int = 800,
    review_per_stratum: int = 200,
) -> dict[str, Any]:
    rule_ids = sorted(auditor.tier0.rule_by_id)
    heldout_families = [f.id for f in FAMILIES_BY_SPLIT[HELDOUT]]

    clean = list(
        generate(
            n_calls,
            split=HELDOUT,
            seed=seed,
            violation_rate=violation_rate,
            apply_family_noise=False,
        )
    )
    noisy = list(
        generate(
            n_calls,
            split=HELDOUT,
            seed=seed,
            violation_rate=violation_rate,
            apply_family_noise=True,
        )
    )
    rows_clean = audit_generated(auditor, clean)
    rows_noisy = audit_generated(auditor, noisy)

    return {
        "split": HELDOUT,
        "heldout_families": heldout_families,
        "n_calls": n_calls,
        "seed": seed,
        "violation_rate": violation_rate,
        "versions": auditor.versions,
        "spec_clean_transcripts": {
            "note": "HELDOUT families and frames, no ASR corruption applied",
            **per_rule_metrics(rows_clean, rule_ids),
            "critical": critical_recall(rows_clean),
            "per_family": per_family_metrics(rows_clean, rule_ids),
        },
        "with_family_asr_noise": {
            "note": "HELDOUT families including their intrinsic ASR corruption levels",
            **per_rule_metrics(rows_noisy, rule_ids),
            "critical": critical_recall(rows_noisy),
            "per_family": per_family_metrics(rows_noisy, rule_ids),
        },
        "metamorphic": metamorphic_report(auditor, clean[:metamorphic_n], seed=seed),
        "tier1_calibration": tier1_calibration(rows_noisy),
        "tier2_escalation": escalation_report(rows_noisy),
        "review_sampling": review_estimate(rows_noisy, per_stratum=review_per_stratum),
        "status_mix": {
            s: sum(1 for r in rows_noisy if r.status == s)
            for s in (Status.CLEAN.value, Status.VIOLATION.value, Status.UNVERIFIED.value)
        },
    }

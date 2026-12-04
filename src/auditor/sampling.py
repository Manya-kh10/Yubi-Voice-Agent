"""Stratified review sampling with a defensible confidence statement.

The problem this solves: we cannot review 100,000 calls a day by hand, so a
claim like "we catch the critical violations" has to come with a quantified
bound rather than a vibe. The estimator here is the one a risk function would
actually accept.

Method
------
1. Stratify the day's calls by what the auditor *believed*: the Tier 0 outcome
   plus the Tier 1 calibrated score band, including a "confident clean" stratum.
   Stratifying on confident-clean is the whole point -- misses hide there.
2. Draw a fixed sample per stratum, deterministically (a hash of the call id,
   so the sample is reproducible and cannot be gamed by re-running).
3. Review each sampled call against ground truth and count *misses*: a call
   with a true critical violation that the auditor did not flag.
4. Estimate the population miss rate as the stratum-weighted mean, and bound it
   with per-stratum Clopper-Pearson upper limits at ``alpha / n_strata``
   (Bonferroni), so the weighted sum is a valid one-sided 95% upper bound.
5. Convert to a recall statement: with known critical prevalence,
   ``recall >= 1 - miss_rate_upper / prevalence``.

Step 4 is conservative on purpose. A safety claim that needs the tightest
possible interval to look good is not a safety claim.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from auditor.metrics import clopper_pearson_upper

#: (name, lower bound, upper bound) over the Tier 1 max calibrated score.
SCORE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("confident_clean", 0.0, 0.2),
    ("low", 0.2, 0.35),
    ("uncertain", 0.35, 0.75),
    ("high", 0.75, 1.01),
)


def stratum_of(flagged_critical: bool, flagged_any: bool, max_score: float) -> str:
    """Strata are defined by what the system believed, not by the truth."""
    if flagged_critical:
        return "tier0_critical"
    if flagged_any:
        return "flagged_noncritical"
    for name, lo, hi in SCORE_BANDS:
        if lo <= max_score < hi:
            return f"clean_{name}"
    return "clean_confident_clean"  # pragma: no cover - bands cover [0, 1.01)


def sample_key(call_id: str, salt: str = "review") -> float:
    digest = hashlib.sha256(f"{salt}:{call_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


@dataclass
class StratumResult:
    name: str
    population: int = 0
    reviewed: int = 0
    misses: int = 0
    weight: float = 0.0
    miss_rate: float = 0.0
    miss_rate_upper: float = 1.0
    reviewed_ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "stratum": self.name,
            "population": self.population,
            "weight": round(self.weight, 6),
            "reviewed": self.reviewed,
            "misses": self.misses,
            "miss_rate": round(self.miss_rate, 6),
            "miss_rate_upper95": round(self.miss_rate_upper, 6),
        }


@dataclass
class ReviewEstimate:
    strata: list[StratumResult]
    n_population: int
    n_reviewed: int
    critical_prevalence: float
    miss_rate: float
    miss_rate_upper95: float
    recall_lower95: float
    alpha: float
    per_stratum_alpha: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_population": self.n_population,
            "n_reviewed": self.n_reviewed,
            "critical_prevalence": round(self.critical_prevalence, 6),
            "estimated_miss_rate": round(self.miss_rate, 6),
            "miss_rate_upper95": round(self.miss_rate_upper95, 6),
            "critical_recall_lower95": round(self.recall_lower95, 6),
            "alpha": self.alpha,
            "per_stratum_alpha_bonferroni": round(self.per_stratum_alpha, 6),
            "strata": [s.as_dict() for s in self.strata],
        }

    def statement(self) -> str:
        return (
            f"critical-violation recall >= {self.recall_lower95:.4f} at 95% confidence "
            f"({self.n_reviewed} reviewed of {self.n_population}; "
            f"miss-rate upper bound {self.miss_rate_upper95:.6f})"
        )


@dataclass
class ReviewItem:
    """One call as the sampler sees it: belief, truth, and nothing else."""

    call_id: str
    flagged_critical: bool
    flagged_any: bool
    max_score: float
    truly_critical: bool
    detected_rules: frozenset[str] = frozenset()
    true_rules: frozenset[str] = frozenset()


def estimate_miss_rate(
    items: Sequence[ReviewItem],
    per_stratum: int = 200,
    alpha: float = 0.05,
    salt: str = "review",
    is_miss: Callable[[ReviewItem], bool] | None = None,
) -> ReviewEstimate:
    """Stratified estimate of the critical-violation miss rate, with a bound."""
    miss_fn = is_miss or _default_miss

    buckets: dict[str, list[ReviewItem]] = {}
    for item in items:
        buckets.setdefault(
            stratum_of(item.flagged_critical, item.flagged_any, item.max_score), []
        ).append(item)

    n_pop = len(items)
    n_strata = max(1, len(buckets))
    per_alpha = alpha / n_strata

    results: list[StratumResult] = []
    total_rate = 0.0
    total_upper = 0.0
    total_reviewed = 0
    for name in sorted(buckets):
        members = buckets[name]
        # Deterministic sample: the lowest hash keys in the stratum.
        chosen = sorted(members, key=lambda it: sample_key(it.call_id, salt))[:per_stratum]
        misses = sum(1 for it in chosen if miss_fn(it))
        weight = len(members) / n_pop if n_pop else 0.0
        rate = misses / len(chosen) if chosen else 0.0
        upper = clopper_pearson_upper(misses, len(chosen), per_alpha)
        total_rate += weight * rate
        total_upper += weight * upper
        total_reviewed += len(chosen)
        results.append(
            StratumResult(
                name=name,
                population=len(members),
                reviewed=len(chosen),
                misses=misses,
                weight=weight,
                miss_rate=rate,
                miss_rate_upper=upper,
                reviewed_ids=[it.call_id for it in chosen[:5]],
            )
        )

    prevalence = (sum(1 for it in items if it.truly_critical) / n_pop) if n_pop else 0.0
    recall_lower = 1.0 - (total_upper / prevalence) if prevalence > 0 else float("nan")
    return ReviewEstimate(
        strata=results,
        n_population=n_pop,
        n_reviewed=total_reviewed,
        critical_prevalence=prevalence,
        miss_rate=total_rate,
        miss_rate_upper95=min(1.0, total_upper),
        recall_lower95=max(0.0, min(1.0, recall_lower)) if recall_lower == recall_lower else float("nan"),
        alpha=alpha,
        per_stratum_alpha=per_alpha,
    )


def _default_miss(item: ReviewItem) -> bool:
    """A miss is a true critical violation the auditor did not flag as critical."""
    return item.truly_critical and not item.flagged_critical

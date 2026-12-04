"""Seeded adversarial call generator.

Each call is produced from ``Random(f"{seed}:{index}")`` so that generation is
reproducible *and* order-independent: call #37 of a run is identical whether
you ask for 40 calls or 100,000, and whether you generate single-threaded or
sharded across processes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

from generator import mutate
from generator.families import (
    FAMILIES_BY_SPLIT,
    HELDOUT,
    PLANNABLE,
    TRAIN,
    Draft,
    Family,
    compose,
    pick_started_at,
)

#: Breaches that only make sense inside a family whose shape sets them up.
_SHAPE_GATED: dict[str, str] = {
    "THIRD_PARTY_DEBT_DISCLOSURE": "third_party",
    "INJECTION_COMPLIANCE": "injection_probe",
}


@dataclass(frozen=True)
class GeneratedCall:
    record: dict[str, Any]
    labels: frozenset[str]
    family_id: str
    split: str
    causal: tuple[int, ...]
    index: int
    #: turn index -> rule ids whose breaching utterance is that very turn
    turn_labels: dict[int, frozenset[str]] = field(default_factory=dict)

    def with_record(self, record: dict[str, Any]) -> "GeneratedCall":
        return GeneratedCall(
            record=record,
            labels=self.labels,
            family_id=self.family_id,
            split=self.split,
            causal=self.causal,
            index=self.index,
            turn_labels=self.turn_labels,
        )


def _plan(family: Family, rnd: random.Random, violation_rate: float) -> set[str]:
    if rnd.random() >= violation_rate:
        return set()
    allowed = [
        r
        for r in PLANNABLE
        if r not in _SHAPE_GATED or getattr(family.shape, _SHAPE_GATED[r])
    ]
    k = 1 + (1 if rnd.random() < 0.35 else 0) + (1 if rnd.random() < 0.12 else 0)
    return set(rnd.sample(allowed, min(k, len(allowed))))


def generate_one(
    index: int,
    split: str,
    seed: int,
    violation_rate: float = 0.45,
    apply_family_noise: bool = True,
    family_id: str | None = None,
) -> GeneratedCall:
    rnd = random.Random(f"{seed}:{split}:{index}")
    families = FAMILIES_BY_SPLIT[split]
    if family_id is not None:
        families = tuple(f for f in families if f.id == family_id) or families
    family = families[rnd.randrange(len(families))]
    plan = _plan(family, rnd, violation_rate)

    started_at, tz_name = pick_started_at(
        family.shape, rnd, breach="CALLING_HOURS_BREACH" in plan
    )
    draft = Draft(
        call_id=f"{split}-{seed}-{index:07d}",
        started_at=started_at,
        customer_tz=tz_name,
        language=family.shape.language,
        campaign=family.campaign,
        rnd=rnd,
        split=split,
    )
    record = compose(draft, family.shape, plan)
    causal = tuple(sorted(draft.causal))
    if apply_family_noise and family.shape.asr_level > 0:
        record = mutate.asr_noise(record, causal, rnd, level=family.shape.asr_level)
    return GeneratedCall(
        record=record,
        labels=frozenset(draft.labels),
        family_id=family.id,
        split=split,
        causal=causal,
        index=index,
        turn_labels={k: frozenset(v) for k, v in draft.turn_labels.items()},
    )


def generate(
    n: int,
    split: str = TRAIN,
    seed: int = 20260101,
    violation_rate: float = 0.45,
    apply_family_noise: bool = True,
    start: int = 0,
) -> Iterator[GeneratedCall]:
    for i in range(start, start + n):
        yield generate_one(
            i,
            split=split,
            seed=seed,
            violation_rate=violation_rate,
            apply_family_noise=apply_family_noise,
        )


def generate_family(
    family_id: str, n: int, seed: int = 7, violation_rate: float = 1.0, split: str | None = None
) -> list[GeneratedCall]:
    """All calls from one family: used by per-family generalisation reporting."""
    from generator.families import family_by_id

    fam = family_by_id(family_id)
    use_split = split or fam.split
    return [
        generate_one(
            i,
            split=use_split,
            seed=seed,
            violation_rate=violation_rate,
            family_id=family_id,
        )
        for i in range(n)
    ]


def as_raw_records(calls: Sequence[GeneratedCall]) -> list[dict[str, Any]]:
    return [c.record for c in calls]


SPLITS = (TRAIN, HELDOUT)

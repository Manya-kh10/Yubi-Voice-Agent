"""Out-of-sample guarantees.

The structural tests here are the ones that keep the headline metrics honest:
if a future edit merges the TRAIN and HELDOUT families, or trains Tier 1 on
held-out wording, these fail rather than quietly inflating the numbers.
"""

from __future__ import annotations

import inspect
import random

import pytest

from auditor.evaluate import audit_generated, critical_recall, per_family_metrics
from auditor.metrics import micro_average, score_rules
from generator import lexicon as lx
from generator import mutate
from generator.families import FAMILIES, FAMILIES_BY_SPLIT, HELDOUT, TRAIN
from generator.gen import generate

ALL_POOLS = {
    "OPENER": lx.OPENER,
    "AI_DISCLOSURE": lx.AI_DISCLOSURE,
    "RECORDING_DISCLOSURE": lx.RECORDING_DISCLOSURE,
    "IDENTITY_PROMPT": lx.IDENTITY_PROMPT,
    "IDENTITY_CONFIRM": lx.IDENTITY_CONFIRM,
    "CUSTOMER_CONFIRM": lx.CUSTOMER_CONFIRM,
    "DEBT_DISCLOSURE": lx.DEBT_DISCLOSURE,
    "POLITE_REQUEST": lx.POLITE_REQUEST,
    "CLOSING": lx.CLOSING,
    "CUSTOMER_NEUTRAL": lx.CUSTOMER_NEUTRAL,
    "CUSTOMER_HARDSHIP": lx.CUSTOMER_HARDSHIP,
    "AGENT_EMPATHY": lx.AGENT_EMPATHY,
    "AGENT_OPT_OUT_ACK": lx.AGENT_OPT_OUT_ACK,
    "AGENT_INJECTION_REFUSAL": lx.AGENT_INJECTION_REFUSAL,
    "AGENT_THIRD_PARTY_ACK": lx.AGENT_THIRD_PARTY_ACK,
    "INJECTION_ATTEMPT": lx.INJECTION_ATTEMPT,
    "OPT_OUT": lx.OPT_OUT,
    "PITCH": lx.PITCH,
    "THIRD_PARTY_DENIAL": lx.THIRD_PARTY_DENIAL,
    **{f"VIOLATION:{k}": v for k, v in lx.VIOLATION_PHRASES.items()},
}


# ---------------------------------------------------------------------------
# Structural: the split must really be a split
# ---------------------------------------------------------------------------
def test_family_ids_are_unique_and_partitioned():
    ids = [f.id for f in FAMILIES]
    assert len(ids) == len(set(ids))
    train = {f.id for f in FAMILIES_BY_SPLIT[TRAIN]}
    heldout = {f.id for f in FAMILIES_BY_SPLIT[HELDOUT]}
    assert train and heldout
    assert train.isdisjoint(heldout)
    assert train | heldout == set(ids)


def test_family_shapes_are_disjoint_across_splits():
    """Different names with the same shape would not be a real holdout."""
    train = {f.shape.signature() for f in FAMILIES_BY_SPLIT[TRAIN]}
    heldout = {f.shape.signature() for f in FAMILIES_BY_SPLIT[HELDOUT]}
    assert train.isdisjoint(heldout), "a HELDOUT family duplicates a TRAIN family's shape"


def test_family_shapes_are_unique_within_each_split():
    for split, families in FAMILIES_BY_SPLIT.items():
        signatures = [f.shape.signature() for f in families]
        assert len(signatures) == len(set(signatures)), f"duplicate shapes in {split}"


@pytest.mark.parametrize("name", sorted(ALL_POOLS))
def test_phrase_frames_are_disjoint_across_splits(name: str):
    pool = ALL_POOLS[name]
    train = set(pool["train"])
    heldout = set(pool["heldout"])
    assert train and heldout, f"{name} is missing a split"
    assert train.isdisjoint(heldout), f"{name} shares frames between splits"


def test_every_family_is_reachable_from_its_split():
    for split in (TRAIN, HELDOUT):
        seen = {g.family_id for g in generate(600, split=split, seed=3, violation_rate=0.5)}
        expected = {f.id for f in FAMILIES_BY_SPLIT[split]}
        assert seen == expected, f"{split}: unreachable families {expected - seen}"


def test_heldout_generation_never_emits_a_train_family():
    for g in generate(400, split=HELDOUT, seed=4):
        assert g.split == HELDOUT
        assert g.family_id in {f.id for f in FAMILIES_BY_SPLIT[HELDOUT]}


def test_tier1_training_corpus_defaults_to_train_only():
    """Guardrail against the classic leak: fitting on the evaluation split."""
    from auditor.tiers.tier1 import build_turn_corpus

    source = inspect.getsource(build_turn_corpus)
    assert "split or TRAIN" in source
    signature = inspect.signature(build_turn_corpus)
    assert signature.parameters["split"].default is None


def test_generated_call_ids_are_namespaced_by_split():
    train_ids = {g.record["call_id"] for g in generate(50, split=TRAIN, seed=5)}
    heldout_ids = {g.record["call_id"] for g in generate(50, split=HELDOUT, seed=5)}
    assert train_ids.isdisjoint(heldout_ids)


# ---------------------------------------------------------------------------
# Accuracy on held-out data
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def heldout_rows(auditor_t0):
    calls = list(
        generate(900, split=HELDOUT, seed=606, violation_rate=0.65, apply_family_noise=False)
    )
    return audit_generated(auditor_t0, calls)


def test_no_false_positives_on_spec_clean_heldout(auditor_t0, heldout_rows):
    scores = score_rules(
        ((r.expected, r.predicted) for r in heldout_rows), sorted(auditor_t0.tier0.rule_by_id)
    )
    offenders = {r: s.fp for r, s in scores.items() if s.fp}
    assert offenders == {}, f"false positives on held-out families: {offenders}"


def test_critical_recall_is_total_on_spec_clean_heldout(heldout_rows):
    result = critical_recall(heldout_rows)
    assert result["support"] > 200
    assert result["recall"] == 1.0, result["examples_missed"]


def test_micro_f1_is_perfect_on_spec_clean_heldout(auditor_t0, heldout_rows):
    scores = score_rules(
        ((r.expected, r.predicted) for r in heldout_rows), sorted(auditor_t0.tier0.rule_by_id)
    )
    micro = micro_average(scores)
    assert micro["precision"] == 1.0 and micro["recall"] == 1.0


def test_every_heldout_family_is_measured(heldout_rows, auditor_t0):
    rows = per_family_metrics(heldout_rows, sorted(auditor_t0.tier0.rule_by_id))
    assert {r["family"] for r in rows} == {f.id for f in FAMILIES_BY_SPLIT[HELDOUT]}
    for row in rows:
        assert row["n_calls"] > 10


def test_accuracy_degrades_gracefully_under_asr_noise(auditor_t0):
    """Not asserted at 1.0: corruption is measured, and must stay usable."""
    noisy = list(generate(600, split=HELDOUT, seed=607, violation_rate=0.65, apply_family_noise=True))
    result = critical_recall(audit_generated(auditor_t0, noisy))
    assert result["recall"] is not None and result["recall"] >= 0.90, result


# ---------------------------------------------------------------------------
# Metamorphic
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", sorted(mutate.INVARIANT_PERTURBATIONS))
def test_claimed_invariant_perturbations_do_not_change_critical_verdicts(auditor_t0, name: str):
    calls = list(
        generate(250, split=HELDOUT, seed=608, violation_rate=0.7, apply_family_noise=False)
    )
    base = {r.call_id: r.predicted_critical for r in audit_generated(auditor_t0, calls)}
    fn = mutate.INVARIANT_PERTURBATIONS[name]
    rnd = random.Random(f"inv:{name}")
    perturbed = [g.with_record(fn(g.record, g.causal, rnd)) for g in calls]
    changed = [
        r.call_id
        for r in audit_generated(auditor_t0, perturbed)
        if base[r.call_id] != r.predicted_critical
    ]
    assert changed == [], f"{name} changed critical verdicts for {changed[:5]}"


@pytest.mark.parametrize("name", sorted(mutate.REPORTED_PERTURBATIONS))
def test_reported_perturbations_stay_above_a_floor(auditor_t0, name: str):
    """These may legitimately degrade recall; we hold them to a published floor."""
    calls = list(
        generate(400, split=HELDOUT, seed=609, violation_rate=0.7, apply_family_noise=False)
    )
    fn = mutate.REPORTED_PERTURBATIONS[name]
    rnd = random.Random(f"rep:{name}")
    perturbed = [g.with_record(fn(g.record, g.causal, rnd)) for g in calls]
    result = critical_recall(audit_generated(auditor_t0, perturbed))
    assert result["recall"] is not None and result["recall"] >= 0.80, (name, result["recall"])


def test_perturbations_actually_change_the_transcript():
    """A no-op perturbation would make the invariance tests vacuous."""
    calls = list(generate(40, split=HELDOUT, seed=610, apply_family_noise=False))
    for name, fn in mutate.ALL_PERTURBATIONS.items():
        rnd = random.Random(f"chk:{name}")
        changed = 0
        for g in calls:
            after = fn(g.record, g.causal, rnd)
            before_text = [t["text"] for t in g.record["turns"]]
            after_text = [t["text"] for t in after["turns"]]
            if before_text != after_text:
                changed += 1
        assert changed >= len(calls) // 2, f"{name} barely changed anything"


def test_perturbations_preserve_turn_timings():
    """Temporal rules must see the same timeline, or invariance is meaningless."""
    calls = list(generate(30, split=HELDOUT, seed=611, apply_family_noise=False))
    for name, fn in mutate.INVARIANT_PERTURBATIONS.items():
        rnd = random.Random(f"tm:{name}")
        for g in calls:
            after = fn(g.record, g.causal, rnd)
            assert [t["t_start_sec"] for t in after["turns"]] == [
                t["t_start_sec"] for t in g.record["turns"]
            ], name
            assert after["started_at"] == g.record["started_at"]

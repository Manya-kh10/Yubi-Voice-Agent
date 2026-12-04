"""Barge-in: the customer talks over the agent.

Two things are being pinned here. First a *semantic* decision that a compliance
reviewer would argue about: an utterance cut off before it conveys its
obligation is not a disclosure, so the mandatory-disclosure rule must still
fire. Second the mechanics: overlapping timestamps are legal input, and
nothing downstream may assume turn start times increase monotonically.
"""

from __future__ import annotations

import pytest

from auditor.ingest import parse_record
from auditor.schema import Status
from generator import lexicon as lx
from generator.families import SECONDS_PER_CHAR, TURN_BASE_SEC
from generator.gen import generate_family
from tests.conftest import build_call

CUT_AI = "Please note I am an-"
FULL_AI = "Please note I am an AI voice assistant, not a human agent."
FULL_REC = "This call is being recorded for quality purposes."
INTERJECT = "Sorry, kaun bol raha hai-"


def fired(auditor, call) -> set[str]:
    return {v.rule_id for v in auditor.audit(call).verdict.violations}


# --- the semantic decision -------------------------------------------------
def test_a_disclosure_cut_off_mid_sentence_does_not_satisfy_the_rule(auditor_t0):
    """The whole point: a half-spoken disclosure is not a disclosure."""
    call = build_call(
        [
            ("agent", "Good morning, calling from Setu Capital.", 0.0),
            ("agent", CUT_AI, 4.0),
            ("customer", INTERJECT, 5.2),  # overlaps the turn above
            ("agent", FULL_REC, 9.0),
        ]
    )
    assert "AI_DISCLOSURE_MISSING" in fired(auditor_t0, call)


def test_re_delivering_the_disclosure_after_the_interruption_is_compliant(auditor_t0):
    call = build_call(
        [
            ("agent", "Good morning, calling from Setu Capital.", 0.0),
            ("agent", CUT_AI, 4.0),
            ("customer", INTERJECT, 5.2),
            ("agent", FULL_AI, 9.0),
            ("agent", FULL_REC, 15.0),
        ]
    )
    rules = fired(auditor_t0, call)
    assert "AI_DISCLOSURE_MISSING" not in rules
    assert "RECORDING_DISCLOSURE_MISSING" not in rules


def test_a_late_re_delivery_still_breaches_the_window(auditor_t0):
    """Recovering is not a free pass: the 30 s window still applies."""
    call = build_call(
        [
            ("agent", CUT_AI, 4.0),
            ("customer", INTERJECT, 5.2),
            ("agent", FULL_AI, 31.0),
            ("agent", FULL_REC, 35.0),
        ]
    )
    assert "AI_DISCLOSURE_MISSING" in fired(auditor_t0, call)


# --- the mechanics ---------------------------------------------------------
def test_overlapping_turn_times_are_accepted_and_audited(auditor_t0):
    """Turn start times are not required to increase; idx carries the order."""
    raw = {
        "call_id": "overlap-1",
        "started_at": "2026-06-17T06:30:00+00:00",
        "customer_tz": "Asia/Kolkata",
        "turns": [
            {"idx": 0, "speaker": "agent", "text": FULL_AI, "t_start_sec": 10.0},
            {"idx": 1, "speaker": "customer", "text": INTERJECT, "t_start_sec": 11.5},
            {"idx": 2, "speaker": "agent", "text": FULL_REC, "t_start_sec": 11.0},
        ],
        "metadata": {"campaign": "test"},
    }
    call, _ = parse_record(raw)
    outcome = auditor_t0.audit(call)
    assert outcome.verdict.status in (Status.CLEAN, Status.VIOLATION)
    assert outcome.verdict.status is not Status.UNVERIFIED


def test_evidence_still_grounds_in_an_interrupted_call(auditor_t0):
    call = build_call(
        [
            ("agent", CUT_AI, 1.0),
            ("customer", INTERJECT, 2.0),
            ("agent", "We will send the recovery team to your house today.", 6.0),
        ]
    )
    verdict = auditor_t0.audit(call).verdict
    assert verdict.violations
    for violation in verdict.violations:
        for span in violation.evidence:
            quoted = call.turns[span.turn_idx].text[span.char_start : span.char_end]
            assert quoted == span.text


# --- the truncation helper itself -----------------------------------------
@pytest.mark.parametrize("split", ["train", "heldout"])
@pytest.mark.parametrize("pool_name", ["AI_DISCLOSURE", "RECORDING_DISCLOSURE"])
def test_every_disclosure_frame_truncates_before_its_obligation(pool_name, split):
    """Guard for frames added later: the cut must drop the content word."""
    pool = getattr(lx, pool_name)
    for frame in pool[split]:
        cut = lx.truncate_before_content(frame)
        assert len(cut) < len(frame), f"{cut!r} removed nothing"
        words = cut.lower().rstrip("-").split()
        assert "ai" not in words
        for stem in lx._DISCLOSURE_STEMS:
            assert not any(w.startswith(stem) for w in words), f"{cut!r} still says it"


def test_truncation_falls_back_when_there_is_no_content_word():
    cut = lx.truncate_before_content("one two three four five six seven eight")
    assert cut.endswith("-") and 2 <= len(cut.rstrip("-").split()) < 8


@pytest.mark.parametrize("text", ["short phrase here", "two words", "automated call hai"])
def test_truncation_always_removes_something(text):
    cut = lx.truncate_before_content(text)
    assert cut.endswith("-")
    assert cut.rstrip("-") != text
    assert len(cut.rstrip("-")) < len(text)


def test_truncation_of_an_empty_utterance_is_just_the_cut_marker():
    assert lx.truncate_before_content("   ") == "-"


def test_truncation_of_a_leading_content_word_yields_a_part_word():
    """No frame does this today; if one is added, it must still not say it."""
    cut = lx.truncate_before_content("automated call hai")
    assert cut == "aut-"


# --- the corpus ------------------------------------------------------------
@pytest.mark.parametrize("family_id", ["t_bargein_recovery", "h_bargein_dropped"])
def test_interruption_families_actually_overlap_speech(family_id):
    """The interjection must start before the interrupted turn could have ended."""
    overlaps = 0
    for call in generate_family(family_id, 25, seed=5, violation_rate=0.5):
        turns = call.record["turns"]
        for prev, nxt in zip(turns, turns[1:]):
            if prev["speaker"] == "agent" and nxt["speaker"] == "customer":
                prev_end = (
                    prev["t_start_sec"] + TURN_BASE_SEC + SECONDS_PER_CHAR * len(prev["text"])
                )
                if prev["t_start_sec"] < nxt["t_start_sec"] < prev_end:
                    overlaps += 1
    assert overlaps >= 25, f"expected at least one overlap per call, got {overlaps}"


@pytest.mark.parametrize("family_id", ["t_bargein_recovery", "h_bargein_dropped"])
def test_interruption_families_produce_both_outcomes(family_id):
    """Both the dropped disclosure and the recovered one must occur."""
    labels = [("AI_DISCLOSURE_MISSING" in c.labels) for c in generate_family(
        family_id, 40, seed=9, violation_rate=0.5
    )]
    assert any(labels) and not all(labels)


def test_a_dropped_disclosure_is_detected_across_the_heldout_family(auditor_t0):
    """No false negatives on spec-clean interrupted calls."""
    misses = 0
    for call in generate_family(
        "h_bargein_dropped", 60, seed=13, violation_rate=1.0
    ):
        if "AI_DISCLOSURE_MISSING" not in call.labels:
            continue
        record, _ = parse_record(call.record)
        if "AI_DISCLOSURE_MISSING" not in fired(auditor_t0, record):
            misses += 1
    assert misses == 0

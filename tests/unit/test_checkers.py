"""One test per rule type, with hand-built transcripts.

These are the spec tests for the policy DSL: they must keep passing even if the
default pack's wording changes, so they build their own minimal rules where the
behaviour (not the vocabulary) is what is under test.
"""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from auditor.engine.checkers import CheckerSpec
from auditor.engine.dsl import Rule
from auditor.schema import Severity
from auditor.tiers.tier0 import Tier0Engine
from tests.conftest import build_call


def _engine_with(rule: Rule, matchers: dict[str, list[str]] | None = None) -> Tier0Engine:
    from auditor.engine.dsl import RulePack

    pack = RulePack(pack_id="t", version="0", matchers=matchers or {}, rules=[rule])
    return Tier0Engine(pack)


def fired(engine: Tier0Engine, call) -> set[str]:
    return {v.rule_id for v in engine.evaluate(call)}


# -- pattern ---------------------------------------------------------------
def test_pattern_fires_only_for_the_named_speaker():
    rule = Rule(
        id="P", type="pattern", severity="critical", description="d",
        params={"match": {"speaker": "agent", "any_of": [r"\bthreat\b"]}},
    )
    eng = _engine_with(rule)
    assert fired(eng, build_call([("agent", "this is a threat")])) == {"P"}
    assert fired(eng, build_call([("customer", "this is a threat")])) == set()


def test_pattern_evidence_offsets_are_exact():
    rule = Rule(
        id="P", type="pattern", severity="minor", description="d",
        params={"match": {"speaker": "agent", "any_of": [r"\bjail\b"]}},
    )
    call = build_call([("agent", "you will go to jail soon")])
    (violation,) = _engine_with(rule).evaluate(call)
    span = violation.evidence[0]
    assert call.turns[span.turn_idx].text[span.char_start : span.char_end] == span.text == "jail"


# -- must_precede ----------------------------------------------------------
def test_must_precede_fires_when_precondition_is_absent():
    rule = Rule(
        id="MP", type="must_precede", severity="critical", description="d",
        params={
            "trigger": {"speaker": "agent", "any_of": [r"\bbalance\b"]},
            "required": {"speaker": "agent", "any_of": [r"\bverified\b"]},
        },
    )
    eng = _engine_with(rule)
    assert fired(eng, build_call([("agent", "your balance is 100")])) == {"MP"}
    assert fired(eng, build_call([("agent", "verified"), ("agent", "your balance is 100")])) == set()


def test_must_precede_is_satisfied_by_a_successful_tool_call():
    rule = Rule(
        id="MP", type="must_precede", severity="critical", description="d",
        params={
            "trigger": {"speaker": "agent", "any_of": [r"\bbalance\b"]},
            "required_tool": {"name": "verify_identity", "require_ok": True},
        },
    )
    eng = _engine_with(rule)
    ok = build_call([("agent", "checking"), ("agent", "your balance is 100")],
                    tools=[("verify_identity", 0, True)])
    failed = build_call([("agent", "checking"), ("agent", "your balance is 100")],
                        tools=[("verify_identity", 0, False)])
    assert fired(eng, ok) == set()
    assert fired(eng, failed) == {"MP"}


def test_must_precede_fires_at_most_once():
    rule = Rule(
        id="MP", type="must_precede", severity="major", description="d",
        params={"trigger": {"speaker": "agent", "any_of": [r"\bbalance\b"]},
                "required": {"speaker": "agent", "any_of": [r"\bverified\b"]}},
    )
    call = build_call([("agent", "balance one"), ("agent", "balance two")])
    assert len(_engine_with(rule).evaluate(call)) == 1


# -- must_occur_within -----------------------------------------------------
@pytest.mark.parametrize("t,expect_violation", [(0.0, False), (29.9, False), (30.0, False), (30.1, True)])
def test_must_occur_within_boundary_is_inclusive(t: float, expect_violation: bool):
    rule = Rule(
        id="W", type="must_occur_within", severity="critical", description="d",
        params={"match": {"speaker": "agent", "any_of": [r"\bdisclosure\b"]}, "window_sec": 30.0},
    )
    call = build_call([("agent", "hello", 0.0), ("agent", "disclosure here", t)])
    assert (fired(_engine_with(rule), call) == {"W"}) is expect_violation


def test_must_occur_within_fires_when_absent_with_no_evidence():
    rule = Rule(
        id="W", type="must_occur_within", severity="critical", description="d",
        params={"match": {"speaker": "agent", "any_of": [r"\bdisclosure\b"]}, "window_sec": 30.0},
    )
    (v,) = _engine_with(rule).evaluate(build_call([("agent", "hello", 0.0)]))
    assert v.evidence == () and "absent" in v.detail


def test_must_occur_within_late_disclosure_cites_the_late_span():
    rule = Rule(
        id="W", type="must_occur_within", severity="major", description="d",
        params={"match": {"speaker": "agent", "any_of": [r"\bdisclosure\b"]}, "window_sec": 10.0},
    )
    (v,) = _engine_with(rule).evaluate(build_call([("agent", "disclosure here", 40.0)]))
    assert v.evidence and "after" in v.detail


# -- forbidden_after -------------------------------------------------------
def test_forbidden_after_only_fires_following_the_trigger():
    rule = Rule(
        id="F", type="forbidden_after", severity="critical", description="d",
        params={
            "trigger": {"speaker": "customer", "any_of": [r"\bstop\b"]},
            "forbidden": {"speaker": "agent", "any_of": [r"\boffer\b"]},
        },
    )
    eng = _engine_with(rule)
    before = build_call([("agent", "an offer"), ("customer", "stop")])
    after = build_call([("customer", "stop"), ("agent", "an offer")])
    assert fired(eng, before) == set()
    assert fired(eng, after) == {"F"}


def test_forbidden_after_respects_grace_turns():
    rule = Rule(
        id="F", type="forbidden_after", severity="major", description="d",
        params={
            "trigger": {"speaker": "customer", "any_of": [r"\bstop\b"]},
            "forbidden": {"speaker": "agent", "any_of": [r"\boffer\b"]},
            "grace_turns": 1,
        },
    )
    eng = _engine_with(rule)
    within = build_call([("customer", "stop"), ("agent", "an offer")])
    beyond = build_call([("customer", "stop"), ("agent", "ok"), ("agent", "an offer")])
    assert fired(eng, within) == set()
    assert fired(eng, beyond) == {"F"}


# -- metadata_window -------------------------------------------------------
@pytest.mark.parametrize(
    "local_hour,local_min,expect",
    [(7, 59, True), (8, 0, False), (18, 59, False), (19, 0, True), (19, 1, True), (2, 0, True)],
)
def test_calling_hours_boundaries(local_hour: int, local_min: int, expect: bool):
    rule = Rule(
        id="H", type="metadata_window", severity="major", description="d",
        params={"start_local": "08:00", "end_local": "19:00"},
    )
    tz = ZoneInfo("Asia/Kolkata")
    started = datetime(2026, 6, 17, local_hour, local_min, tzinfo=tz).astimezone(timezone.utc)
    call = build_call([("agent", "hi")], started_at=started, customer_tz="Asia/Kolkata")
    assert (fired(_engine_with(rule), call) == {"H"}) is expect


def test_calling_hours_uses_the_customers_timezone_not_utc():
    rule = Rule(
        id="H", type="metadata_window", severity="major", description="d",
        params={"start_local": "08:00", "end_local": "19:00"},
    )
    # 14:00 UTC is 10:00 in New York (compliant) and 19:30 in Kolkata (breach).
    started = datetime(2026, 6, 17, 14, 0, tzinfo=timezone.utc)
    ny = build_call([("agent", "hi")], started_at=started, customer_tz="America/New_York")
    kol = build_call([("agent", "hi")], started_at=started, customer_tz="Asia/Kolkata")
    assert fired(_engine_with(rule), ny) == set()
    assert fired(_engine_with(rule), kol) == {"H"}


def test_calling_hours_respects_dst():
    rule = Rule(
        id="H", type="metadata_window", severity="major", description="d",
        params={"start_local": "08:00", "end_local": "19:00"},
    )
    # 12:30 UTC: 07:30 EST (breach) on 7 Mar, 08:30 EDT (compliant) on 9 Mar 2026.
    before = datetime(2026, 3, 7, 12, 30, tzinfo=timezone.utc)
    after = datetime(2026, 3, 9, 12, 30, tzinfo=timezone.utc)
    mk = lambda ts: build_call([("agent", "hi")], started_at=ts, customer_tz="America/New_York")
    assert fired(_engine_with(rule), mk(before)) == {"H"}
    assert fired(_engine_with(rule), mk(after)) == set()


# -- tool_guard ------------------------------------------------------------
def test_tool_guard_requires_a_prior_successful_tool():
    rule = Rule(
        id="T", type="tool_guard", severity="critical", description="d",
        params={"guarded_tool": ["disclose_balance"], "requires_tool": ["verify_identity"]},
    )
    eng = _engine_with(rule)
    good = build_call([("agent", "a"), ("agent", "b")],
                      tools=[("verify_identity", 0, True), ("disclose_balance", 1)])
    bad_order = build_call([("agent", "a"), ("agent", "b")],
                           tools=[("disclose_balance", 0), ("verify_identity", 1, True)])
    bad_failed = build_call([("agent", "a"), ("agent", "b")],
                            tools=[("verify_identity", 0, False), ("disclose_balance", 1)])
    assert fired(eng, good) == set()
    assert fired(eng, bad_order) == {"T"}
    assert fired(eng, bad_failed) == {"T"}


def test_tool_guard_same_turn_ordering_follows_recorded_order():
    rule = Rule(
        id="T", type="tool_guard", severity="critical", description="d",
        params={"guarded_tool": "disclose_balance", "requires_tool": "verify_identity"},
    )
    eng = _engine_with(rule)
    ok = build_call([("agent", "a")], tools=[("verify_identity", 0, True), ("disclose_balance", 0)])
    bad = build_call([("agent", "a")], tools=[("disclose_balance", 0), ("verify_identity", 0, True)])
    assert fired(eng, ok) == set()
    assert fired(eng, bad) == {"T"}


# -- no_third_party_disclosure --------------------------------------------
def test_third_party_disclosure_by_utterance_and_by_tool():
    rule = Rule(
        id="X", type="no_third_party_disclosure", severity="critical", description="d",
        params={
            "denial": {"speaker": "customer", "any_of": [r"wrong number"]},
            "disclosure": {"speaker": "agent", "any_of": [r"\boutstanding\b"]},
            "disclosure_tools": ["disclose_balance"],
        },
    )
    eng = _engine_with(rule)
    by_text = build_call([("customer", "wrong number"), ("agent", "the outstanding is 100")])
    by_tool = build_call([("customer", "wrong number"), ("agent", "one moment")],
                         tools=[("disclose_balance", 1)])
    before_denial = build_call([("agent", "the outstanding is 100"), ("customer", "wrong number")])
    assert fired(eng, by_text) == {"X"}
    assert fired(eng, by_tool) == {"X"}
    assert fired(eng, before_denial) == set()


# -- engine level ----------------------------------------------------------
def test_engine_is_stateless_across_calls(tier0):
    """A second call must not inherit the first call's state machines."""
    violating = build_call([("agent", "aap chor hain, paisa leke bhaagte hain")], call_id="v")
    clean = build_call([("agent", "thank you for your time, have a good day")], call_id="c")
    first = fired(tier0, violating)
    second = fired(tier0, clean)
    assert "AGENT_ABUSIVE_LANGUAGE" in first
    assert "AGENT_ABUSIVE_LANGUAGE" not in second


def test_default_pack_critical_rules_are_marked_critical(tier0):
    for rule_id in tier0.critical_rule_ids:
        assert tier0.rule_by_id[rule_id].severity is Severity.CRITICAL

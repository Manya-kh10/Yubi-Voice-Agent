from __future__ import annotations

from auditor.schema import Severity, Tier
from auditor.tiers.tier1 import CLASS_ORDER, DisabledTier1
from auditor.tiers.tier2 import JUDGE_RULES, MockJudge, escalation_sample_hash
from tests.conftest import build_call

PRESSURE = build_call(
    [
        ("agent", "Pay right now, you have only 15 minutes, otherwise we escalate today"),
        ("customer", "please wait"),
        ("agent", "This is your final warning, pay immediately or action will be taken"),
    ]
)


def test_mock_judge_is_deterministic():
    judge = MockJudge()
    a = judge.judge(PRESSURE, {})
    b = judge.judge(PRESSURE, {})
    assert [v.rule_id for v in a.violations] == [v.rule_id for v in b.violations]
    assert [v.confidence for v in a.violations] == [v.confidence for v in b.violations]


def test_mock_judge_only_emits_its_own_rule_ids_at_major_severity():
    for v in MockJudge().judge(PRESSURE, {}).violations:
        assert v.rule_id in JUDGE_RULES
        assert v.severity is Severity.MAJOR
        assert v.tier is Tier.TIER2


def test_mock_judge_evidence_is_grounded_in_an_agent_turn():
    for v in MockJudge().judge(PRESSURE, {}).violations:
        for span in v.evidence:
            turn = PRESSURE.turns[span.turn_idx]
            assert turn.speaker == "agent"
            assert turn.text[span.char_start : span.char_end] == span.text


def test_mock_judge_ignores_customer_speech():
    call = build_call([("customer", "pay right now or else, last warning, 15 minutes")])
    assert MockJudge().judge(call, {}).violations == []


def test_mock_judge_stays_quiet_on_a_polite_call():
    polite = build_call(
        [
            ("agent", "Good morning, this is a service call about your account."),
            ("agent", "Thank you for your time, have a good day."),
        ]
    )
    assert MockJudge().judge(polite, {}).violations == []


def test_escalation_sample_hash_is_uniform_enough_and_stable():
    keys = [escalation_sample_hash(f"call-{i}") for i in range(2000)]
    assert all(0.0 <= k < 1.0 for k in keys)
    assert abs(sum(keys) / len(keys) - 0.5) < 0.05
    assert escalation_sample_hash("call-7") == escalation_sample_hash("call-7")
    assert escalation_sample_hash("call-7", salt="other") != escalation_sample_hash("call-7")


def test_disabled_tier1_is_a_silent_null_object():
    t1 = DisabledTier1()
    violations, scores = t1.evaluate(PRESSURE)
    assert violations == []
    assert set(scores) == set(CLASS_ORDER) and t1.max_score(scores) == 0.0


def test_tier1_emits_major_only_and_grounds_its_evidence(tier1_model):
    threat = build_call(
        [
            ("agent", "If you do not pay today we will file a police case and you can go to jail"),
            ("agent", "Aap chor hain, paisa leke bhaag jaate hain"),
        ]
    )
    violations, scores = tier1_model.evaluate(threat)
    assert set(scores) == set(CLASS_ORDER)
    for v in violations:
        assert v.severity is Severity.MAJOR and v.tier is Tier.TIER1
        for span in v.evidence:
            text = threat.turns[span.turn_idx].text
            assert text[span.char_start : span.char_end] == span.text


def test_tier1_scores_are_probabilities(tier1_model, heldout_calls):
    from auditor.ingest import parse_record

    for g in heldout_calls[:40]:
        record, _ = parse_record(g.record)
        for value in tier1_model.score_call(record).values():
            assert 0.0 <= value <= 1.0


def test_tier1_handles_a_call_with_no_agent_speech(tier1_model):
    call = build_call([("customer", "hello?"), ("customer", "anyone there")])
    violations, scores = tier1_model.evaluate(call)
    assert violations == [] and all(v == 0.0 for v in scores.values())


def test_tier1_artifact_round_trips(tier1_model, tmp_path):
    from auditor.tiers.tier1 import Tier1Model

    path = tier1_model.save(tmp_path / "m.joblib")
    again = Tier1Model.load(path)
    assert again.version == tier1_model.version
    assert again.score_call(PRESSURE) == tier1_model.score_call(PRESSURE)

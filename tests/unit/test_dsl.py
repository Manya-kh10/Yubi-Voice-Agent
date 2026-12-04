from __future__ import annotations

import re

import pytest
import yaml
from pydantic import ValidationError

from auditor.engine.checkers import CheckerSpec
from auditor.engine.dsl import MatcherSpec, Rule, RulePack, compile_pattern, load_rule_pack


def test_default_pack_loads_and_every_rule_compiles(policy_path, rule_pack):
    assert rule_pack.rules, "rule pack must not be empty"
    for rule in rule_pack.active_rules:
        CheckerSpec(rule, rule_pack.matchers)


def test_default_pack_has_the_expected_shape(rule_pack):
    assert len(rule_pack.active_rules) >= 10
    types = {r.type for r in rule_pack.active_rules}
    assert types == {
        "pattern",
        "must_precede",
        "must_occur_within",
        "forbidden_after",
        "metadata_window",
        "tool_guard",
        "no_third_party_disclosure",
    }
    assert len(rule_pack.critical_rule_ids) >= 5


def test_every_pattern_is_a_valid_regex(rule_pack):
    for name, patterns in rule_pack.matchers.items():
        for pattern in patterns:
            compile_pattern(pattern)  # raises re.error on a bad pattern


def test_matching_is_case_insensitive_and_offsets_are_exact():
    m = MatcherSpec(speaker="agent", any_of=[r"\bjail\b"]).resolve({})
    text = "You will go to JAIL tomorrow"
    spans = m.find(text)
    assert spans
    start, end = spans[0]
    assert text[start:end] == "JAIL"


def test_none_of_suppresses_a_match():
    m = MatcherSpec(
        speaker="agent", any_of=[r"guaranteed waiver"], none_of=[r"subject to approval"]
    ).resolve({})
    assert m.find("guaranteed waiver today")
    assert not m.find("guaranteed waiver, subject to approval")


def test_unknown_matcher_reference_is_rejected():
    with pytest.raises(ValueError, match="unknown matcher reference"):
        MatcherSpec(any_of=["@does_not_exist"]).resolve({"other": ["x"]})


def test_duplicate_rule_ids_rejected():
    with pytest.raises(ValidationError):
        RulePack(
            pack_id="p",
            version="1",
            rules=[
                Rule(id="A", type="pattern", severity="minor", description="d",
                     params={"match": {"any_of": ["x"]}}),
                Rule(id="A", type="pattern", severity="minor", description="d",
                     params={"match": {"any_of": ["x"]}}),
            ],
        )


def test_empty_rule_pack_rejected():
    with pytest.raises(ValidationError):
        RulePack(pack_id="p", version="1", rules=[])


def test_missing_required_params_rejected():
    with pytest.raises(ValidationError, match="missing params"):
        Rule(id="A", type="must_occur_within", severity="major", description="d", params={})


def test_rule_id_format_is_enforced():
    with pytest.raises(ValidationError):
        Rule(id="lower case", type="pattern", severity="minor", description="d",
             params={"match": {"any_of": ["x"]}})


def test_unknown_top_level_key_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        yaml.safe_dump({"pack_id": "p", "version": "1", "rules": [], "oops": 1}), encoding="utf-8"
    )
    with pytest.raises(ValidationError):
        load_rule_pack(bad)


def test_disabled_rules_are_excluded(rule_pack):
    pack = rule_pack.model_copy(deep=True)
    pack.rules[0].enabled = False
    assert pack.rules[0].id not in {r.id for r in pack.active_rules}

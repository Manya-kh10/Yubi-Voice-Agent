"""Policy-as-code: YAML -> validated rule objects -> compiled matchers.

The DSL deliberately has only seven rule *types*. Each type is a small,
auditable state machine (see :mod:`auditor.engine.checkers`); everything
domain-specific lives in ``policies/*.yaml`` so a compliance owner can change
policy without touching Python.

Pattern compilation contract
----------------------------
A pattern is a plain Python regex, compiled once per rule pack load with
IGNORECASE and UNICODE (so Devanagari and roman Hinglish share one rule).
There is no rewriting of the pattern and no normalisation of the transcript at
match time: whitespace/Unicode canonicalisation happens once, at ingest
(:mod:`auditor.ingest`), and every character offset downstream refers to that
one canonical record. That is what keeps evidence spans exactly groundable.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from auditor.schema import Severity

RuleType = Literal[
    "pattern",
    "must_precede",
    "must_occur_within",
    "forbidden_after",
    "metadata_window",
    "tool_guard",
    "no_third_party_disclosure",
]

_FLAGS = re.IGNORECASE | re.UNICODE


def compile_pattern(pattern: str) -> re.Pattern[str]:
    """Compile one policy pattern. Raises re.error early, at pack load time."""
    return re.compile(pattern, _FLAGS)


class MatcherSpec(BaseModel):
    """A speaker-scoped set of alternative patterns, optionally with exclusions."""

    model_config = ConfigDict(extra="forbid")

    speaker: Literal["agent", "customer", "any"] = "agent"
    any_of: list[str] = Field(default_factory=list)
    none_of: list[str] = Field(default_factory=list)

    def resolve(self, library: dict[str, list[str]]) -> "CompiledMatcher":
        return CompiledMatcher(
            speaker=self.speaker,
            positive=[compile_pattern(p) for p in _expand(self.any_of, library)],
            negative=[compile_pattern(p) for p in _expand(self.none_of, library)],
        )


class ToolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    require_ok: bool = True


class CompiledMatcher:
    """Immutable, shared across calls: holds only compiled regexes."""

    __slots__ = ("speaker", "positive", "negative")

    def __init__(
        self,
        speaker: str,
        positive: list[re.Pattern[str]],
        negative: list[re.Pattern[str]],
    ) -> None:
        self.speaker = speaker
        self.positive = positive
        self.negative = negative

    def applies_to(self, speaker: str) -> bool:
        return self.speaker == "any" or self.speaker == speaker

    def find(self, text: str, limit: int = 3) -> list[tuple[int, int]]:
        """Return up to ``limit`` (start, end) offsets of positive hits.

        A negative (``none_of``) hit anywhere in the turn suppresses the match;
        this is how we encode "threatening *unless* it is the lawful notice
        wording" without a second rule.
        """
        for neg in self.negative:
            if neg.search(text):
                return []
        spans: list[tuple[int, int]] = []
        for pat in self.positive:
            for m in pat.finditer(text):
                if m.end() > m.start():
                    spans.append((m.start(), m.end()))
                    if len(spans) >= limit:
                        return spans
        return spans


class Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Z0-9_]+$")
    type: RuleType
    severity: Severity
    description: str = Field(min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True

    @model_validator(mode="after")
    def _required_params(self) -> "Rule":
        required = {
            "pattern": ("match",),
            "must_precede": ("trigger",),
            "must_occur_within": ("match", "window_sec"),
            "forbidden_after": ("trigger", "forbidden"),
            "metadata_window": ("start_local", "end_local"),
            "tool_guard": ("guarded_tool", "requires_tool"),
            "no_third_party_disclosure": ("denial", "disclosure"),
        }[self.type]
        missing = [k for k in required if k not in self.params]
        if missing:
            raise ValueError(f"rule {self.id} ({self.type}) missing params: {missing}")
        return self


class RulePack(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack_id: str
    version: str
    jurisdiction: str = "IN"
    matchers: dict[str, list[str]] = Field(default_factory=dict)
    rules: list[Rule]

    @model_validator(mode="after")
    def _unique_ids(self) -> "RulePack":
        ids = [r.id for r in self.rules]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate rule ids: {sorted(dupes)}")
        if not self.rules:
            raise ValueError("rule pack contains no rules")
        return self

    @property
    def active_rules(self) -> list[Rule]:
        return [r for r in self.rules if r.enabled]

    @property
    def critical_rule_ids(self) -> frozenset[str]:
        return frozenset(r.id for r in self.active_rules if r.severity is Severity.CRITICAL)


def _expand(refs: list[str], library: dict[str, list[str]]) -> list[str]:
    """Resolve ``@name`` references into the named matcher library."""
    out: list[str] = []
    for ref in refs:
        if ref.startswith("@"):
            key = ref[1:]
            if key not in library:
                raise ValueError(f"unknown matcher reference @{key}")
            out.extend(library[key])
        else:
            out.append(ref)
    return out


def load_rule_pack(path: str | Path) -> RulePack:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"rule pack {path} must be a YAML mapping")
    return RulePack.model_validate(raw)

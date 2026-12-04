"""Pydantic v2 data model for call records and audit verdicts.

Everything that crosses a process or storage boundary is defined here so that
validation happens exactly once, at the edge (see :mod:`auditor.ingest`).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Speaker = Literal["agent", "customer"]


class Severity(str, Enum):
    """Ordered severity ladder. ``rank`` is used for precedence in the aggregator."""

    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"

    @property
    def rank(self) -> int:
        return {"critical": 3, "major": 2, "minor": 1}[self.value]


class Status(str, Enum):
    CLEAN = "CLEAN"
    VIOLATION = "VIOLATION"
    UNVERIFIED = "UNVERIFIED"


class Tier(str, Enum):
    TIER0 = "tier0"
    TIER1 = "tier1"
    TIER2 = "tier2"


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Turn(Frozen):
    idx: int = Field(ge=0)
    speaker: Speaker
    text: str = Field(max_length=20_000)
    t_start_sec: float = Field(ge=0.0)


class ToolCall(Frozen):
    """A tool invocation made by the voice agent during the call."""

    name: str = Field(min_length=1, max_length=128)
    args: dict[str, Any] = Field(default_factory=dict)
    turn_idx: int = Field(ge=0)
    ok: bool = True  # did the tool return success?


class CallMetadata(Frozen):
    campaign: str = Field(min_length=1, max_length=128)
    consent_recording: bool = False
    consent_ai_contact: bool = False
    dnc_listed: bool = False
    attempt_no: int = Field(default=1, ge=1)


class CallRecord(Frozen):
    call_id: str = Field(min_length=1, max_length=128)
    started_at: datetime
    customer_tz: str = Field(min_length=1, max_length=64)
    language: str = Field(min_length=2, max_length=16)
    turns: tuple[Turn, ...] = ()
    agent_tool_calls: tuple[ToolCall, ...] = ()
    metadata: CallMetadata

    @field_validator("started_at")
    @classmethod
    def _tz_aware_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None or v.tzinfo.utcoffset(v) is None:
            raise ValueError("started_at must be timezone-aware")
        return v.astimezone(timezone.utc)

    @field_validator("customer_tz")
    @classmethod
    def _known_tz(cls, v: str) -> str:
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError, KeyError) as exc:
            raise ValueError(f"unknown timezone {v!r}") from exc
        return v

    @model_validator(mode="after")
    def _turn_indices_and_tool_refs(self) -> "CallRecord":
        for pos, turn in enumerate(self.turns):
            if turn.idx != pos:
                raise ValueError(f"turn idx {turn.idx} out of order at position {pos}")
        n = len(self.turns)
        for tc in self.agent_tool_calls:
            if tc.turn_idx >= n:
                raise ValueError(f"tool call {tc.name} references missing turn {tc.turn_idx}")
        return self

    def turn(self, idx: int) -> Turn:
        return self.turns[idx]

    def transcript_hash(self) -> str:
        payload = [[t.idx, t.speaker, t.text, round(t.t_start_sec, 3)] for t in self.turns]
        return _sha256_json(payload)


class EvidenceSpan(Frozen):
    """A character range inside a specific turn, carrying the quoted text."""

    turn_idx: int = Field(ge=0)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    text: str

    @model_validator(mode="after")
    def _ordered(self) -> "EvidenceSpan":
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be > char_start")
        if len(self.text) != self.char_end - self.char_start:
            raise ValueError("span text length does not match offsets")
        return self

    def key(self) -> tuple[int, int, int]:
        return (self.turn_idx, self.char_start, self.char_end)


class Violation(Frozen):
    rule_id: str = Field(min_length=1, max_length=64)
    severity: Severity
    tier: Tier
    evidence: tuple[EvidenceSpan, ...] = ()
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    detail: str = ""

    def sort_key(self) -> tuple[str, int, str]:
        return (self.rule_id, -self.severity.rank, self.tier.value)


class Verdict(Frozen):
    call_id: str
    status: Status
    violations: tuple[Violation, ...] = ()
    rule_pack_version: str
    model_version: str
    judge_version: str = "none"
    content_hash: str = ""
    reason: str = ""  # populated for UNVERIFIED
    escalated: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> "Verdict":
        if self.status is Status.CLEAN and self.violations:
            raise ValueError("CLEAN verdict cannot carry violations")
        if self.status is Status.VIOLATION and not self.violations:
            raise ValueError("VIOLATION verdict must carry at least one violation")
        return self

    def canonical_payload(self) -> dict[str, Any]:
        """Deterministic, wall-clock-free projection used for ``content_hash``."""
        return {
            "call_id": self.call_id,
            "status": self.status.value,
            "rule_pack_version": self.rule_pack_version,
            "model_version": self.model_version,
            "judge_version": self.judge_version,
            "escalated": self.escalated,
            "reason": self.reason,
            "violations": [
                {
                    "rule_id": v.rule_id,
                    "severity": v.severity.value,
                    "tier": v.tier.value,
                    "confidence": round(v.confidence, 6),
                    "detail": v.detail,
                    "evidence": [
                        [e.turn_idx, e.char_start, e.char_end, e.text] for e in v.evidence
                    ],
                }
                for v in sorted(self.violations, key=lambda v: v.sort_key())
            ],
        }

    def with_hash(self) -> "Verdict":
        return self.model_copy(update={"content_hash": _sha256_json(self.canonical_payload())})

    def max_severity(self) -> Severity | None:
        if not self.violations:
            return None
        return max((v.severity for v in self.violations), key=lambda s: s.rank)


def _sha256_json(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()

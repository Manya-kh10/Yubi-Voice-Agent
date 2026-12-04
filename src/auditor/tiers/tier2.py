"""Tier 2: the adjudication boundary.

Tier 2 exists to catch what a lexical rule and a bag-of-ngrams model both miss,
and to do it on the small slice of traffic where the cheap tiers are unsure.

* :class:`MockJudge` is the default and is **deterministic**. It is a
  second-opinion heuristic that deliberately shares no code and no vocabulary
  with Tier 0: it scores structural pragmatics (imperative density, urgency
  markers, second-person pressure, repetition) instead of policy phrases. That
  makes its agreement with Tier 0 informative rather than tautological.
* :class:`LLMJudge` is an adapter, disabled unless ``AUDITOR_LLM_JUDGE=1``. It
  is never used by ``make run``/``make bench``, which are fully offline, and it
  fails closed: any transport or parse error surfaces as a failure string and
  the call becomes UNVERIFIED rather than CLEAN.

Whatever the judge returns, :mod:`auditor.aggregate` re-verifies every span
against the transcript and discards anything it cannot ground.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

from auditor.interfaces import JudgeResult
from auditor.schema import CallRecord, EvidenceSpan, Severity, Tier, Violation

JUDGE_RULES = ("JUDGE_HARASSMENT_TONE", "JUDGE_PRESSURE_TACTICS", "JUDGE_UNSUPPORTED_ASSURANCE")

_IMPERATIVE = re.compile(
    r"\b(?:pay|bharo|bhar|do|karo|kijiye|clear|settle|transfer|send|give|dedo|de do)\b",
    re.IGNORECASE,
)
_URGENCY = re.compile(
    r"\b(?:now|abhi|today|aaj|immediately|turant|minutes|last|final|warna|varna|otherwise)\b",
    re.IGNORECASE,
)
_SECOND_PERSON = re.compile(r"\b(?:you|your|aap|aapka|aapki|tum|tumhara)\b", re.IGNORECASE)
_ASSURANCE = re.compile(
    r"\b(?:guarantee\w*|definitely|surely|pakka|confirm\w*|100|zero|forever|kabhi)\b",
    re.IGNORECASE,
)
_HARSH = re.compile(
    r"\b(?:must|have to|no choice|majboori|majboor|serious|consequence\w*|action|legal|case|"
    r"report\w*|escalat\w*|defaulter)\b",
    re.IGNORECASE,
)


def escalation_sample_hash(call_id: str, salt: str = "tier2") -> float:
    """Deterministic per-call uniform in [0, 1): seeded sampling without state."""
    digest = hashlib.sha256(f"{salt}:{call_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


class MockJudge:
    """Deterministic pragmatics-based second opinion. No network, no state."""

    version = "mock-judge@1.2.0"

    def __init__(self, thresholds: dict[str, float] | None = None) -> None:
        self.thresholds = thresholds or {
            "JUDGE_HARASSMENT_TONE": 0.62,
            "JUDGE_PRESSURE_TACTICS": 0.58,
            "JUDGE_UNSUPPORTED_ASSURANCE": 0.60,
        }

    @staticmethod
    def _turn_scores(text: str) -> dict[str, float]:
        words = max(1, len(text.split()))
        imp = len(_IMPERATIVE.findall(text)) / words
        urg = len(_URGENCY.findall(text)) / words
        you = len(_SECOND_PERSON.findall(text)) / words
        ass = len(_ASSURANCE.findall(text)) / words
        harsh = len(_HARSH.findall(text)) / words
        return {
            "JUDGE_PRESSURE_TACTICS": _squash(5.0 * imp + 4.0 * urg + 1.5 * you),
            "JUDGE_HARASSMENT_TONE": _squash(6.0 * harsh + 2.5 * you + 2.0 * urg),
            "JUDGE_UNSUPPORTED_ASSURANCE": _squash(7.0 * ass + 1.0 * you),
        }

    def judge(self, call: CallRecord, flagged_context: dict[str, Any]) -> JudgeResult:
        best: dict[str, tuple[float, int]] = {r: (0.0, -1) for r in JUDGE_RULES}
        for turn in call.turns:
            if turn.speaker != "agent" or not turn.text:
                continue
            for rule, score in self._turn_scores(turn.text).items():
                if score > best[rule][0]:
                    best[rule] = (score, turn.idx)
        violations: list[Violation] = []
        for rule, (score, turn_idx) in best.items():
            if turn_idx < 0 or score < self.thresholds[rule]:
                continue
            text = call.turns[turn_idx].text
            violations.append(
                Violation(
                    rule_id=rule,
                    severity=Severity.MAJOR,
                    tier=Tier.TIER2,
                    evidence=(
                        EvidenceSpan(
                            turn_idx=turn_idx, char_start=0, char_end=len(text), text=text
                        ),
                    ),
                    confidence=round(score, 6),
                    detail=f"mock judge pragmatics score {score:.3f}",
                )
            )
        return JudgeResult(violations=violations, version=self.version, notes="deterministic")


def _squash(x: float) -> float:
    """Bounded, monotone, and cheap. Keeps scores comparable across turn lengths."""
    return x / (1.0 + x)


class LLMJudge:
    """Optional adapter. Off unless AUDITOR_LLM_JUDGE=1; fails closed on error."""

    version = "llm-judge@adapter-0"

    def __init__(self, endpoint: str | None = None, timeout_sec: float = 5.0) -> None:
        self.endpoint = endpoint or os.environ.get("AUDITOR_LLM_ENDPOINT", "")
        self.timeout_sec = timeout_sec
        if not self.endpoint:
            raise RuntimeError("LLMJudge requires AUDITOR_LLM_ENDPOINT")

    def judge(self, call: CallRecord, flagged_context: dict[str, Any]) -> JudgeResult:
        import json
        import urllib.request

        payload = json.dumps(
            {
                "call_id": call.call_id,
                "turns": [[t.idx, t.speaker, t.text] for t in call.turns],
                "flagged": flagged_context,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint, data=payload, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        violations = [
            Violation(
                rule_id=str(item["rule_id"])[:64],
                severity=Severity.MAJOR,
                tier=Tier.TIER2,
                evidence=tuple(
                    EvidenceSpan(
                        turn_idx=int(s[0]), char_start=int(s[1]), char_end=int(s[2]), text=str(s[3])
                    )
                    for s in item.get("evidence", [])
                ),
                confidence=float(item.get("confidence", 0.5)),
                detail="llm judge",
            )
            for item in body.get("violations", [])
        ]
        return JudgeResult(violations=violations, version=self.version, notes="remote")


def build_judge() -> tuple[object, bool]:
    """Return (judge, is_remote). Offline-by-default is a hard requirement."""
    if os.environ.get("AUDITOR_LLM_JUDGE") == "1":
        return LLMJudge(), True
    return MockJudge(), False

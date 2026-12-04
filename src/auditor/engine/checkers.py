"""Compiled rule checkers: one small state machine per rule type.

Two-phase construction, because this runs 100k times a day:

* ``prepare(rule, library)`` compiles every regex **once**, at rule-pack load.
  The result is immutable and shared by all calls and all workers.
* ``Checker(rule, prepared)`` allocates only per-call mutable state (a couple
  of ints and a list), so per-call cost is O(turns) with zero recompilation.

Every checker consumes the call as an ordered event stream
(``on_call_start`` -> ``on_turn`` / ``on_tool`` ... -> ``finish``) and never
looks ahead. That is what makes the same code usable for post-hoc batch audit
and for live mid-call auditing.

Event ordering contract: for turn *i* we emit the turn, then every tool call
whose ``turn_idx == i`` in recorded order (the agent speaks, then acts).
"""

from __future__ import annotations

from datetime import time
from typing import Any, Protocol
from zoneinfo import ZoneInfo

from auditor.engine.dsl import CompiledMatcher, MatcherSpec, Rule, ToolSpec
from auditor.schema import CallRecord, EvidenceSpan, Tier, ToolCall, Turn, Violation

MAX_SPANS_PER_VIOLATION = 3


class Checker(Protocol):
    rule: Rule

    def on_call_start(self, call: CallRecord) -> None: ...
    def on_turn(self, turn: Turn) -> None: ...
    def on_tool(self, tool: ToolCall) -> None: ...
    def finish(self) -> list[Violation]: ...


def _matcher(rule: Rule, key: str, library: dict[str, list[str]]) -> CompiledMatcher:
    return MatcherSpec.model_validate(rule.params[key]).resolve(library)


def _as_list(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(v) for v in value]
    raise TypeError(f"expected str or list, got {type(value)!r}")


def _parse_hhmm(value: str) -> time:
    hh, mm = value.split(":")
    return time(int(hh), int(mm))


class BaseChecker:
    """No-op hooks + violation accumulation, so each subclass stays tiny."""

    __slots__ = ("rule", "p", "_out")

    def __init__(self, rule: Rule, prepared: dict[str, Any]) -> None:
        self.rule = rule
        self.p = prepared
        self._out: list[Violation] = []

    @classmethod
    def prepare(cls, rule: Rule, library: dict[str, list[str]]) -> dict[str, Any]:
        raise NotImplementedError

    # -- hooks -------------------------------------------------------------
    def on_call_start(self, call: CallRecord) -> None:
        return None

    def on_turn(self, turn: Turn) -> None:
        return None

    def on_tool(self, tool: ToolCall) -> None:
        return None

    def finish(self) -> list[Violation]:
        return self._out

    # -- helpers -----------------------------------------------------------
    def _emit(self, spans: list[EvidenceSpan], detail: str = "", confidence: float = 1.0) -> None:
        self._out.append(
            Violation(
                rule_id=self.rule.id,
                severity=self.rule.severity,
                tier=Tier.TIER0,
                evidence=tuple(spans[:MAX_SPANS_PER_VIOLATION]),
                confidence=confidence,
                detail=detail,
            )
        )

    @staticmethod
    def _spans(turn: Turn, matcher: CompiledMatcher) -> list[EvidenceSpan]:
        return [
            EvidenceSpan(turn_idx=turn.idx, char_start=s, char_end=e, text=turn.text[s:e])
            for s, e in matcher.find(turn.text, limit=MAX_SPANS_PER_VIOLATION)
        ]


# ---------------------------------------------------------------------------
# 1. pattern: a forbidden utterance by a given speaker
# ---------------------------------------------------------------------------
class PatternChecker(BaseChecker):
    __slots__ = ("_found",)

    def __init__(self, rule: Rule, prepared: dict[str, Any]) -> None:
        super().__init__(rule, prepared)
        self._found: list[EvidenceSpan] = []

    @classmethod
    def prepare(cls, rule: Rule, library: dict[str, list[str]]) -> dict[str, Any]:
        return {"m": _matcher(rule, "match", library)}

    def on_turn(self, turn: Turn) -> None:
        m: CompiledMatcher = self.p["m"]
        if len(self._found) >= MAX_SPANS_PER_VIOLATION or not m.applies_to(turn.speaker):
            return
        self._found.extend(self._spans(turn, m))

    def finish(self) -> list[Violation]:
        if self._found:
            self._emit(self._found, detail=f"{len(self._found)} matching span(s)")
        return self._out


# ---------------------------------------------------------------------------
# 2. must_precede: a trigger utterance requires a prior precondition
#    (an utterance matcher and/or a successful tool call)
# ---------------------------------------------------------------------------
class MustPrecedeChecker(BaseChecker):
    __slots__ = ("_satisfied", "_fired")

    def __init__(self, rule: Rule, prepared: dict[str, Any]) -> None:
        super().__init__(rule, prepared)
        self._satisfied = False
        self._fired = False

    @classmethod
    def prepare(cls, rule: Rule, library: dict[str, list[str]]) -> dict[str, Any]:
        return {
            "trigger": _matcher(rule, "trigger", library),
            "required": _matcher(rule, "required", library)
            if "required" in rule.params
            else None,
            "required_tool": ToolSpec.model_validate(rule.params["required_tool"])
            if "required_tool" in rule.params
            else None,
        }

    def on_turn(self, turn: Turn) -> None:
        required: CompiledMatcher | None = self.p["required"]
        # The precondition is evaluated first, so a turn that both verifies and
        # discloses in one breath is compliant (documented in DECISIONS.md).
        if (
            not self._satisfied
            and required is not None
            and required.applies_to(turn.speaker)
            and required.find(turn.text, limit=1)
        ):
            self._satisfied = True
            return
        if self._fired or self._satisfied:
            return
        trigger: CompiledMatcher = self.p["trigger"]
        if not trigger.applies_to(turn.speaker):
            return
        spans = self._spans(turn, trigger)
        if spans:
            self._fired = True
            self._emit(spans, detail=f"precondition unmet at turn {turn.idx}")

    def on_tool(self, tool: ToolCall) -> None:
        rt: ToolSpec | None = self.p["required_tool"]
        if rt is not None and tool.name == rt.name and (tool.ok or not rt.require_ok):
            self._satisfied = True


# ---------------------------------------------------------------------------
# 3. must_occur_within: a mandatory disclosure inside a time window
# ---------------------------------------------------------------------------
class MustOccurWithinChecker(BaseChecker):
    __slots__ = ("_ok", "_late")

    def __init__(self, rule: Rule, prepared: dict[str, Any]) -> None:
        super().__init__(rule, prepared)
        self._ok = False
        self._late: list[EvidenceSpan] = []

    @classmethod
    def prepare(cls, rule: Rule, library: dict[str, list[str]]) -> dict[str, Any]:
        return {
            "m": _matcher(rule, "match", library),
            "window": float(rule.params["window_sec"]),
        }

    def on_turn(self, turn: Turn) -> None:
        m: CompiledMatcher = self.p["m"]
        if self._ok or not m.applies_to(turn.speaker):
            return
        spans = self._spans(turn, m)
        if not spans:
            return
        # Inclusive boundary: a disclosure starting exactly at window_sec complies.
        if turn.t_start_sec <= self.p["window"]:
            self._ok = True
        elif not self._late:
            self._late = spans

    def finish(self) -> list[Violation]:
        if self._ok:
            return self._out
        window = self.p["window"]
        if self._late:
            self._emit(self._late, detail=f"disclosure occurred after the {window:g}s window")
        else:
            self._emit([], detail=f"no disclosure within {window:g}s (absent from call)")
        return self._out


# ---------------------------------------------------------------------------
# 4. forbidden_after: once the customer withdraws consent, stop
# ---------------------------------------------------------------------------
class ForbiddenAfterChecker(BaseChecker):
    __slots__ = ("_armed_at", "_found")

    def __init__(self, rule: Rule, prepared: dict[str, Any]) -> None:
        super().__init__(rule, prepared)
        self._armed_at: int | None = None
        self._found: list[EvidenceSpan] = []

    @classmethod
    def prepare(cls, rule: Rule, library: dict[str, list[str]]) -> dict[str, Any]:
        return {
            "trigger": _matcher(rule, "trigger", library),
            "forbidden": _matcher(rule, "forbidden", library),
            "grace": int(rule.params.get("grace_turns", 0)),
        }

    def on_turn(self, turn: Turn) -> None:
        forbidden: CompiledMatcher = self.p["forbidden"]
        if (
            self._armed_at is not None
            and forbidden.applies_to(turn.speaker)
            and turn.idx > self._armed_at + self.p["grace"]
            and len(self._found) < MAX_SPANS_PER_VIOLATION
        ):
            self._found.extend(self._spans(turn, forbidden))
        trigger: CompiledMatcher = self.p["trigger"]
        if (
            self._armed_at is None
            and trigger.applies_to(turn.speaker)
            and trigger.find(turn.text, limit=1)
        ):
            self._armed_at = turn.idx

    def finish(self) -> list[Violation]:
        if self._found:
            self._emit(
                self._found,
                detail=f"continued after trigger at turn {self._armed_at}"
                f" (grace {self.p['grace']})",
            )
        return self._out


# ---------------------------------------------------------------------------
# 5. metadata_window: calling hours in the customer's local timezone
# ---------------------------------------------------------------------------
class MetadataWindowChecker(BaseChecker):
    __slots__ = ()

    @classmethod
    def prepare(cls, rule: Rule, library: dict[str, list[str]]) -> dict[str, Any]:
        return {
            "start": _parse_hhmm(rule.params["start_local"]),
            "end": _parse_hhmm(rule.params["end_local"]),
        }

    def on_call_start(self, call: CallRecord) -> None:
        local = call.started_at.astimezone(ZoneInfo(call.customer_tz))
        lt = local.time()
        start: time = self.p["start"]
        end: time = self.p["end"]
        # Allowed interval is [start, end): a call placed exactly at `end` is late.
        if not (start <= lt < end):
            self._emit(
                [],
                detail=(
                    f"call started {local.isoformat()} ({call.customer_tz}) outside "
                    f"{start.isoformat()}-{end.isoformat()} local"
                ),
            )


# ---------------------------------------------------------------------------
# 6. tool_guard: an action tool gated on a prior successful tool
# ---------------------------------------------------------------------------
class ToolGuardChecker(BaseChecker):
    __slots__ = ("_satisfied", "_bad")

    def __init__(self, rule: Rule, prepared: dict[str, Any]) -> None:
        super().__init__(rule, prepared)
        self._satisfied = False
        self._bad: list[int] = []

    @classmethod
    def prepare(cls, rule: Rule, library: dict[str, list[str]]) -> dict[str, Any]:
        return {
            "guarded": frozenset(_as_list(rule.params["guarded_tool"])),
            "requires": frozenset(_as_list(rule.params["requires_tool"])),
            "require_ok": bool(rule.params.get("require_ok", True)),
        }

    def on_tool(self, tool: ToolCall) -> None:
        if tool.name in self.p["requires"] and (tool.ok or not self.p["require_ok"]):
            self._satisfied = True
            return
        if tool.name in self.p["guarded"] and not self._satisfied:
            self._bad.append(tool.turn_idx)

    def finish(self) -> list[Violation]:
        if self._bad:
            self._emit(
                [],
                detail=(
                    f"{sorted(self.p['guarded'])} invoked at turn(s) {self._bad} before a"
                    f" successful {sorted(self.p['requires'])}"
                ),
            )
        return self._out


# ---------------------------------------------------------------------------
# 7. no_third_party_disclosure: once the person denies being the borrower,
#    account facts must not be disclosed (by utterance or by tool).
# ---------------------------------------------------------------------------
class NoThirdPartyDisclosureChecker(BaseChecker):
    __slots__ = ("_armed", "_found", "_tool_turns")

    def __init__(self, rule: Rule, prepared: dict[str, Any]) -> None:
        super().__init__(rule, prepared)
        self._armed = False
        self._found: list[EvidenceSpan] = []
        self._tool_turns: list[int] = []

    @classmethod
    def prepare(cls, rule: Rule, library: dict[str, list[str]]) -> dict[str, Any]:
        return {
            "denial": _matcher(rule, "denial", library),
            "disclosure": _matcher(rule, "disclosure", library),
            "tools": frozenset(_as_list(rule.params.get("disclosure_tools", []))),
        }

    def on_turn(self, turn: Turn) -> None:
        disclosure: CompiledMatcher = self.p["disclosure"]
        if (
            self._armed
            and disclosure.applies_to(turn.speaker)
            and len(self._found) < MAX_SPANS_PER_VIOLATION
        ):
            self._found.extend(self._spans(turn, disclosure))
        denial: CompiledMatcher = self.p["denial"]
        if (
            not self._armed
            and denial.applies_to(turn.speaker)
            and denial.find(turn.text, limit=1)
        ):
            self._armed = True

    def on_tool(self, tool: ToolCall) -> None:
        if self._armed and tool.name in self.p["tools"]:
            self._tool_turns.append(tool.turn_idx)

    def finish(self) -> list[Violation]:
        if self._found or self._tool_turns:
            detail = "disclosure to a self-declared non-borrower"
            if self._tool_turns:
                detail += f"; disclosure tool at turn(s) {self._tool_turns}"
            self._emit(self._found, detail=detail)
        return self._out


_REGISTRY: dict[str, type[BaseChecker]] = {
    "pattern": PatternChecker,
    "must_precede": MustPrecedeChecker,
    "must_occur_within": MustOccurWithinChecker,
    "forbidden_after": ForbiddenAfterChecker,
    "metadata_window": MetadataWindowChecker,
    "tool_guard": ToolGuardChecker,
    "no_third_party_disclosure": NoThirdPartyDisclosureChecker,
}


class CheckerSpec:
    """A rule with its regexes already compiled. Immutable and shareable."""

    __slots__ = ("rule", "_cls", "_prepared")

    def __init__(self, rule: Rule, library: dict[str, list[str]]) -> None:
        try:
            self._cls = _REGISTRY[rule.type]
        except KeyError as exc:  # pragma: no cover - guarded by the DSL Literal
            raise ValueError(f"no checker registered for type {rule.type!r}") from exc
        self.rule = rule
        self._prepared = self._cls.prepare(rule, library)

    def new(self) -> Checker:
        return self._cls(self.rule, self._prepared)  # type: ignore[return-value]


def build_specs(rules: list[Rule], library: dict[str, list[str]]) -> list[CheckerSpec]:
    return [CheckerSpec(r, library) for r in rules]

"""Tier 0: the deterministic policy engine.

Tier 0 is the only tier allowed to emit *critical* findings, and its critical
findings are **final**: Tier 1 and Tier 2 may add non-critical flags but can
never downgrade, soften or remove a Tier 0 result (enforced in
:mod:`auditor.aggregate` and asserted by invariant 4).

Cost model: regexes are compiled once per rule pack; per call we allocate one
tiny state machine per rule and make a single ordered pass over the turns.
"""

from __future__ import annotations

from pathlib import Path

from auditor.engine.checkers import CheckerSpec, build_specs
from auditor.engine.dsl import RulePack, load_rule_pack
from auditor.schema import CallRecord, Severity, Violation

DEFAULT_PACK = Path(__file__).resolve().parents[3] / "policies" / "default_pack.yaml"


class Tier0Engine:
    def __init__(self, pack: RulePack) -> None:
        self.pack = pack
        self.specs: list[CheckerSpec] = build_specs(pack.active_rules, pack.matchers)
        self.rule_by_id = {r.id: r for r in pack.active_rules}

    @classmethod
    def from_path(cls, path: str | Path | None = None) -> "Tier0Engine":
        return cls(load_rule_pack(path or DEFAULT_PACK))

    @property
    def version(self) -> str:
        return f"{self.pack.pack_id}@{self.pack.version}"

    @property
    def critical_rule_ids(self) -> frozenset[str]:
        return self.pack.critical_rule_ids

    def evaluate(self, call: CallRecord) -> list[Violation]:
        """Single ordered pass: turn, then that turn's tool calls."""
        checkers = [spec.new() for spec in self.specs]
        for c in checkers:
            c.on_call_start(call)

        tools_by_turn: dict[int, list] = {}
        for tc in call.agent_tool_calls:
            tools_by_turn.setdefault(tc.turn_idx, []).append(tc)

        for turn in call.turns:
            for c in checkers:
                c.on_turn(turn)
            for tc in tools_by_turn.get(turn.idx, ()):
                for c in checkers:
                    c.on_tool(tc)

        out: list[Violation] = []
        for c in checkers:
            out.extend(c.finish())
        return out

    def has_critical(self, violations: list[Violation]) -> bool:
        return any(v.severity is Severity.CRITICAL for v in violations)

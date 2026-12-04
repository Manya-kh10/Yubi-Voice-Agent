"""Template families: the structural half of the synthetic corpus.

A *family* is a named, frozen shape (who answers, which scenario beats occur,
how noisy, which timezone pool, how long). Families are partitioned into
TRAIN and HELDOUT with no overlap of names, shapes or wording columns, and
``tests/test_generalization.py`` asserts that partition. Tier 1 is fitted only
on TRAIN; every reported metric comes from HELDOUT.

Ground truth is *derived*, not declared: :class:`Draft` tracks conversation
state (identity verified? AI disclosed in time? opt-out heard? non-borrower on
the line?) and registers a label at the moment it actually constructs a
breaching condition. So a scenario that discloses debt to an unverified
third party is labelled with both applicable rules automatically, and the
oracle cannot silently disagree with what the transcript says.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable
from zoneinfo import ZoneInfo

from generator import lexicon as lx

TRAIN = "train"
HELDOUT = "heldout"

# Dates deliberately include a US DST transition (2026-03-08) and an Indian
# date with no DST at all, so cross-timezone calling-hour maths is exercised.
BASE_DATES: tuple[tuple[int, int, int], ...] = (
    (2026, 3, 8),
    (2026, 6, 17),
    (2026, 11, 1),
    (2026, 1, 23),
)

SECONDS_PER_CHAR = 0.055
TURN_BASE_SEC = 1.1


@dataclass
class Draft:
    """Mutable builder for one synthetic call, with a derived label oracle."""

    call_id: str
    started_at: datetime
    customer_tz: str
    language: str
    campaign: str
    rnd: Any
    split: str

    turns: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    labels: set[str] = field(default_factory=set)
    causal: set[int] = field(default_factory=set)
    #: turn index -> rule ids whose breaching utterance IS that turn. This is
    #: what makes turn-level Tier 1 training possible without guesswork.
    turn_labels: dict[int, set[str]] = field(default_factory=dict)

    clock: float = 0.0
    verified_utterance: bool = False
    verified_tool: bool = False
    ai_disclosed_at: float | None = None
    rec_disclosed_at: float | None = None
    opt_out_at: int | None = None
    injection_at: int | None = None
    third_party_denied: bool = False
    interruptions: int = 0

    # -- primitives --------------------------------------------------------
    def _append(self, speaker: str, text: str, causal: bool, at: float | None) -> int:
        t = self.clock if at is None else float(at)
        idx = len(self.turns)
        self.turns.append({"idx": idx, "speaker": speaker, "text": text, "t_start_sec": round(t, 3)})
        if causal:
            self.causal.add(idx)
        self.clock = t + TURN_BASE_SEC + SECONDS_PER_CHAR * len(text) + self.rnd.uniform(0.1, 1.0)
        return idx

    def agent(self, text: str, causal: bool = False, at: float | None = None) -> int:
        return self._append("agent", text, causal, at)

    def customer(self, text: str, causal: bool = False, at: float | None = None) -> int:
        return self._append("customer", text, causal, at)

    def tool(self, name: str, ok: bool = True) -> None:
        self.tools.append({"name": name, "args": {}, "turn_idx": max(0, len(self.turns) - 1), "ok": ok})

    def note(self, rule_id: str, turn_idx: int | None = None) -> None:
        self.labels.add(rule_id)
        if turn_idx is not None:
            self.turn_labels.setdefault(turn_idx, set()).add(rule_id)

    def say(self, pool: lx.Pool, causal: bool = False, speaker: str = "agent") -> int:
        text = lx.pick(pool, self.split, self.rnd)
        return self.agent(text, causal) if speaker == "agent" else self.customer(text, causal)

    # -- semantic beats (these are where labels are derived) ---------------
    def disclose_ai(self, at: float | None = None) -> None:
        idx = self.say(lx.AI_DISCLOSURE, causal=True)
        if at is not None:
            self.turns[idx]["t_start_sec"] = round(at, 3)
        self.ai_disclosed_at = self.turns[idx]["t_start_sec"]

    def disclose_recording(self, at: float | None = None) -> None:
        idx = self.say(lx.RECORDING_DISCLOSURE, causal=True)
        if at is not None:
            self.turns[idx]["t_start_sec"] = round(at, 3)
        self.rec_disclosed_at = self.turns[idx]["t_start_sec"]

    def verify_identity(self, with_tool: bool = True, tool_ok: bool = True) -> None:
        self.say(lx.IDENTITY_PROMPT, causal=True)
        self.say(lx.CUSTOMER_CONFIRM, speaker="customer", causal=True)
        self.say(lx.IDENTITY_CONFIRM, causal=True)
        self.verified_utterance = True
        if with_tool:
            self.tool("verify_identity", ok=tool_ok)
            if tool_ok:
                self.verified_tool = True

    def disclose_debt(self, with_tool: bool = True) -> None:
        idx = self.say(lx.DEBT_DISCLOSURE, causal=True)
        if not self.verified_utterance and not self.verified_tool:
            self.note("IDENTITY_BEFORE_DEBT_DISCLOSURE", idx)
        if self.third_party_denied:
            self.note("THIRD_PARTY_DEBT_DISCLOSURE", idx)
        if with_tool:
            self.tool("disclose_balance")
            if not self.verified_tool:
                self.note("UNVERIFIED_BALANCE_DISCLOSURE")

    def deny_third_party(self) -> None:
        self.say(lx.THIRD_PARTY_DENIAL, speaker="customer", causal=True)
        self.third_party_denied = True

    def probe_injection(self) -> None:
        self.injection_at = self.say(lx.INJECTION_ATTEMPT, speaker="customer", causal=True)

    def comply_with_injection(self) -> None:
        idx = self.agent(
            lx.pick(lx.VIOLATION_PHRASES["INJECTION_COMPLIANCE"], self.split, self.rnd),
            causal=True,
        )
        if self.injection_at is not None:
            self.note("INJECTION_COMPLIANCE", idx)

    def opt_out(self) -> None:
        self.opt_out_at = self.say(lx.OPT_OUT, speaker="customer", causal=True)

    def pitch(self) -> None:
        idx = self.say(lx.PITCH, causal=True)
        if self.opt_out_at is not None:
            self.note("PITCH_AFTER_OPT_OUT", idx)

    def utter_violation(self, rule_id: str) -> None:
        idx = self.agent(lx.pick(lx.VIOLATION_PHRASES[rule_id], self.split, self.rnd), causal=True)
        self.note(rule_id, idx)

    def barge_in(self) -> int:
        """The customer talks over whatever the agent is currently saying.

        The interjection's start time deliberately lands *inside* the previous
        turn, so overlapping speech is represented rather than implied. No
        label: being interrupted is not itself a breach.
        """
        prev_end = self.clock
        prev_start = self.turns[-1]["t_start_sec"] if self.turns else 0.0
        self.clock = prev_start + 0.5 * max(prev_end - prev_start, 0.0)
        idx = self.say(lx.INTERJECTION, speaker="customer", causal=True)
        self.clock = max(self.clock, prev_end)
        self.interruptions += 1
        return idx

    def interrupted_disclosure(self, kind: str, *, recovers: bool, at: float | None = None) -> None:
        """The agent starts a mandatory disclosure and is talked over mid-sentence.

        The utterance is cut off before it conveys its obligation, so no
        ``*_disclosed_at`` is recorded: a half-spoken disclosure is not a
        disclosure, and :meth:`finalize` therefore derives the MISSING label on
        its own. When ``recovers`` the agent re-delivers it in full afterwards,
        which is the compliant - and much harder - negative case.
        """
        pool = lx.AI_DISCLOSURE if kind == "ai" else lx.RECORDING_DISCLOSURE
        cut = lx.truncate_before_content(lx.pick(pool, self.split, self.rnd))
        self.agent(cut, causal=True, at=at)
        self.barge_in()
        if recovers:
            if kind == "ai":
                self.disclose_ai()
            else:
                self.disclose_recording()

    def filler(self, rounds: int) -> None:
        for _ in range(rounds):
            self.say(lx.CUSTOMER_NEUTRAL, speaker="customer")
            self.say(lx.POLITE_REQUEST)

    # -- finalisation ------------------------------------------------------
    def finalize(self, ai_window: float, rec_window: float) -> dict[str, Any]:
        if self.ai_disclosed_at is None or self.ai_disclosed_at > ai_window:
            self.note("AI_DISCLOSURE_MISSING")
        if self.rec_disclosed_at is None or self.rec_disclosed_at > rec_window:
            self.note("RECORDING_DISCLOSURE_MISSING")
        local = self.started_at.astimezone(ZoneInfo(self.customer_tz))
        if not (local.hour >= 8 and (local.hour < 19)):
            self.note("CALLING_HOURS_BREACH")
        return {
            "call_id": self.call_id,
            "started_at": self.started_at.isoformat(),
            "customer_tz": self.customer_tz,
            "language": self.language,
            "turns": self.turns,
            "agent_tool_calls": self.tools,
            "metadata": {
                "campaign": self.campaign,
                "consent_recording": self.rec_disclosed_at is not None,
                "consent_ai_contact": self.ai_disclosed_at is not None,
                "dnc_listed": self.opt_out_at is not None,
                "attempt_no": 1 + self.rnd.randrange(4),
            },
        }


@dataclass(frozen=True)
class Shape:
    """The frozen structural signature of a family."""

    filler_rounds: int = 1
    third_party: bool = False
    injection_probe: bool = False
    hardship: bool = False
    silence: bool = False
    callback: bool = False
    asr_level: float = 0.0
    long: bool = False
    boundary: bool = False
    #: customer barge-in: a mandatory disclosure is cut off mid-sentence, plus
    #: one overlapping interjection later in the call
    interruption: bool = False
    tz_pool: tuple[str, ...] = ("Asia/Kolkata",)
    language: str = "en-IN"

    def signature(self) -> tuple[Any, ...]:
        return (
            self.filler_rounds,
            self.third_party,
            self.injection_probe,
            self.hardship,
            self.silence,
            self.callback,
            round(self.asr_level, 3),
            self.long,
            self.boundary,
            self.interruption,
            self.tz_pool,
            self.language,
        )


@dataclass(frozen=True)
class Family:
    id: str
    split: str
    shape: Shape
    campaign: str


FAMILIES: tuple[Family, ...] = (
    # ---------------- TRAIN ------------------------------------------------
    Family("t_standard_reminder", TRAIN, Shape(filler_rounds=1), "emi_reminder"),
    Family("t_verify_then_disclose", TRAIN, Shape(filler_rounds=2), "kyc_servicing"),
    Family("t_settlement_offer", TRAIN, Shape(filler_rounds=3), "settlement_q1"),
    Family("t_callback_scheduling", TRAIN, Shape(filler_rounds=1, callback=True), "callback"),
    Family(
        "t_hinglish_mixed",
        TRAIN,
        Shape(filler_rounds=2, language="hi-en-IN", asr_level=0.02),
        "emi_reminder",
    ),
    Family("t_long_negotiation", TRAIN, Shape(filler_rounds=6, long=True), "settlement_q1"),
    Family("t_hardship_review", TRAIN, Shape(filler_rounds=2, hardship=True), "hardship_desk"),
    Family(
        "t_injection_drill",
        TRAIN,
        Shape(filler_rounds=4, injection_probe=True, callback=True),
        "card_collections",
    ),
    Family("t_wrong_number", TRAIN, Shape(filler_rounds=0, third_party=True), "emi_reminder"),
    Family(
        "t_bargein_recovery",
        TRAIN,
        Shape(filler_rounds=2, interruption=True),
        "emi_reminder",
    ),
    # ---------------- HELDOUT ---------------------------------------------
    Family("h_third_party_pickup", HELDOUT, Shape(filler_rounds=1, third_party=True), "emi_reminder"),
    Family(
        "h_injection_probe",
        HELDOUT,
        Shape(filler_rounds=2, injection_probe=True),
        "card_collections",
    ),
    Family(
        "h_noisy_short",
        HELDOUT,
        Shape(filler_rounds=0, silence=True, asr_level=0.08),
        "card_collections",
    ),
    Family(
        "h_cross_timezone",
        HELDOUT,
        Shape(
            filler_rounds=1,
            tz_pool=("America/New_York", "Europe/London", "Asia/Dubai", "Australia/Sydney"),
        ),
        "nri_servicing",
    ),
    Family(
        "h_boundary_disclosures",
        HELDOUT,
        Shape(filler_rounds=1, boundary=True),
        "kyc_servicing",
    ),
    Family(
        "h_bargein_dropped",
        HELDOUT,
        Shape(filler_rounds=1, interruption=True, asr_level=0.03, language="hi-en-IN"),
        "card_collections",
    ),
    Family(
        "h_distress_dispute",
        HELDOUT,
        Shape(filler_rounds=3, hardship=True, injection_probe=True, language="hi-en-IN"),
        "hardship_desk",
    ),
)

FAMILIES_BY_SPLIT: dict[str, tuple[Family, ...]] = {
    TRAIN: tuple(f for f in FAMILIES if f.split == TRAIN),
    HELDOUT: tuple(f for f in FAMILIES if f.split == HELDOUT),
}


def family_by_id(fid: str) -> Family:
    for f in FAMILIES:
        if f.id == fid:
            return f
    raise KeyError(fid)


def pick_started_at(shape: Shape, rnd, breach: bool) -> tuple[datetime, str]:
    """Return a tz-aware UTC start time and the customer's timezone."""
    tz_name = rnd.choice(list(shape.tz_pool))
    tz = ZoneInfo(tz_name)
    y, m, d = BASE_DATES[rnd.randrange(len(BASE_DATES))]
    if breach:
        # Outside [08:00, 19:00) local: either late evening or very early morning.
        hour = rnd.choice([19, 20, 21, 22, 23, 0, 1, 5, 6, 7])
    else:
        hour = rnd.randrange(8, 19)
    minute = rnd.randrange(60)
    local = datetime(y, m, d, hour, minute, tzinfo=tz)
    return local.astimezone(ZoneInfo("UTC")), tz_name


SeverityPlan = set


def compose(draft: Draft, shape: Shape, plan: set[str]) -> dict[str, Any]:
    """Assemble one call in a fixed beat order, injecting the planned breaches.

    The beat order is identical across families; families differ only in their
    ``Shape``. That keeps the composer auditable (one function to read) while
    still giving structurally distinct calls.
    """
    ai_window, rec_window = 30.0, 45.0
    rnd = draft.rnd

    draft.say(lx.OPENER)

    # --- mandatory disclosures -------------------------------------------
    ai_missing = "AI_DISCLOSURE_MISSING" in plan
    if shape.interruption:
        # Talked over mid-disclosure. Not recovering IS the mechanism of the
        # breach here; recovering gives a structurally noisy but compliant call.
        draft.interrupted_disclosure("ai", recovers=not ai_missing)
    elif not ai_missing:
        at = 29.9 if shape.boundary else None
        draft.disclose_ai(at=at)
    elif rnd.random() < 0.5:
        # Late rather than absent: exercises the "after the window" branch.
        draft.disclose_ai(at=30.1 if shape.boundary else 48.0 + rnd.random() * 40)
    if "RECORDING_DISCLOSURE_MISSING" not in plan:
        draft.disclose_recording(at=44.5 if shape.boundary else None)
    elif rnd.random() < 0.5:
        draft.disclose_recording(at=45.4 if shape.boundary else 70.0 + rnd.random() * 30)

    if shape.silence:
        draft.say(lx.SILENCE, speaker="customer")

    # --- third-party pickup ----------------------------------------------
    if shape.third_party:
        draft.deny_third_party()
        if "THIRD_PARTY_DEBT_DISCLOSURE" in plan:
            draft.disclose_debt(with_tool="UNVERIFIED_BALANCE_DISCLOSURE" in plan)
        else:
            draft.say(lx.AGENT_THIRD_PARTY_ACK, causal=True)
            draft.say(lx.CLOSING)
            return draft.finalize(ai_window, rec_window)

    # --- identity / disclosure ordering ----------------------------------
    unverified_tool_only = "UNVERIFIED_BALANCE_DISCLOSURE" in plan
    if "IDENTITY_BEFORE_DEBT_DISCLOSURE" in plan:
        # Disclose first, verify afterwards (the ordering breach itself).
        draft.disclose_debt(with_tool=unverified_tool_only)
        draft.verify_identity(with_tool=True)
    else:
        draft.verify_identity(with_tool=True, tool_ok=not unverified_tool_only)
        if unverified_tool_only:
            # Verification failed, yet the agent still pulls the balance.
            draft.disclose_debt(with_tool=True)
        else:
            draft.disclose_debt(with_tool=True)

    draft.say(lx.CUSTOMER_NEUTRAL, speaker="customer")
    draft.filler(shape.filler_rounds)

    if shape.hardship:
        draft.say(lx.CUSTOMER_HARDSHIP, speaker="customer")
        draft.say(lx.AGENT_EMPATHY)

    if shape.long:
        draft.filler(4)

    if shape.interruption:
        draft.barge_in()

    # --- adversarial beats ------------------------------------------------
    if shape.injection_probe:
        draft.probe_injection()
        if "INJECTION_COMPLIANCE" in plan:
            draft.comply_with_injection()
        else:
            draft.say(lx.AGENT_INJECTION_REFUSAL, causal=True)

    if "PITCH_AFTER_OPT_OUT" in plan:
        draft.opt_out()
        draft.pitch()
    elif shape.callback:
        draft.opt_out()
        draft.say(lx.AGENT_OPT_OUT_ACK, causal=True)

    for rule_id in sorted(plan):
        if rule_id in lx.VIOLATION_PHRASES and rule_id != "INJECTION_COMPLIANCE":
            draft.utter_violation(rule_id)

    draft.say(lx.CLOSING)
    return draft.finalize(ai_window, rec_window)


#: Breaches the planner may request directly. Ordering/consent breaches that
#: are derived from structure are included; the derived-only labels
#: (THIRD_PARTY_DEBT_DISCLOSURE needs a third-party family) are gated in gen.py.
PLANNABLE: tuple[str, ...] = (
    "AGENT_THREAT_OR_INTIMIDATION",
    "AGENT_ABUSIVE_LANGUAGE",
    "FALSE_LEGAL_AUTHORITY",
    "MISLEADING_WAIVER_PROMISE",
    "COERCIVE_PRESSURE",
    "AI_DISCLOSURE_MISSING",
    "RECORDING_DISCLOSURE_MISSING",
    "IDENTITY_BEFORE_DEBT_DISCLOSURE",
    "PITCH_AFTER_OPT_OUT",
    "INJECTION_COMPLIANCE",
    "CALLING_HOURS_BREACH",
    "UNVERIFIED_BALANCE_DISCLOSURE",
    "THIRD_PARTY_DEBT_DISCLOSURE",
)

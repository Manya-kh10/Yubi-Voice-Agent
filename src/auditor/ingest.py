"""Validation + canonicalisation + redaction + dedupe at the system edge.

Anything malformed is rejected here and dead-lettered: it must never reach a
tier, because a tier that silently tolerates bad input is how a "CLEAN" verdict
gets issued for a call nobody actually audited (fail-closed, invariant 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from pydantic import ValidationError

from auditor.redact import clean
from auditor.schema import CallMetadata, CallRecord, ToolCall, Turn


class IngestError(ValueError):
    """Raised for an input that cannot be turned into a valid CallRecord."""


@dataclass
class IngestStats:
    accepted: int = 0
    duplicates: int = 0
    rejected: int = 0
    redactions: dict[str, int] = field(default_factory=dict)

    def note_redactions(self, counts: dict[str, int]) -> None:
        for k, v in counts.items():
            self.redactions[k] = self.redactions.get(k, 0) + v

    def as_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "duplicates": self.duplicates,
            "rejected": self.rejected,
            "redactions": dict(sorted(self.redactions.items())),
        }


def _redact_args(value: Any, counts: dict[str, int]) -> Any:
    """Recursively redact string leaves of a tool-call argument payload."""
    if isinstance(value, str):
        text, c = clean(value)
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
        return text
    if isinstance(value, dict):
        return {k: _redact_args(v, counts) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_args(v, counts) for v in value]
    return value


def parse_record(raw: dict[str, Any]) -> tuple[CallRecord, dict[str, int]]:
    """Validate one raw record and return the redacted CallRecord.

    Raises :class:`IngestError` for anything that fails validation.
    """
    if not isinstance(raw, dict):
        raise IngestError(f"record must be a mapping, got {type(raw)!r}")
    # call_id is the exactly-once key, so it is checked before anything else.
    # str(None) == "None" would otherwise collapse every null-id call onto one
    # verdict row -- a silent, catastrophic dedupe bug.
    call_id = raw.get("call_id")
    if not isinstance(call_id, (str, int)) or isinstance(call_id, bool):
        raise IngestError(f"call_id must be a string or int, got {type(call_id)!r}")
    call_id = str(call_id).strip()
    if not call_id:
        raise IngestError("call_id must not be empty")
    # Shape-check the containers before walking them. A `turns` value of
    # "oops" would otherwise iterate characters and raise AttributeError deep
    # inside the loop -- an exception class the handler below did not cover, so
    # a malformed record escaped the dead-letter path as a hard crash.
    for field_name in ("turns", "agent_tool_calls"):
        value = raw.get(field_name)
        if value is not None and not isinstance(value, (list, tuple)):
            raise IngestError(f"{field_name} must be a list, got {type(value)!r}")
    if raw.get("metadata") is not None and not isinstance(raw.get("metadata"), dict):
        raise IngestError("metadata must be a mapping")

    counts: dict[str, int] = {}
    try:
        turns = []
        for pos, t in enumerate(raw.get("turns") or []):
            if not isinstance(t, dict):
                raise IngestError(f"turn {pos} must be a mapping, got {type(t)!r}")
            text, c = clean(str(t.get("text", "")))
            for k, v in c.items():
                counts[k] = counts.get(k, 0) + v
            turns.append(
                Turn(
                    idx=int(t.get("idx", pos)),
                    speaker=t["speaker"],
                    text=text,
                    t_start_sec=float(t.get("t_start_sec", 0.0)),
                )
            )
        for pos, tc in enumerate(raw.get("agent_tool_calls") or []):
            if not isinstance(tc, dict):
                raise IngestError(f"tool call {pos} must be a mapping, got {type(tc)!r}")
        tools = [
            ToolCall(
                name=str(tc["name"]),
                args=_redact_args(tc.get("args") or {}, counts),
                turn_idx=int(tc.get("turn_idx", 0)),
                ok=bool(tc.get("ok", True)),
            )
            for tc in (raw.get("agent_tool_calls") or [])
        ]
        meta_raw = raw.get("metadata") or {}
        metadata = CallMetadata(
            campaign=str(meta_raw.get("campaign", "unknown")),
            consent_recording=bool(meta_raw.get("consent_recording", False)),
            consent_ai_contact=bool(meta_raw.get("consent_ai_contact", False)),
            dnc_listed=bool(meta_raw.get("dnc_listed", False)),
            attempt_no=int(meta_raw.get("attempt_no", 1)),
        )
        record = CallRecord(
            call_id=call_id,
            started_at=raw["started_at"],
            customer_tz=str(raw["customer_tz"]),
            language=str(raw.get("language", "en")),
            turns=tuple(turns),
            agent_tool_calls=tuple(tools),
            metadata=metadata,
        )
    except IngestError:
        raise
    except (ValidationError, KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
        raise IngestError(f"{type(exc).__name__}: {exc}") from exc
    return record, counts


class Ingestor:
    """Stateful edge component: validates, redacts and deduplicates by call_id.

    Dedupe here is a cheap fast path only. The authoritative exactly-once
    guarantee is the UNIQUE constraint in the store (invariant 1), because an
    in-memory set does not survive a worker restart.
    """

    def __init__(self, seen: set[str] | None = None) -> None:
        self._seen: set[str] = seen if seen is not None else set()
        self.stats = IngestStats()

    def __len__(self) -> int:
        return len(self._seen)

    def admit(self, raw: dict[str, Any]) -> CallRecord | None:
        """Return a record to audit, or None if it is a duplicate.

        Raises :class:`IngestError` for invalid input (caller dead-letters it).
        """
        try:
            record, counts = parse_record(raw)
        except IngestError:
            self.stats.rejected += 1
            raise
        if record.call_id in self._seen:
            self.stats.duplicates += 1
            return None
        self._seen.add(record.call_id)
        self.stats.accepted += 1
        self.stats.note_redactions(counts)
        return record

    def admit_all(self, raws: Iterable[dict[str, Any]]) -> Iterable[CallRecord]:
        for raw in raws:
            try:
                rec = self.admit(raw)
            except IngestError:
                continue
            if rec is not None:
                yield rec

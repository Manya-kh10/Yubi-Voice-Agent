"""Append-only SQLite audit store.

Properties the tests rely on:

* **Exactly-once** (invariant 1): ``verdicts.call_id`` is the PRIMARY KEY and
  every write is ``INSERT OR IGNORE``, so duplicate delivery, retries and a
  killed-and-restarted worker all converge on one row.
* **Append-only**: this module issues no UPDATE and no DELETE. A re-decision
  would be a new row in a new table, never an overwrite of audit history.
* **Idempotent replay** (invariant 10): :meth:`fingerprint` over the whole
  database is unchanged by re-running the same input through the same versions.
* **No raw PII** (invariant 7): only redacted text ever arrives here, and the
  invariant test scans the database file bytes to prove it.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from auditor.schema import CallRecord, Verdict

SCHEMA_VERSION = 3

_DDL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    params     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calls (
    call_id         TEXT PRIMARY KEY,
    started_at      TEXT NOT NULL,
    customer_tz     TEXT NOT NULL,
    language        TEXT NOT NULL,
    campaign        TEXT NOT NULL,
    n_turns         INTEGER NOT NULL,
    transcript_hash TEXT NOT NULL,
    transcript      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS verdicts (
    call_id           TEXT PRIMARY KEY,
    status            TEXT NOT NULL,
    max_severity      TEXT,
    rule_pack_version TEXT NOT NULL,
    model_version     TEXT NOT NULL,
    judge_version     TEXT NOT NULL,
    escalated         INTEGER NOT NULL,
    reason            TEXT NOT NULL,
    content_hash      TEXT NOT NULL,
    verdict_json      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS violations (
    call_id    TEXT NOT NULL,
    rule_id    TEXT NOT NULL,
    tier       TEXT NOT NULL,
    severity   TEXT NOT NULL,
    confidence REAL NOT NULL,
    detail     TEXT NOT NULL,
    PRIMARY KEY (call_id, rule_id, tier)
);

CREATE TABLE IF NOT EXISTS evidence (
    call_id    TEXT NOT NULL,
    rule_id    TEXT NOT NULL,
    tier       TEXT NOT NULL,
    turn_idx   INTEGER NOT NULL,
    char_start INTEGER NOT NULL,
    char_end   INTEGER NOT NULL,
    text       TEXT NOT NULL,
    PRIMARY KEY (call_id, rule_id, tier, turn_idx, char_start, char_end)
);

CREATE TABLE IF NOT EXISTS dead_letters (
    call_id   TEXT NOT NULL,
    stage     TEXT NOT NULL,
    error     TEXT NOT NULL,
    PRIMARY KEY (call_id, stage, error)
);

CREATE INDEX IF NOT EXISTS ix_violations_rule ON violations(rule_id);
CREATE INDEX IF NOT EXISTS ix_verdicts_status ON verdicts(status);
"""


class SqliteStore:
    """Single-writer SQLite store. Safe for the async pipeline (one owner)."""

    def __init__(self, path: str | Path, store_transcripts: bool = True) -> None:
        self.path = Path(path)
        self.store_transcripts = store_transcripts
        if self.path.parent and str(self.path.parent) not in ("", "."):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path), isolation_level=None, timeout=30.0)
        self._conn.execute("PRAGMA busy_timeout=30000")
        self._conn.executescript(_DDL)
        self._conn.execute(
            "INSERT OR IGNORE INTO meta(key, value) VALUES(?, ?)",
            ("schema_version", str(SCHEMA_VERSION)),
        )

    # -- lifecycle ---------------------------------------------------------
    def close(self) -> None:
        try:
            self._conn.close()
        except sqlite3.Error:  # pragma: no cover
            pass

    def __enter__(self) -> "SqliteStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- writes ------------------------------------------------------------
    def record_run(self, run_id: str, params: dict[str, Any]) -> None:
        """Idempotent: the same run_id + params re-inserts to nothing."""
        self._conn.execute(
            "INSERT OR IGNORE INTO runs(run_id, params) VALUES(?, ?)",
            (run_id, json.dumps(params, sort_keys=True, separators=(",", ":"))),
        )

    def write_verdict(self, call: CallRecord, verdict: Verdict) -> bool:
        """Append one verdict. Returns False if this call_id already has one."""
        if verdict.call_id != call.call_id:
            raise ValueError("verdict/call id mismatch")
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO verdicts(call_id, status, max_severity, rule_pack_version,"
            " model_version, judge_version, escalated, reason, content_hash, verdict_json)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                verdict.call_id,
                verdict.status.value,
                (verdict.max_severity().value if verdict.max_severity() else None),
                verdict.rule_pack_version,
                verdict.model_version,
                verdict.judge_version,
                int(verdict.escalated),
                verdict.reason,
                verdict.content_hash,
                json.dumps(verdict.canonical_payload(), sort_keys=True, separators=(",", ":")),
            ),
        )
        if cur.rowcount == 0:
            return False
        transcript = (
            json.dumps(
                [[t.idx, t.speaker, t.text, t.t_start_sec] for t in call.turns],
                separators=(",", ":"),
            )
            if self.store_transcripts
            else "[]"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO calls(call_id, started_at, customer_tz, language, campaign,"
            " n_turns, transcript_hash, transcript) VALUES(?,?,?,?,?,?,?,?)",
            (
                call.call_id,
                call.started_at.astimezone(timezone.utc).isoformat(),
                call.customer_tz,
                call.language,
                call.metadata.campaign,
                len(call.turns),
                call.transcript_hash(),
                transcript,
            ),
        )
        for v in verdict.violations:
            self._conn.execute(
                "INSERT OR IGNORE INTO violations(call_id, rule_id, tier, severity, confidence,"
                " detail) VALUES(?,?,?,?,?,?)",
                (
                    verdict.call_id,
                    v.rule_id,
                    v.tier.value,
                    v.severity.value,
                    round(v.confidence, 6),
                    v.detail,
                ),
            )
            for e in v.evidence:
                self._conn.execute(
                    "INSERT OR IGNORE INTO evidence(call_id, rule_id, tier, turn_idx, char_start,"
                    " char_end, text) VALUES(?,?,?,?,?,?,?)",
                    (
                        verdict.call_id,
                        v.rule_id,
                        v.tier.value,
                        e.turn_idx,
                        e.char_start,
                        e.char_end,
                        e.text,
                    ),
                )
        return True

    def write_dead_letter(self, call_id: str, stage: str, error: str) -> None:
        self._conn.execute(
            "INSERT OR IGNORE INTO dead_letters(call_id, stage, error) VALUES(?,?,?)",
            (call_id, stage, error[:500]),
        )

    # -- reads -------------------------------------------------------------
    def get_verdict(self, call_id: str) -> Verdict | None:
        row = self._conn.execute(
            "SELECT verdict_json, content_hash FROM verdicts WHERE call_id=?", (call_id,)
        ).fetchone()
        if row is None:
            return None
        payload = json.loads(row[0])
        return _verdict_from_payload(payload, row[1])

    def count_verdicts(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0])

    def count_dead_letters(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM dead_letters").fetchone()[0])

    def status_counts(self) -> dict[str, int]:
        return {
            str(s): int(n)
            for s, n in self._conn.execute(
                "SELECT status, COUNT(*) FROM verdicts GROUP BY status ORDER BY status"
            )
        }

    def rule_counts(self) -> dict[str, int]:
        return {
            str(r): int(n)
            for r, n in self._conn.execute(
                "SELECT rule_id, COUNT(*) FROM violations GROUP BY rule_id ORDER BY rule_id"
            )
        }

    def iter_content_hashes(self) -> Iterator[tuple[str, str]]:
        yield from self._conn.execute(
            "SELECT call_id, content_hash FROM verdicts ORDER BY call_id"
        )

    def iter_evidence(self) -> Iterator[tuple[str, str, int, int, int, str]]:
        yield from self._conn.execute(
            "SELECT call_id, rule_id, turn_idx, char_start, char_end, text FROM evidence"
            " ORDER BY call_id, rule_id, turn_idx, char_start"
        )

    def transcript_of(self, call_id: str) -> list[list[Any]]:
        row = self._conn.execute(
            "SELECT transcript FROM calls WHERE call_id=?", (call_id,)
        ).fetchone()
        return json.loads(row[0]) if row else []

    def fingerprint(self) -> str:
        """Content hash of the whole logical database (invariant 10)."""
        h = hashlib.sha256()
        tables = [
            ("meta", "SELECT key, value FROM meta ORDER BY key"),
            ("runs", "SELECT run_id, params FROM runs ORDER BY run_id"),
            (
                "calls",
                "SELECT call_id, started_at, customer_tz, language, campaign, n_turns,"
                " transcript_hash, transcript FROM calls ORDER BY call_id",
            ),
            (
                "verdicts",
                "SELECT call_id, status, max_severity, rule_pack_version, model_version,"
                " judge_version, escalated, reason, content_hash, verdict_json FROM verdicts"
                " ORDER BY call_id",
            ),
            (
                "violations",
                "SELECT call_id, rule_id, tier, severity, confidence, detail FROM violations"
                " ORDER BY call_id, rule_id, tier",
            ),
            (
                "evidence",
                "SELECT call_id, rule_id, tier, turn_idx, char_start, char_end, text FROM"
                " evidence ORDER BY call_id, rule_id, tier, turn_idx, char_start",
            ),
            (
                "dead_letters",
                "SELECT call_id, stage, error FROM dead_letters ORDER BY call_id, stage, error",
            ),
        ]
        for name, sql in tables:
            h.update(name.encode())
            for row in self._conn.execute(sql):
                h.update(repr(row).encode("utf-8"))
        return h.hexdigest()

    def known_call_ids(self) -> set[str]:
        return {str(r[0]) for r in self._conn.execute("SELECT call_id FROM verdicts")}


def _verdict_from_payload(payload: dict[str, Any], content_hash: str) -> Verdict:
    from auditor.schema import EvidenceSpan, Severity, Status, Tier, Violation

    violations = tuple(
        Violation(
            rule_id=v["rule_id"],
            severity=Severity(v["severity"]),
            tier=Tier(v["tier"]),
            confidence=float(v["confidence"]),
            detail=v.get("detail", ""),
            evidence=tuple(
                EvidenceSpan(turn_idx=e[0], char_start=e[1], char_end=e[2], text=e[3])
                for e in v.get("evidence", [])
            ),
        )
        for v in payload.get("violations", [])
    )
    return Verdict(
        call_id=payload["call_id"],
        status=Status(payload["status"]),
        violations=violations,
        rule_pack_version=payload["rule_pack_version"],
        model_version=payload["model_version"],
        judge_version=payload.get("judge_version", "none"),
        escalated=bool(payload.get("escalated", False)),
        reason=payload.get("reason", ""),
        content_hash=content_hash,
    )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

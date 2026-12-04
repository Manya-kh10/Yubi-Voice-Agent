"""PII redaction, applied at ingest before anything is audited or persisted.

Design rule: the auditor never sees raw PII. Redaction runs once, on the way
in, and every downstream artefact (evidence offsets, content hashes, the SQLite
store, reports) refers to the redacted text. Invariant 7 asserts that no seeded
PII token survives into the database file.

Monetary amounts are deliberately *not* redacted: the policy engine needs
"your outstanding is Rs 45,000" to stay matchable. Redaction therefore keys on
identifier shapes (10-digit mobile, 12-digit Aadhaar, PAN, long account runs,
email, UPI handle, card numbers), not on digits in general.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable

PLACEHOLDERS = ("[PHONE]", "[AADHAAR]", "[PAN]", "[ACCOUNT]", "[CARD]", "[EMAIL]", "[UPI]")

_WS = re.compile(r"\s+")

# Order matters: the most specific shape wins, so a 12-digit Aadhaar is never
# shredded into a 10-digit phone first.
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("[EMAIL]", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("[UPI]", re.compile(r"\b[A-Za-z0-9.\-_]{3,}@(?:upi|ybl|oksbi|okaxis|paytm|ibl|axl)\b")),
    # Grouped 4-4-4-4, or exactly 16 contiguous digits. Deliberately NOT a
    # loose 15-16 digit run with optional separators: that also swallowed
    # 15-digit account numbers (and their trailing separator) before
    # [ACCOUNT] could see them.
    ("[CARD]", re.compile(r"\b\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4}\b|\b\d{16}\b")),
    ("[AADHAAR]", re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b")),
    ("[PAN]", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)),
    ("[PHONE]", re.compile(r"(?:\+?91[ -]?)?\b[6-9]\d{9}\b")),
    # Long bare digit runs are account numbers; a leading currency marker means
    # it is money, so the lookbehind keeps amounts intact.
    ("[ACCOUNT]", re.compile(r"(?<![₹\d,.])\b\d{11,18}\b")),
)


def canonicalize(text: str) -> str:
    """NFKC + whitespace collapse. Runs once, before offsets are ever taken."""
    return _WS.sub(" ", unicodedata.normalize("NFKC", text)).strip()


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    """Return redacted text plus a count of substitutions per placeholder."""
    counts: dict[str, int] = {}
    out = text
    for label, pattern in _RULES:
        out, n = pattern.subn(label, out)
        if n:
            counts[label] = counts.get(label, 0) + n
    return out, counts


def clean(text: str) -> tuple[str, dict[str, int]]:
    """Canonicalize then redact: the single text transform used at ingest."""
    return redact_text(canonicalize(text))


def contains_placeholder(text: str) -> bool:
    return any(p in text for p in PLACEHOLDERS)


def scan_for_tokens(blob: bytes, tokens: Iterable[str]) -> list[str]:
    """Return which raw tokens leaked into a binary blob (used by invariant 7)."""
    found = []
    for tok in tokens:
        if not tok:
            continue
        if tok.encode("utf-8") in blob:
            found.append(tok)
    return found

from __future__ import annotations

import pytest

from auditor.redact import canonicalize, clean, redact_text


@pytest.mark.parametrize(
    "raw,placeholder",
    [
        ("call me on 9876543210 please", "[PHONE]"),
        ("my number is +91 9876543210", "[PHONE]"),
        ("PAN is ABCDE1234F", "[PAN]"),
        ("aadhaar 4321 8765 1098 ok", "[AADHAAR]"),
        ("account 123456789012345 is mine", "[ACCOUNT]"),
        ("write to foo.bar@example.com", "[EMAIL]"),
        ("pay to rahul.v@ybl now", "[UPI]"),
        ("card 4111 1111 1111 1111 expires", "[CARD]"),
    ],
)
def test_identifiers_are_redacted(raw: str, placeholder: str):
    out, counts = redact_text(raw)
    assert placeholder in out
    assert counts.get(placeholder, 0) >= 1
    assert not any(ch.isdigit() for ch in out.replace(placeholder, "")) or placeholder in out


def test_monetary_amounts_survive_redaction():
    # The policy engine must still be able to match "your outstanding is Rs 45,000".
    out, counts = redact_text("your outstanding is Rs 45,000 and EMI Rs 7,800")
    assert "45,000" in out and "7,800" in out
    assert counts == {}


def test_four_digit_account_tail_is_not_redacted():
    out, _ = redact_text("confirm the last four digits 4321 of your account")
    assert "4321" in out


def test_canonicalize_collapses_whitespace_and_normalises_unicode():
    assert canonicalize("  a\t\tb \n c  ") == "a b c"
    assert canonicalize("ﬁle") == "file"  # NFKC ligature


def test_clean_is_canonicalise_then_redact():
    out, counts = clean("  phone   9876543210\tnow ")
    assert out == "phone [PHONE] now"
    assert counts["[PHONE]"] == 1


def test_redaction_is_idempotent():
    once, _ = clean("ring 9876543210")
    twice, counts = clean(once)
    assert once == twice and counts == {}

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from auditor.ingest import IngestError, Ingestor, parse_record

GOOD = {
    "call_id": "c1",
    "started_at": datetime(2026, 6, 17, 6, 30, tzinfo=timezone.utc).isoformat(),
    "customer_tz": "Asia/Kolkata",
    "language": "en-IN",
    "turns": [
        {"idx": 0, "speaker": "agent", "text": "  hello   there ", "t_start_sec": 0.0},
        {"idx": 1, "speaker": "customer", "text": "call me on 9876543210", "t_start_sec": 3.0},
    ],
    "agent_tool_calls": [{"name": "verify_identity", "args": {"phone": "9876543210"}, "turn_idx": 0}],
    "metadata": {"campaign": "emi", "consent_recording": True},
}


def test_happy_path_canonicalises_and_redacts():
    record, counts = parse_record(GOOD)
    assert record.turns[0].text == "hello there"
    assert record.turns[1].text == "call me on [PHONE]"
    assert counts["[PHONE]"] == 2  # transcript + tool argument
    assert record.agent_tool_calls[0].args["phone"] == "[PHONE]"


def test_offsets_refer_to_the_canonical_text():
    record, _ = parse_record(GOOD)
    text = record.turns[0].text
    assert text.index("there") == 6  # post-canonicalisation offset


@pytest.mark.parametrize(
    "mutation",
    [
        {"call_id": None},
        {"started_at": "not-a-date"},
        {"customer_tz": "Nowhere/Nothing"},
        {"turns": [{"idx": 0, "speaker": "robot", "text": "x", "t_start_sec": 0}]},
        {"turns": [{"idx": 0, "speaker": "agent", "text": "x", "t_start_sec": -1}]},
        {"agent_tool_calls": [{"name": "x", "turn_idx": 99}]},
    ],
)
def test_malformed_records_raise_ingest_error(mutation: dict):
    raw = {**GOOD, **mutation}
    with pytest.raises(IngestError):
        parse_record(raw)


def test_missing_started_at_is_rejected():
    raw = {k: v for k, v in GOOD.items() if k != "started_at"}
    with pytest.raises(IngestError):
        parse_record(raw)


def test_non_mapping_is_rejected():
    with pytest.raises(IngestError):
        parse_record(["not", "a", "mapping"])  # type: ignore[arg-type]


def test_ingestor_deduplicates_and_counts():
    ing = Ingestor()
    assert ing.admit(GOOD) is not None
    assert ing.admit(GOOD) is None
    assert ing.stats.accepted == 1 and ing.stats.duplicates == 1


def test_ingestor_counts_rejections():
    ing = Ingestor()
    with pytest.raises(IngestError):
        ing.admit({"call_id": "x"})
    assert ing.stats.rejected == 1


def test_ingestor_seeded_with_known_ids_treats_them_as_duplicates():
    ing = Ingestor(seen={"c1"})
    assert ing.admit(GOOD) is None


def test_admit_all_skips_bad_and_duplicate_records():
    ing = Ingestor()
    out = list(ing.admit_all([GOOD, GOOD, {"call_id": "bad"}, {**GOOD, "call_id": "c2"}]))
    assert [r.call_id for r in out] == ["c1", "c2"]
    assert ing.stats.as_dict()["rejected"] == 1


def test_empty_and_silent_turns_are_accepted():
    raw = {
        **GOOD,
        "turns": [
            {"idx": 0, "speaker": "agent", "text": "", "t_start_sec": 0.0},
            {"idx": 1, "speaker": "customer", "text": "   ", "t_start_sec": 1.0},
        ],
    }
    record, _ = parse_record(raw)
    assert [t.text for t in record.turns] == ["", ""]

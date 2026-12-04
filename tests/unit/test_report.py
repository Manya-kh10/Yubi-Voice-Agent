from __future__ import annotations

import json
from pathlib import Path

from auditor.report import build_run_report, render_html, to_markdown_table, write_report
from auditor.store import SqliteStore
from tests.conftest import build_call
from tests.unit.test_store import make_verdict

CALL = build_call([("agent", "your outstanding is Rs 100"), ("customer", "ok")])


def _report(store: SqliteStore) -> dict:
    store.write_verdict(CALL, make_verdict(CALL.call_id))
    return build_run_report(
        store,
        versions={"rule_pack": "p@1", "model": "m@1", "judge": "mock@1"},
        config={"workers": 2},
        run_stats={"audited": 1},
        queue_stats={"high_water_mark": 1},
        ingest_stats={"accepted": 1},
    )


def test_report_contains_totals_and_grounded_evidence(store: SqliteStore):
    report = _report(store)
    assert report["totals"]["verdicts"] == 1
    assert report["violations_by_rule"] == {"R": 1}
    example = report["evidence_examples"][0]
    text = CALL.turns[example["turn_idx"]].text
    assert text[example["span"][0] : example["span"][1]] == example["quote"]


def test_report_is_json_serialisable_and_html_is_self_contained(store, tmp_path: Path):
    report = _report(store)
    jp, hp = write_report(report, tmp_path / "r.json", tmp_path / "r.html")
    assert json.loads(jp.read_text(encoding="utf-8"))["versions"]["rule_pack"] == "p@1"
    html = hp.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>")
    # Offline requirement: no external scripts, styles, images or fonts.
    for needle in ("http://", "https://", "<script", "src="):
        assert needle not in html


def test_html_escapes_untrusted_transcript_text(store: SqliteStore, tmp_path: Path):
    from auditor.schema import EvidenceSpan, Severity, Status, Tier, Verdict, Violation

    hostile = "<script>alert(1)</script> & co"
    nasty = build_call([("agent", hostile)], call_id="x1")
    verdict = Verdict(
        call_id="x1",
        status=Status.VIOLATION,
        violations=(
            Violation(
                rule_id="R",
                severity=Severity.CRITICAL,
                tier=Tier.TIER0,
                evidence=(
                    EvidenceSpan(
                        turn_idx=0, char_start=0, char_end=len(hostile), text=hostile
                    ),
                ),
            ),
        ),
        rule_pack_version="p@1",
        model_version="m@1",
    ).with_hash()
    store.write_verdict(nasty, verdict)
    report = build_run_report(
        store, versions={}, config={}, run_stats={}, queue_stats={}, ingest_stats={}
    )
    html = render_html(report)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_markdown_table_renders_requested_columns():
    md = to_markdown_table([{"a": 1, "b": True}, {"a": 2.5, "b": None}], ["a", "b"])
    lines = md.splitlines()
    assert lines[0] == "| a | b |"
    assert lines[2] == "| 1 | yes |"
    assert lines[3] == "| 2.5 | - |"

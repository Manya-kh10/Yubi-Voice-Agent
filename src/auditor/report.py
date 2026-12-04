"""Report generation: a machine-readable JSON artifact and a static HTML view.

No server and no client-side dependencies: the HTML is one self-contained file
with inline CSS, so it opens from disk, survives being emailed to a compliance
owner, and works in an air-gapped environment. The JSON is the contract (CI
asserts on it); the HTML is the human view of the same object.
"""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from auditor.store import SqliteStore

MAX_EVIDENCE_EXAMPLES = 25


def build_run_report(
    store: SqliteStore,
    versions: Mapping[str, str],
    config: Mapping[str, Any],
    run_stats: Mapping[str, Any],
    queue_stats: Mapping[str, Any],
    ingest_stats: Mapping[str, Any],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    status = store.status_counts()
    total = sum(status.values()) or 1
    evidence: list[dict[str, Any]] = []
    for call_id, rule_id, turn_idx, start, end, text in store.iter_evidence():
        if len(evidence) >= MAX_EVIDENCE_EXAMPLES:
            break
        evidence.append(
            {
                "call_id": call_id,
                "rule_id": rule_id,
                "turn_idx": turn_idx,
                "span": [start, end],
                "quote": text,
            }
        )
    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": dict(versions),
        "config": dict(config),
        "totals": {
            "verdicts": sum(status.values()),
            "status_counts": status,
            "violation_rate": round(status.get("VIOLATION", 0) / total, 6),
            "unverified_rate": round(status.get("UNVERIFIED", 0) / total, 6),
            "dead_letters": store.count_dead_letters(),
        },
        "violations_by_rule": store.rule_counts(),
        "pipeline": dict(run_stats),
        "queue": dict(queue_stats),
        "ingest": dict(ingest_stats),
        "evidence_examples": evidence,
    }
    if extra:
        report.update(extra)
    return report


def write_report(
    report: Mapping[str, Any], json_path: str | Path, html_path: str | Path | None = None
) -> tuple[Path, Path | None]:
    jp = Path(json_path)
    jp.parent.mkdir(parents=True, exist_ok=True)
    jp.write_text(json.dumps(report, indent=2, sort_keys=False, default=str), encoding="utf-8")
    hp: Path | None = None
    if html_path is not None:
        hp = Path(html_path)
        hp.parent.mkdir(parents=True, exist_ok=True)
        hp.write_text(render_html(report), encoding="utf-8")
    return jp, hp


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------
_CSS = """
:root { color-scheme: light dark;
  --bg:#ffffff; --fg:#14171a; --muted:#5b6670; --line:#dfe4e8; --card:#f7f9fa;
  --crit:#b3261e; --major:#b26a00; --minor:#4a5568; --ok:#1b6b3a; }
@media (prefers-color-scheme: dark) { :root {
  --bg:#14171a; --fg:#eceff1; --muted:#9aa6b2; --line:#2b3238; --card:#1b1f23;
  --crit:#ff8a80; --major:#ffcc80; --minor:#b0bec5; --ok:#81c995; } }
* { box-sizing:border-box; }
body { margin:0; padding:24px 16px 64px; background:var(--bg); color:var(--fg);
  font:15px/1.55 ui-sans-serif,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }
.wrap { max-width:1060px; margin:0 auto; }
h1 { font-size:24px; margin:0 0 4px; letter-spacing:-0.01em; }
h2 { font-size:17px; margin:34px 0 10px; padding-bottom:6px; border-bottom:1px solid var(--line); }
h3 { font-size:14px; margin:20px 0 8px; color:var(--muted); text-transform:uppercase;
  letter-spacing:.06em; }
.sub { color:var(--muted); font-size:13px; margin:0 0 18px; }
.cards { display:flex; flex-wrap:wrap; gap:10px; margin:16px 0 4px; }
.card { flex:1 1 150px; background:var(--card); border:1px solid var(--line);
  border-radius:10px; padding:12px 14px; }
.card .k { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:.05em; }
.card .v { font-size:22px; font-weight:600; margin-top:2px; font-variant-numeric:tabular-nums; }
table { width:100%; border-collapse:collapse; margin:8px 0 4px; font-size:13.5px; }
th,td { text-align:left; padding:7px 10px; border-bottom:1px solid var(--line);
  vertical-align:top; }
th { color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase;
  letter-spacing:.04em; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
tr:last-child td { border-bottom:none; }
code,pre { font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:12.5px; }
pre { background:var(--card); border:1px solid var(--line); border-radius:8px;
  padding:10px 12px; overflow:auto; }
blockquote { margin:0; padding:2px 0 2px 10px; border-left:3px solid var(--line);
  color:var(--fg); }
.pill { display:inline-block; padding:1px 7px; border-radius:999px; font-size:11.5px;
  border:1px solid var(--line); }
.crit { color:var(--crit); } .major { color:var(--major); } .ok { color:var(--ok); }
.scroll { overflow-x:auto; }
"""

_SKIP_TOP = {"generated_at_utc", "totals", "violations_by_rule", "evidence_examples"}


def render_html(report: Mapping[str, Any]) -> str:
    totals = report.get("totals", {})
    status = totals.get("status_counts", {}) or {}
    versions = report.get("versions", {}) or {}
    parts: list[str] = []
    parts.append(
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Voice Agent Safety Audit</title><style>" + _CSS + "</style></head><body>"
        "<div class='wrap'>"
    )
    parts.append("<h1>Voice Agent Safety Audit</h1>")
    parts.append(
        "<p class='sub'>generated {ts} &middot; rule pack <code>{rp}</code> &middot; "
        "model <code>{mv}</code> &middot; judge <code>{jv}</code></p>".format(
            ts=html.escape(str(report.get("generated_at_utc", ""))),
            rp=html.escape(str(versions.get("rule_pack", "?"))),
            mv=html.escape(str(versions.get("model", "?"))),
            jv=html.escape(str(versions.get("judge", "?"))),
        )
    )

    cards = [
        ("calls audited", totals.get("verdicts", 0)),
        ("violation", status.get("VIOLATION", 0)),
        ("clean", status.get("CLEAN", 0)),
        ("unverified", status.get("UNVERIFIED", 0)),
        ("dead letters", totals.get("dead_letters", 0)),
    ]
    parts.append("<div class='cards'>")
    for k, v in cards:
        parts.append(f"<div class='card'><div class='k'>{html.escape(k)}</div>"
                     f"<div class='v'>{html.escape(str(v))}</div></div>")
    parts.append("</div>")

    by_rule = report.get("violations_by_rule", {}) or {}
    if by_rule:
        parts.append("<h2>Violations by rule</h2><div class='scroll'><table>"
                     "<tr><th>rule id</th><th class='num'>calls</th></tr>")
        for rule, count in sorted(by_rule.items(), key=lambda kv: (-kv[1], kv[0])):
            parts.append(
                f"<tr><td><code>{html.escape(rule)}</code></td>"
                f"<td class='num'>{count}</td></tr>"
            )
        parts.append("</table></div>")

    examples = report.get("evidence_examples", []) or []
    if examples:
        parts.append("<h2>Grounded evidence (sample)</h2><div class='scroll'><table>"
                     "<tr><th>call</th><th>rule</th><th class='num'>turn</th>"
                     "<th class='num'>span</th><th>quote</th></tr>")
        for ex in examples:
            span = ex.get("span", [0, 0])
            parts.append(
                "<tr><td><code>{c}</code></td><td><code>{r}</code></td>"
                "<td class='num'>{t}</td><td class='num'>{a}&ndash;{b}</td>"
                "<td><blockquote>{q}</blockquote></td></tr>".format(
                    c=html.escape(str(ex.get("call_id", ""))),
                    r=html.escape(str(ex.get("rule_id", ""))),
                    t=html.escape(str(ex.get("turn_idx", ""))),
                    a=span[0],
                    b=span[1],
                    q=html.escape(str(ex.get("quote", ""))),
                )
            )
        parts.append("</table></div>")

    for key, value in report.items():
        if key in _SKIP_TOP or key == "versions":
            continue
        parts.append(f"<h2>{html.escape(key.replace('_', ' '))}</h2>")
        parts.append(_render_value(value))

    parts.append("</div></body></html>")
    return "".join(parts)


def _render_value(value: Any, depth: int = 0) -> str:
    if isinstance(value, Mapping):
        if _is_table_of_rows(value):
            return _render_rows(list(value.values()))
        rows = []
        for k, v in value.items():
            if isinstance(v, (Mapping, list, tuple)) and not _is_scalar_seq(v):
                rows.append(
                    f"<tr><th>{html.escape(str(k))}</th><td>{_render_value(v, depth + 1)}</td></tr>"
                )
            else:
                rows.append(
                    f"<tr><th>{html.escape(str(k))}</th>"
                    f"<td class='num'>{html.escape(_fmt(v))}</td></tr>"
                )
        return "<div class='scroll'><table>" + "".join(rows) + "</table></div>"
    if isinstance(value, (list, tuple)):
        if not value:
            return "<p class='sub'>none</p>"
        if _is_scalar_seq(value):
            return "<p><code>" + html.escape(", ".join(_fmt(v) for v in value)) + "</code></p>"
        if all(isinstance(v, Mapping) for v in value):
            return _render_rows(list(value))
        return "<pre>" + html.escape(json.dumps(value, indent=2, default=str)) + "</pre>"
    return f"<p class='num'>{html.escape(_fmt(value))}</p>"


def _render_rows(rows: Sequence[Mapping[str, Any]]) -> str:
    columns: list[str] = []
    for row in rows:
        for k in row:
            if k not in columns:
                columns.append(k)
    head = "".join(
        f"<th class='num'>{html.escape(c)}</th>" if c not in ("rule_id", "stratum", "family",
        "class", "perturbation", "note", "emits_rule", "mode") else f"<th>{html.escape(c)}</th>"
        for c in columns
    )
    body: list[str] = []
    for row in rows:
        cells = []
        for c in columns:
            v = row.get(c, "")
            if isinstance(v, (Mapping, list, tuple)) and not _is_scalar_seq(v):
                cells.append(f"<td>{_render_value(v, 1)}</td>")
            elif isinstance(v, str):
                cells.append(f"<td>{html.escape(v)}</td>")
            else:
                cells.append(f"<td class='num'>{html.escape(_fmt(v))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return "<div class='scroll'><table><tr>" + head + "</tr>" + "".join(body) + "</table></div>"


def _is_scalar_seq(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and all(
        isinstance(x, (int, float, str, bool, type(None))) for x in v
    )


def _is_table_of_rows(v: Mapping[str, Any]) -> bool:
    return bool(v) and all(isinstance(x, Mapping) for x in v.values()) and len(v) > 2


def _fmt(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.6g}"
    if v is None:
        return "-"
    return str(v)


def to_markdown_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    """Markdown rendering used by ``make bench`` for the benchmark summary."""
    head = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_fmt(row.get(c, "")) for c in columns) + " |" for row in rows
    ]
    return "\n".join([head, sep, *body])

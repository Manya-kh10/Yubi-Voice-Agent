"""Command line entry point: ``auditor <command>``.

Commands
--------
``train``     fit the Tier 1 artifact locally (no downloads, ever)
``gen``       write synthetic calls as JSONL
``run``       end-to-end demo: generate, audit, store, report  (``make run``)
``audit``     audit a JSONL file of call records
``eval``      out-of-sample evaluation on HELDOUT families  (``make eval``)
``bench``     throughput / latency / backpressure benchmarks  (``make bench``)
``selftest``  fast invariant smoke test, no pytest required
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Iterator

from auditor.pipeline import AsyncPipeline, AuditConfig, Auditor
from auditor.report import build_run_report, to_markdown_table, write_report
from auditor.store import SqliteStore
from auditor.tiers.tier1 import DEFAULT_ARTIFACT, Tier1Config, Tier1Model, train_tier1

DEFAULT_OUT = Path("out")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _log(msg: str) -> None:
    print(f"[auditor] {msg}", flush=True)


def ensure_model(path: str | Path, n_train: int, seed: int) -> str:
    p = Path(path)
    if p.exists():
        model = Tier1Model.load(p)
        _log(f"tier1 artifact present: {model.version}")
        return model.version
    _log(f"training tier1 artifact (n_train={n_train}) -> {p}")
    t = time.perf_counter()
    model = train_tier1(Tier1Config(n_train=n_train, seed=seed))
    model.save(p)
    _log(f"trained {model.version} in {time.perf_counter() - t:.1f}s")
    return model.version


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                # A malformed line is data, not a crash: dead-letter it downstream.
                yield {"call_id": f"<malformed-line-{line_no}>", "_parse_error": str(exc)}


def write_jsonl(path: str | Path, records: Iterator[dict[str, Any]]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":"), default=str) + "\n")
            n += 1
    return n


def make_config(args: argparse.Namespace) -> AuditConfig:
    return AuditConfig(
        policy_path=args.policy,
        tier1_artifact=args.model,
        enable_tier1=not args.no_tier1,
        enable_tier2=not args.no_tier2,
        uncertain_band=(args.band_lo, args.band_hi),
        tier2_sample_rate=args.sample_rate,
        workers=args.workers,
        queue_maxsize=args.queue,
    )


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------
def cmd_train(args: argparse.Namespace) -> int:
    t = time.perf_counter()
    model = train_tier1(Tier1Config(n_train=args.n, seed=args.seed))
    path = model.save(args.model)
    _log(f"wrote {path} ({path.stat().st_size / 1024:.0f} KiB) in {time.perf_counter() - t:.1f}s")
    _log(f"version={model.version}")
    print(json.dumps({"version": model.version, "train_stats": model.train_stats}, indent=2))
    return 0


def cmd_gen(args: argparse.Namespace) -> int:
    from generator.gen import generate

    calls = generate(
        args.n, split=args.split, seed=args.seed, violation_rate=args.violation_rate
    )
    if args.labels:
        n = write_jsonl(
            args.out,
            (
                {
                    "call_id": g.record["call_id"],
                    "family": g.family_id,
                    "split": g.split,
                    "labels": sorted(g.labels),
                    "record": g.record,
                }
                for g in calls
            ),
        )
    else:
        n = write_jsonl(args.out, (g.record for g in calls))
    _log(f"wrote {n} synthetic calls to {args.out} (split={args.split}, seed={args.seed})")
    return 0


def _run_pipeline(
    raw_records: Any, config: AuditConfig, db_path: str | Path, auditor: Auditor
) -> tuple[Any, AsyncPipeline, SqliteStore]:
    store = SqliteStore(db_path, store_transcripts=config.store_transcripts)
    pipe = AsyncPipeline(auditor, store, config)
    stats = asyncio.run(pipe.run(raw_records))
    return stats, pipe, store


def cmd_run(args: argparse.Namespace) -> int:
    from generator.families import HELDOUT
    from generator.gen import generate

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ensure_model(args.model, args.train_n, args.seed)

    _log(f"generating {args.n} synthetic calls (split={HELDOUT}, seed={args.seed})")
    calls = list(
        generate(args.n, split=HELDOUT, seed=args.seed, violation_rate=args.violation_rate)
    )
    write_jsonl(out / "sample_calls.jsonl", (g.record for g in calls))

    config = make_config(args)
    published = out / "audit.db"
    db = Path(args.db) if args.db else published
    db.parent.mkdir(parents=True, exist_ok=True)
    if db.exists() and not args.append:
        db.unlink()
        for suffix in ("-wal", "-shm"):
            extra = Path(str(db) + suffix)
            if extra.exists():
                extra.unlink()
    auditor = Auditor.build(config)
    _log(f"auditing with {config.workers} workers, queue cap {config.queue_maxsize}")
    stats, pipe, store = _run_pipeline((g.record for g in calls), config, db, auditor)
    _log(
        f"audited {stats.audited} calls in {stats.wall_sec:.2f}s "
        f"({stats.audited / max(stats.wall_sec, 1e-9):.0f} calls/s), "
        f"escalated {stats.escalated}, dead-lettered {stats.dead_lettered}"
    )

    extra: dict[str, Any] = {}
    if not args.no_eval:
        from auditor.evaluate import run_evaluation

        _log(f"running held-out evaluation on {args.eval_n} calls")
        extra["evaluation"] = run_evaluation(
            auditor,
            n_calls=args.eval_n,
            seed=args.seed + 1,
            metamorphic_n=args.metamorphic_n,
            review_per_stratum=args.review_per_stratum,
        )

    report = build_run_report(
        store,
        versions=auditor.versions,
        config=config.as_dict(),
        run_stats=stats.as_dict(),
        queue_stats=pipe.queue.stats.as_dict(),
        ingest_stats=pipe.ingestor.stats.as_dict(),
        extra=extra,
    )
    jp, hp = write_report(report, out / "report.json", out / "report.html")
    store.close()
    if db.resolve() != published.resolve():
        # close() checkpoints and removes the -wal, so this copies one consistent file.
        shutil.copyfile(db, published)
        _log(f"published the audit store to {published}")
    _log(f"wrote {jp} and {hp}")
    _print_run_summary(report)
    return 0


def _print_run_summary(report: dict[str, Any]) -> None:
    totals = report["totals"]
    print()
    print("=== audit summary " + "=" * 50)
    print(f"  verdicts        : {totals['verdicts']}")
    print(f"  status          : {totals['status_counts']}")
    print(f"  violation rate  : {totals['violation_rate']:.4f}")
    print(f"  unverified rate : {totals['unverified_rate']:.4f}")
    print(f"  dead letters    : {totals['dead_letters']}")
    ev = report.get("evaluation")
    if ev:
        crit = ev["spec_clean_transcripts"]["critical"]
        noisy = ev["with_family_asr_noise"]["critical"]
        micro = ev["spec_clean_transcripts"]["micro"]
        print("=== held-out evaluation " + "=" * 44)
        print(f"  families        : {', '.join(ev['heldout_families'])}")
        print(
            f"  critical recall : {crit['recall']} (clean) / {noisy['recall']} (with ASR noise)"
            f"  [n={crit['support']}]"
        )
        print(f"  micro P/R/F1    : {micro['precision']} / {micro['recall']} / {micro['f1']}")
        print(f"  escalation rate : {ev['tier2_escalation']['escalation_rate']}")
        print(f"  review sampling : {ev['review_sampling']['statement']}")
    print("=" * 68)


def cmd_audit(args: argparse.Namespace) -> int:
    config = make_config(args)
    auditor = Auditor.build(config)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats, pipe, store = _run_pipeline(read_jsonl(args.input), config, out / "audit.db", auditor)
    report = build_run_report(
        store,
        versions=auditor.versions,
        config=config.as_dict(),
        run_stats=stats.as_dict(),
        queue_stats=pipe.queue.stats.as_dict(),
        ingest_stats=pipe.ingestor.stats.as_dict(),
    )
    jp, hp = write_report(report, out / "report.json", out / "report.html")
    store.close()
    _log(f"audited {stats.audited}; wrote {jp}, {hp}")
    _print_run_summary(report)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from auditor.evaluate import run_evaluation

    ensure_model(args.model, args.train_n, args.seed)
    config = make_config(args)
    auditor = Auditor.build(config)
    _log(f"evaluating {args.n} held-out calls")
    result = run_evaluation(
        auditor,
        n_calls=args.n,
        seed=args.seed,
        metamorphic_n=args.metamorphic_n,
        review_per_stratum=args.review_per_stratum,
    )
    jp, hp = write_report(result, Path(args.out_dir) / "eval.json", Path(args.out_dir) / "eval.html")
    _log(f"wrote {jp}, {hp}")
    print(json.dumps(
        {
            "critical_recall_clean": result["spec_clean_transcripts"]["critical"]["recall"],
            "critical_recall_noisy": result["with_family_asr_noise"]["critical"]["recall"],
            "micro_clean": result["spec_clean_transcripts"]["micro"],
            "review_sampling": result["review_sampling"]["statement"],
        },
        indent=2,
    ))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from auditor.bench import pipeline_bench, throughput_bench
    from auditor.evaluate import run_evaluation

    ensure_model(args.model, args.train_n, args.seed)
    config = make_config(args)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    _log(f"throughput bench: {args.n} calls, processes={args.processes or 'auto'}")
    throughput = throughput_bench(
        n=args.n, processes=args.processes, seed=args.seed, config=config
    )
    _log(
        f"  {throughput['throughput_calls_per_sec']} calls/s on "
        f"{throughput['processes']} processes ({throughput['wall_sec']}s)"
    )

    _log(f"pipeline bench: {args.pipeline_n} calls, async, workers={args.workers}")
    pipeline = pipeline_bench(
        n=args.pipeline_n,
        workers=args.workers,
        queue_maxsize=args.queue,
        seed=args.seed,
        config=config,
    )
    _log(
        f"  {pipeline['throughput_calls_per_sec']} calls/s single process, "
        f"peak RSS {pipeline['peak_rss_mib']} MiB, "
        f"queue high-water {pipeline['queue']['high_water_mark']}/{args.queue}"
    )

    _log(f"held-out evaluation: {args.eval_n} calls")
    auditor = Auditor.build(config)
    evaluation = run_evaluation(
        auditor,
        n_calls=args.eval_n,
        seed=args.seed + 1,
        metamorphic_n=args.metamorphic_n,
        review_per_stratum=args.review_per_stratum,
    )

    payload = {
        "throughput": throughput,
        "pipeline": pipeline,
        "evaluation": evaluation,
        "versions": auditor.versions,
    }
    jp, hp = write_report(payload, out / "bench.json", out / "bench.html")
    md = _bench_markdown(payload)
    (out / "bench.md").write_text(md, encoding="utf-8")
    _log(f"wrote {jp}, {hp}, {out / 'bench.md'}")
    print()
    print(md)
    return 0


def _bench_markdown(payload: dict[str, Any]) -> str:
    th = payload["throughput"]
    pl = payload["pipeline"]
    ev = payload["evaluation"]
    env = th["environment"]
    lines: list[str] = []
    lines.append("# Benchmarks")
    lines.append("")
    lines.append(
        f"Environment: {env['platform']} / {env['processor']} / {env['cpu_count']} logical CPUs"
        f" / Python {env['python']} / seed {env['seed']}"
    )
    lines.append("")
    lines.append(f"Versions: `{payload['versions']['rule_pack']}`, "
                 f"`{payload['versions']['model']}`, `{payload['versions']['judge']}`")
    lines.append("")
    lines.append("## Throughput")
    lines.append("")
    lines.append(
        to_markdown_table(
            [
                {
                    "path": th["mode"],
                    "processes": th["processes"],
                    "calls": th["n_calls"],
                    "wall_sec": th["wall_sec"],
                    "calls_per_sec": th["throughput_calls_per_sec"],
                    "100k_sec": th["projected_100k_sec"],
                },
                {
                    "path": pl["mode"],
                    "processes": 1,
                    "calls": pl["n_calls"],
                    "wall_sec": pl["wall_sec"],
                    "calls_per_sec": pl["throughput_calls_per_sec"],
                    "100k_sec": round(100_000 / pl["throughput_calls_per_sec"], 1)
                    if pl["throughput_calls_per_sec"]
                    else None,
                },
            ],
            ["path", "processes", "calls", "wall_sec", "calls_per_sec", "100k_sec"],
        )
    )
    lines.append("")
    lines.append("## Latency (ms per call, nearest-rank percentiles)")
    lines.append("")
    lat = th["latency_ms"]
    lines.append(
        to_markdown_table(
            [
                {"stage": name, **{k: v for k, v in lat[name].items() if k in ("p50", "p95", "p99", "mean", "max", "n")}}
                for name in ("tier0", "tier1", "tier2_when_escalated", "end_to_end")
            ],
            ["stage", "p50", "p95", "p99", "mean", "max", "n"],
        )
    )
    lines.append("")
    lines.append("## Memory and backpressure (async single-process path)")
    lines.append("")
    burst = pl["burst"]
    lines.append(
        to_markdown_table(
            [
                {
                    "peak_rss_mib": pl["peak_rss_mib"],
                    "queue_cap": burst["queue_cap"],
                    "burst_offered": burst["offered"],
                    "high_water_mark": burst["high_water_mark"],
                    "backpressure_waits": burst["backpressure_waits"],
                    "dropped": burst["dropped"],
                    "bounded": burst["bounded"],
                    "nothing_lost": burst["nothing_lost"],
                    "replay_idempotent": pl["fingerprint_stable"],
                }
            ],
            [
                "peak_rss_mib",
                "queue_cap",
                "burst_offered",
                "high_water_mark",
                "backpressure_waits",
                "dropped",
                "bounded",
                "nothing_lost",
                "replay_idempotent",
            ],
        )
    )
    lines.append("")
    lines.append("## Per-rule accuracy, HELDOUT families (spec-clean transcripts)")
    lines.append("")
    lines.append(
        to_markdown_table(
            ev["spec_clean_transcripts"]["per_rule"],
            ["rule_id", "support", "tp", "fp", "fn", "precision", "precision_ci95", "recall", "recall_ci95", "f1"],
        )
    )
    lines.append("")
    lines.append("## Per-rule accuracy, HELDOUT families (with intrinsic ASR noise)")
    lines.append("")
    lines.append(
        to_markdown_table(
            ev["with_family_asr_noise"]["per_rule"],
            ["rule_id", "support", "tp", "fp", "fn", "precision", "recall", "f1"],
        )
    )
    lines.append("")
    lines.append("## Metamorphic robustness")
    lines.append("")
    lines.append(
        to_markdown_table(
            ev["metamorphic"]["perturbations"],
            ["perturbation", "claimed_invariant", "critical_recall", "critical_verdict_changes", "n_calls"],
        )
    )
    lines.append("")
    lines.append("## Tier 1 calibration")
    lines.append("")
    lines.append(
        to_markdown_table(
            [
                {k: v for k, v in c.items() if k != "reliability"}
                for c in ev["tier1_calibration"]["classes"]
            ],
            ["class", "emits_rule", "prevalence", "ece", "average_precision"],
        )
    )
    lines.append("")
    lines.append("## Tier 2 escalation and cost model")
    lines.append("")
    esc = ev["tier2_escalation"]
    lines.append(
        to_markdown_table(
            [
                {
                    "escalation_rate": esc["escalation_rate"],
                    "daily_volume": esc["assumptions"]["daily_volume"],
                    "implied_judge_calls_per_day": esc["implied_daily_judge_calls"],
                    "assumed_usd_per_judge_call": esc["assumptions"]["judge_cost_usd_per_call"],
                    "implied_usd_per_day": esc["implied_daily_judge_cost_usd"],
                }
            ],
            [
                "escalation_rate",
                "daily_volume",
                "implied_judge_calls_per_day",
                "assumed_usd_per_judge_call",
                "implied_usd_per_day",
            ],
        )
    )
    lines.append("")
    lines.append("## Review-sampling confidence statement")
    lines.append("")
    lines.append(f"> {ev['review_sampling']['statement']}")
    lines.append("")
    lines.append(
        to_markdown_table(
            ev["review_sampling"]["strata"],
            ["stratum", "population", "weight", "reviewed", "misses", "miss_rate", "miss_rate_upper95"],
        )
    )
    lines.append("")
    return "\n".join(lines)


def cmd_selftest(args: argparse.Namespace) -> int:
    """Fast invariant smoke test that does not need pytest installed."""
    from auditor.ingest import parse_record
    from generator.gen import generate

    config = make_config(args)
    auditor = Auditor.build(config)
    calls = list(generate(120, split="heldout", seed=4242, violation_rate=0.7))
    failures: list[str] = []

    # determinism
    for g in calls[:40]:
        rec, _ = parse_record(g.record)
        a = auditor.audit(rec).verdict
        b = auditor.audit(rec).verdict
        if a.content_hash != b.content_hash:
            failures.append(f"determinism: {rec.call_id}")

    # evidence grounding
    for g in calls:
        rec, _ = parse_record(g.record)
        for v in auditor.audit(rec).verdict.violations:
            for span in v.evidence:
                text = rec.turns[span.turn_idx].text
                if text[span.char_start : span.char_end] != span.text:
                    failures.append(f"grounding: {rec.call_id}/{v.rule_id}")

    # fail-closed
    def boom(_: Any) -> None:
        raise RuntimeError("injected")

    for stage in ("tier0", "tier1", "tier2"):
        faulty = Auditor.build(config, fault_hooks={stage: boom})
        rec, _ = parse_record(calls[0].record)
        verdict = faulty.audit(rec).verdict
        if stage != "tier2" and verdict.status.value != "UNVERIFIED":
            failures.append(f"fail-closed {stage}: got {verdict.status.value}")

    if failures:
        for f in failures[:20]:
            print(f"FAIL {f}")
        _log(f"selftest FAILED ({len(failures)} issues)")
        return 1
    _log("selftest OK: determinism, evidence grounding, fail-closed")
    return 0


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    # Shared options live on a parent parser so they work *after* the
    # subcommand too: `auditor run -n 500 --workers 8` rather than forcing
    # every global flag in front of the verb.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--policy", default=None, help="path to a rule pack YAML")
    common.add_argument("--model", default=str(DEFAULT_ARTIFACT), help="Tier 1 artifact path")
    common.add_argument("--out-dir", default=str(DEFAULT_OUT))
    common.add_argument(
        "--db",
        default=None,
        help="where the audit store lives during the run (default: <out-dir>/audit.db). "
        "Point it at a container-local path when out-dir is a bind mount: SQLite's "
        "write path over a host-filesystem mount dominates per-call latency. The "
        "finished database is copied into out-dir either way.",
    )
    common.add_argument("--seed", type=int, default=20260101)
    common.add_argument("--workers", type=int, default=4)
    common.add_argument("--queue", type=int, default=512)
    common.add_argument("--band-lo", type=float, default=0.35)
    common.add_argument("--band-hi", type=float, default=0.75)
    common.add_argument("--sample-rate", type=float, default=0.01)
    common.add_argument("--no-tier1", action="store_true")
    common.add_argument("--no-tier2", action="store_true")
    common.add_argument("--train-n", type=int, default=5000)
    common.add_argument("--metamorphic-n", type=int, default=600)
    common.add_argument("--review-per-stratum", type=int, default=200)

    parser = argparse.ArgumentParser(prog="auditor", description=__doc__, parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, help_text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=help_text, parents=[common])

    p = add("train", "fit the Tier 1 artifact")
    p.add_argument("-n", type=int, default=5000)
    p.set_defaults(func=cmd_train)

    p = add("gen", "write synthetic calls as JSONL")
    p.add_argument("-n", type=int, default=1000)
    p.add_argument("--split", choices=("train", "heldout"), default="heldout")
    p.add_argument("--violation-rate", type=float, default=0.45)
    p.add_argument("--labels", action="store_true", help="include ground-truth labels")
    p.add_argument("--out", default=str(DEFAULT_OUT / "calls.jsonl"))
    p.set_defaults(func=cmd_gen)

    p = add("run", "generate, audit, store and report end to end")
    p.add_argument("-n", type=int, default=3000)
    p.add_argument("--violation-rate", type=float, default=0.3)
    p.add_argument("--eval-n", type=int, default=1500)
    p.add_argument("--no-eval", action="store_true")
    p.add_argument("--append", action="store_true", help="keep an existing database")
    p.set_defaults(func=cmd_run)

    p = add("audit", "audit a JSONL file")
    p.add_argument("--input", required=True)
    p.set_defaults(func=cmd_audit)

    p = add("eval", "out-of-sample evaluation")
    p.add_argument("-n", type=int, default=4000)
    p.set_defaults(func=cmd_eval)

    p = add("bench", "throughput, latency and backpressure benchmarks")
    p.add_argument("-n", type=int, default=100_000)
    p.add_argument("--pipeline-n", type=int, default=6000)
    p.add_argument("--eval-n", type=int, default=4000)
    p.add_argument("--processes", type=int, default=0)
    p.set_defaults(func=cmd_bench)

    p = add("selftest", "fast invariant smoke test")
    p.set_defaults(func=cmd_selftest)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())

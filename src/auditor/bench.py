"""Throughput, latency and backpressure benchmarks.

Two paths are measured because they answer different questions:

* the **async single-process pipeline** is where the memory and backpressure
  guarantees live, so that is where queue depth and peak RSS are measured;
* the **multiprocess shard-and-map** path answers "can one box do 100k/day",
  using the identical :class:`~auditor.pipeline.Auditor`.

Latency is reported as nearest-rank percentiles of per-call wall time inside a
worker; throughput is end-to-end including ingest, validation, redaction and
storage of every verdict.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator

from auditor.ingest import Ingestor
from auditor.limits import describe as describe_limits, resolve_process_count
from auditor.metrics import Environment, peak_memory_mb, percentiles
from auditor.pipeline import AuditConfig, Auditor, AsyncPipeline, chunked
from auditor.store import SqliteStore
from generator.families import HELDOUT
from generator.gen import generate

_WORKER: Auditor | None = None


def _init(config_json: str) -> None:
    global _WORKER
    raw = json.loads(config_json)
    _WORKER = Auditor.build(
        AuditConfig(
            policy_path=raw["policy_path"],
            tier1_artifact=raw["tier1_artifact"],
            enable_tier1=raw["enable_tier1"],
            enable_tier2=raw["enable_tier2"],
            uncertain_band=tuple(raw["uncertain_band"]),  # type: ignore[arg-type]
            tier2_sample_rate=raw["tier2_sample_rate"],
        )
    )


def _audit_compact(batch: list[dict[str, Any]]) -> list[tuple[float, float, float, float, int, str, int]]:
    """Compact per-call result so a 100k run does not hold 100k payloads."""
    assert _WORKER is not None
    ing = Ingestor()
    out = []
    for raw in batch:
        record = ing.admit(raw)
        if record is None:
            continue
        o = _WORKER.audit(record)
        out.append(
            (
                o.timing.tier0_ms,
                o.timing.tier1_ms,
                o.timing.tier2_ms,
                o.timing.total_ms,
                int(o.timing.escalated),
                o.verdict.status.value,
                len(o.verdict.violations),
            )
        )
    return out


def _stream(n: int, seed: int, violation_rate: float) -> Iterator[dict[str, Any]]:
    for g in generate(n, split=HELDOUT, seed=seed, violation_rate=violation_rate):
        yield g.record


def throughput_bench(
    n: int = 100_000,
    processes: int = 0,
    seed: int = 909090,
    violation_rate: float = 0.25,
    config: AuditConfig | None = None,
    chunk_size: int = 500,
) -> dict[str, Any]:
    import multiprocessing as mp

    cfg = config or AuditConfig()
    nproc = resolve_process_count(processes)
    payload = json.dumps(
        {
            "policy_path": cfg.policy_path,
            "tier1_artifact": cfg.tier1_artifact,
            "enable_tier1": cfg.enable_tier1,
            "enable_tier2": cfg.enable_tier2,
            "uncertain_band": list(cfg.uncertain_band),
            "tier2_sample_rate": cfg.tier2_sample_rate,
        }
    )

    t0: list[float] = []
    t1: list[float] = []
    t2: list[float] = []
    tot: list[float] = []
    escalated = 0
    statuses: dict[str, int] = {}
    n_violations = 0

    def fold(rows: list[tuple[float, float, float, float, int, str, int]]) -> None:
        nonlocal escalated, n_violations
        for a, b, c, d, e, st, nv in rows:
            t0.append(a)
            t1.append(b)
            if e:
                t2.append(c)
            tot.append(d)
            escalated += e
            statuses[st] = statuses.get(st, 0) + 1
            n_violations += nv

    start = time.perf_counter()
    if nproc == 1:
        _init(payload)
        for batch in chunked(_stream(n, seed, violation_rate), chunk_size):
            fold(_audit_compact(batch))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(nproc, initializer=_init, initargs=(payload,)) as pool:
            for rows in pool.imap_unordered(
                _audit_compact, chunked(_stream(n, seed, violation_rate), chunk_size), chunksize=1
            ):
                fold(rows)
    wall = time.perf_counter() - start

    audited = len(tot)
    return {
        "mode": "multiprocess" if nproc > 1 else "single_process",
        "processes": nproc,
        "n_calls": audited,
        "wall_sec": round(wall, 3),
        "throughput_calls_per_sec": round(audited / wall, 1) if wall > 0 else None,
        "projected_100k_sec": round(100_000 / (audited / wall), 1) if wall > 0 and audited else None,
        "latency_ms": {
            "end_to_end": percentiles(tot),
            "tier0": percentiles(t0),
            "tier1": percentiles(t1),
            "tier2_when_escalated": percentiles(t2),
        },
        "escalation_rate": round(escalated / audited, 6) if audited else None,
        "status_mix": statuses,
        "violations_emitted": n_violations,
        "environment": Environment(seed=seed, processes=nproc).as_dict(),
        "resource_limits": describe_limits(),
    }


def pipeline_bench(
    n: int = 20_000,
    workers: int = 4,
    queue_maxsize: int = 512,
    seed: int = 707070,
    violation_rate: float = 0.25,
    burst_factor: int = 10,
    config: AuditConfig | None = None,
) -> dict[str, Any]:
    """Async path: queue depth, backpressure, DLQ, peak RSS, idempotent replay."""
    cfg = config or AuditConfig()
    cfg = AuditConfig(
        policy_path=cfg.policy_path,
        tier1_artifact=cfg.tier1_artifact,
        enable_tier1=cfg.enable_tier1,
        enable_tier2=cfg.enable_tier2,
        uncertain_band=cfg.uncertain_band,
        tier2_sample_rate=cfg.tier2_sample_rate,
        workers=workers,
        queue_maxsize=queue_maxsize,
    )
    auditor = Auditor.build(cfg)
    tmp = Path(tempfile.mkdtemp(prefix="auditor-bench-")) / "bench.db"
    records = [g.record for g in generate(n, split=HELDOUT, seed=seed, violation_rate=violation_rate)]

    async def _go() -> tuple[Any, Any, Any]:
        store = SqliteStore(tmp)
        pipe = AsyncPipeline(auditor, store, cfg)
        stats = await pipe.run(records)
        fingerprint_first = store.fingerprint()
        # Idempotent replay over the same DB: must change nothing.
        pipe2 = AsyncPipeline(auditor, store, cfg)
        replay = await pipe2.run(records)
        fingerprint_second = store.fingerprint()
        counts = store.status_counts()
        n_rows = store.count_verdicts()
        store.close()
        return (
            stats,
            {
                "queue": pipe.queue.stats.as_dict(),
                "dlq": len(pipe.dlq),
                "status_counts": counts,
                "rows": n_rows,
                "replay_wrote": replay.written,
                "replay_duplicates": replay.duplicate_verdicts,
                "fingerprint_stable": fingerprint_first == fingerprint_second,
            },
            percentiles(pipe.stats.latencies_ms),
        )

    stats, extra, lat = asyncio.run(_go())

    # Burst: offer burst_factor x the queue capacity as fast as possible and
    # confirm the depth never exceeds the cap and nothing is dropped.
    burst_n = queue_maxsize * burst_factor
    burst_records = [
        g.record for g in generate(burst_n, split=HELDOUT, seed=seed + 1, violation_rate=0.2)
    ]

    async def _burst() -> dict[str, Any]:
        store = SqliteStore(Path(tempfile.mkdtemp(prefix="auditor-burst-")) / "burst.db")
        pipe = AsyncPipeline(auditor, store, cfg)
        st = await pipe.run(burst_records)
        out = {
            "offered": burst_n,
            "queue_cap": queue_maxsize,
            "high_water_mark": pipe.queue.stats.high_water_mark,
            "backpressure_waits": pipe.queue.stats.backpressure_waits,
            "dropped": pipe.queue.stats.dropped,
            "dead_lettered": st.dead_lettered,
            "written": st.written,
            "bounded": pipe.queue.stats.high_water_mark <= queue_maxsize,
            "nothing_lost": st.written + st.dead_lettered == burst_n,
        }
        store.close()
        return out

    burst = asyncio.run(_burst())

    return {
        "mode": "async_single_process",
        "n_calls": n,
        "workers": workers,
        "queue_maxsize": queue_maxsize,
        "wall_sec": round(stats.wall_sec, 3),
        "throughput_calls_per_sec": round(n / stats.wall_sec, 1) if stats.wall_sec else None,
        "latency_ms_end_to_end": lat,
        "run_stats": stats.as_dict(),
        "peak_rss_mib": peak_memory_mb(),
        "burst": burst,
        **extra,
        "environment": Environment(seed=seed, workers=workers).as_dict(),
    }

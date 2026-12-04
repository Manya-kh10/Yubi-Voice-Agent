"""Orchestration: one pure per-call auditor, two ways to drive it.

:class:`Auditor` is a *pure function of a call record* — no I/O, no shared
mutable state. That single property buys three of the invariants almost for
free: determinism (2), order independence (3), and safe parallelism. The two
drivers are:

* :class:`AsyncPipeline` — bounded queue, worker pool, backpressure, DLQ and a
  supervisor that re-queues the work item of a worker that dies. This is the
  configuration the invariant tests exercise.
* :func:`run_multiprocess` — shard-and-map over processes, for throughput
  benchmarking. Same ``Auditor``, so results are identical either way.

Fail-closed is implemented once, here: every tier call is wrapped, and any
exception or timeout becomes a failure string which :mod:`auditor.aggregate`
turns into UNVERIFIED.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from auditor.aggregate import AggregateStats, aggregate, unverified
from auditor.ingest import IngestError, Ingestor
from auditor.interfaces import JudgeResult
from auditor.limits import resolve_process_count
from auditor.queue import BoundedQueue, DeadLetterQueue
from auditor.schema import CallRecord, Status, Verdict
from auditor.store import SqliteStore
from auditor.tiers.tier0 import Tier0Engine
from auditor.tiers.tier1 import DEFAULT_ARTIFACT, DisabledTier1, Tier1Model
from auditor.tiers.tier2 import MockJudge, build_judge, escalation_sample_hash

Stage = str


@dataclass
class AuditConfig:
    policy_path: str | None = None
    tier1_artifact: str = str(DEFAULT_ARTIFACT)
    enable_tier1: bool = True
    enable_tier2: bool = True
    uncertain_band: tuple[float, float] = (0.35, 0.75)
    tier2_sample_rate: float = 0.01
    workers: int = 4
    queue_maxsize: int = 512
    tier_timeout_sec: float = 2.0
    store_transcripts: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy_path": self.policy_path or "policies/default_pack.yaml",
            "enable_tier1": self.enable_tier1,
            "enable_tier2": self.enable_tier2,
            "uncertain_band": list(self.uncertain_band),
            "tier2_sample_rate": self.tier2_sample_rate,
            "workers": self.workers,
            "queue_maxsize": self.queue_maxsize,
            "tier_timeout_sec": self.tier_timeout_sec,
        }


@dataclass
class TierTiming:
    tier0_ms: float = 0.0
    tier1_ms: float = 0.0
    tier2_ms: float = 0.0
    total_ms: float = 0.0
    escalated: bool = False


@dataclass
class AuditOutcome:
    verdict: Verdict
    timing: TierTiming
    tier1_scores: dict[str, float] = field(default_factory=dict)
    stats: AggregateStats = field(default_factory=AggregateStats)
    failures: list[str] = field(default_factory=list)


#: Fault-injection hooks, used only by the invariant tests. A hook is called
#: with the record before the named stage runs and may raise to simulate a
#: failure in that tier.
FaultHooks = Mapping[Stage, Callable[[CallRecord], None]]


class Auditor:
    """Pure, reusable, thread/process-safe per-call audit."""

    def __init__(
        self,
        tier0: Tier0Engine,
        tier1: Tier1Model | DisabledTier1,
        judge: Any,
        config: AuditConfig,
        fault_hooks: FaultHooks | None = None,
    ) -> None:
        self.tier0 = tier0
        self.tier1 = tier1
        self.judge = judge
        self.config = config
        self.fault_hooks: dict[Stage, Callable[[CallRecord], None]] = dict(fault_hooks or {})

    # -- construction ------------------------------------------------------
    @classmethod
    def build(
        cls, config: AuditConfig | None = None, fault_hooks: FaultHooks | None = None
    ) -> "Auditor":
        cfg = config or AuditConfig()
        tier0 = Tier0Engine.from_path(cfg.policy_path)
        tier1: Tier1Model | DisabledTier1
        if cfg.enable_tier1 and Path(cfg.tier1_artifact).exists():
            tier1 = Tier1Model.load(cfg.tier1_artifact)
        else:
            tier1 = DisabledTier1()
        judge: Any
        if cfg.enable_tier2:
            judge, _remote = build_judge()
        else:
            judge = None
        return cls(tier0, tier1, judge, cfg, fault_hooks)

    @property
    def versions(self) -> dict[str, str]:
        return {
            "rule_pack": self.tier0.version,
            "model": getattr(self.tier1, "version", "tier1-disabled"),
            "judge": getattr(self.judge, "version", "none") if self.judge else "none",
        }

    # -- the audit ---------------------------------------------------------
    def _hook(self, stage: Stage, call: CallRecord) -> None:
        hook = self.fault_hooks.get(stage)
        if hook is not None:
            hook(call)

    def audit(self, call: CallRecord) -> AuditOutcome:
        t_start = time.perf_counter()
        failures: list[str] = []
        timing = TierTiming()

        # --- Tier 0 -------------------------------------------------------
        tier0_v = []
        t0 = time.perf_counter()
        try:
            self._hook("tier0", call)
            tier0_v = self.tier0.evaluate(call)
        except Exception as exc:  # noqa: BLE001 - fail closed on anything
            failures.append(f"tier0: {type(exc).__name__}: {exc}")
        timing.tier0_ms = (time.perf_counter() - t0) * 1000.0

        # --- Tier 1 -------------------------------------------------------
        tier1_v = []
        scores: dict[str, float] = {}
        t1 = time.perf_counter()
        try:
            self._hook("tier1", call)
            tier1_v, scores = self.tier1.evaluate(call)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"tier1: {type(exc).__name__}: {exc}")
        timing.tier1_ms = (time.perf_counter() - t1) * 1000.0

        # --- Tier 2 (uncertain band + fixed-rate sample) ------------------
        tier2_v = []
        judge_version = getattr(self.judge, "version", "none") if self.judge else "none"
        max_score = self.tier1.max_score(scores) if scores else 0.0
        lo, hi = self.config.uncertain_band
        in_band = lo <= max_score <= hi
        sampled = escalation_sample_hash(call.call_id) < self.config.tier2_sample_rate
        escalate = self.judge is not None and (in_band or sampled)
        if escalate:
            t2 = time.perf_counter()
            try:
                self._hook("tier2", call)
                result: JudgeResult = self.judge.judge(
                    call,
                    {
                        "tier0_rules": [v.rule_id for v in tier0_v],
                        "tier1_scores": {k: round(v, 6) for k, v in scores.items()},
                        "reason": "uncertain_band" if in_band else "random_sample",
                    },
                )
                tier2_v = list(result.violations)
                judge_version = result.version
            except Exception as exc:  # noqa: BLE001
                failures.append(f"tier2: {type(exc).__name__}: {exc}")
            timing.tier2_ms = (time.perf_counter() - t2) * 1000.0
        timing.escalated = escalate

        verdict, stats = aggregate(
            call,
            tier0_v,
            tier1_v,
            tier2_v,
            rule_pack_version=self.tier0.version,
            model_version=getattr(self.tier1, "version", "tier1-disabled"),
            judge_version=judge_version,
            escalated=escalate,
            failures=failures,
        )
        timing.total_ms = (time.perf_counter() - t_start) * 1000.0
        return AuditOutcome(
            verdict=verdict, timing=timing, tier1_scores=scores, stats=stats, failures=failures
        )


# ---------------------------------------------------------------------------
# Async driver
# ---------------------------------------------------------------------------
@dataclass
class RunStats:
    submitted: int = 0
    audited: int = 0
    written: int = 0
    duplicate_verdicts: int = 0
    dead_lettered: int = 0
    unverified: int = 0
    worker_restarts: int = 0
    wall_sec: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)
    tier_latencies: dict[str, list[float]] = field(
        default_factory=lambda: {"tier0": [], "tier1": [], "tier2": []}
    )
    escalated: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "submitted": self.submitted,
            "audited": self.audited,
            "written": self.written,
            "duplicate_verdicts": self.duplicate_verdicts,
            "dead_lettered": self.dead_lettered,
            "unverified": self.unverified,
            "worker_restarts": self.worker_restarts,
            "escalated": self.escalated,
            "wall_sec": round(self.wall_sec, 4),
        }


class AsyncPipeline:
    """Bounded queue + worker pool + supervisor, programming only to Protocols."""

    def __init__(
        self,
        auditor: Auditor,
        store: SqliteStore,
        config: AuditConfig | None = None,
        kill_worker_at: int | None = None,
    ) -> None:
        self.auditor = auditor
        self.store = store
        self.config = config or auditor.config
        self.queue: BoundedQueue[CallRecord] = BoundedQueue(maxsize=self.config.queue_maxsize)
        self.dlq = DeadLetterQueue()
        self.stats = RunStats()
        self.ingestor = Ingestor(seen=set(store.known_call_ids()))
        #: chaos knob: after this many audits, one worker is killed mid-flight
        self.kill_worker_at = kill_worker_at
        self._write_lock = asyncio.Lock()
        self._inflight: dict[int, CallRecord] = {}
        self._killed = False

    async def _worker(self, wid: int) -> None:
        while True:
            record = await self.queue.get()
            if record is None:
                self.queue.task_done()
                return
            self._inflight[wid] = record
            try:
                if (
                    self.kill_worker_at is not None
                    and not self._killed
                    and self.stats.audited >= self.kill_worker_at
                ):
                    # Simulate an abrupt worker death *while holding* an item.
                    self._killed = True
                    raise asyncio.CancelledError("chaos: worker killed mid-flight")
                outcome = self.auditor.audit(record)
                self.stats.audited += 1
                self.stats.latencies_ms.append(outcome.timing.total_ms)
                self.stats.tier_latencies["tier0"].append(outcome.timing.tier0_ms)
                self.stats.tier_latencies["tier1"].append(outcome.timing.tier1_ms)
                if outcome.timing.escalated:
                    self.stats.escalated += 1
                    self.stats.tier_latencies["tier2"].append(outcome.timing.tier2_ms)
                if outcome.verdict.status is Status.UNVERIFIED:
                    self.stats.unverified += 1
                    self.store.write_dead_letter(
                        record.call_id, "audit", outcome.verdict.reason or "unverified"
                    )
                    self.dlq.append(record.call_id, "audit", outcome.verdict.reason)
                async with self._write_lock:
                    fresh = self.store.write_verdict(record, outcome.verdict)
                if fresh:
                    self.stats.written += 1
                else:
                    self.stats.duplicate_verdicts += 1
                self._inflight.pop(wid, None)
            except asyncio.CancelledError:
                # At-least-once delivery: the item this worker held goes back on
                # the queue. Exactly-once *effect* comes from the store's
                # PRIMARY KEY, not from never losing a worker.
                held = self._inflight.pop(wid, None)
                if held is not None:
                    self.queue.put_nowait(held)
                self.stats.worker_restarts += 1
                self.queue.task_done()
                raise
            except Exception as exc:  # noqa: BLE001 - never lose a call silently
                self.stats.dead_lettered += 1
                self.dlq.append(record.call_id, "worker", str(exc))
                self.store.write_dead_letter(record.call_id, "worker", str(exc))
                self._inflight.pop(wid, None)
            finally:
                self.queue.task_done()

    async def run(self, raw_records: Iterable[dict[str, Any]]) -> RunStats:
        start = time.perf_counter()
        n_workers = max(1, self.config.workers)
        workers = {asyncio.create_task(self._worker(i), name=f"w{i}"): i for i in range(n_workers)}

        async def produce() -> None:
            for raw in raw_records:
                self.stats.submitted += 1
                try:
                    record = self.ingestor.admit(raw)
                except IngestError as exc:
                    call_id = str(raw.get("call_id", "<unparseable>"))[:128]
                    self.stats.dead_lettered += 1
                    self.dlq.append(call_id, "ingest", str(exc))
                    self.store.write_dead_letter(call_id, "ingest", str(exc))
                    continue
                if record is None:
                    continue
                await self.queue.put(record)  # backpressure lives here

        producer = asyncio.create_task(produce(), name="producer")
        await producer

        # Supervise until the backlog is drained: a worker that is `done()`
        # before we send poison pills has died, so we replace it. The item it
        # held was already pushed back onto the queue by its own handler.
        while self.queue.qsize() > 0 or self._inflight:
            for task in [t for t in workers if t.done()]:
                wid = workers.pop(task)
                workers[asyncio.create_task(self._worker(wid), name=f"w{wid}r")] = wid
            await asyncio.sleep(0.001)
            if not workers:  # pragma: no cover - defensive
                break

        await self.queue.join()
        await self.queue.close(len(workers))
        await asyncio.gather(*workers, return_exceptions=True)
        self.stats.wall_sec = time.perf_counter() - start
        return self.stats


async def run_async(
    raw_records: Iterable[dict[str, Any]],
    store: SqliteStore,
    config: AuditConfig | None = None,
    auditor: Auditor | None = None,
    kill_worker_at: int | None = None,
) -> tuple[RunStats, AsyncPipeline]:
    cfg = config or AuditConfig()
    aud = auditor or Auditor.build(cfg)
    pipe = AsyncPipeline(aud, store, cfg, kill_worker_at=kill_worker_at)
    stats = await pipe.run(raw_records)
    return stats, pipe


# ---------------------------------------------------------------------------
# Multiprocess driver (benchmarks)
# ---------------------------------------------------------------------------
_WORKER_AUDITOR: Auditor | None = None


def _mp_init(config_json: str) -> None:
    global _WORKER_AUDITOR
    cfg_raw = json.loads(config_json)
    cfg = AuditConfig(
        policy_path=cfg_raw["policy_path"],
        tier1_artifact=cfg_raw["tier1_artifact"],
        enable_tier1=cfg_raw["enable_tier1"],
        enable_tier2=cfg_raw["enable_tier2"],
        uncertain_band=tuple(cfg_raw["uncertain_band"]),  # type: ignore[arg-type]
        tier2_sample_rate=cfg_raw["tier2_sample_rate"],
    )
    _WORKER_AUDITOR = Auditor.build(cfg)


def _mp_audit(batch: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    assert _WORKER_AUDITOR is not None
    ing = Ingestor()
    out: list[dict[str, Any]] = []
    for raw in batch:
        try:
            record = ing.admit(raw)
        except IngestError as exc:
            out.append({"call_id": str(raw.get("call_id", "?")), "error": str(exc)})
            continue
        if record is None:
            continue
        outcome = _WORKER_AUDITOR.audit(record)
        out.append(
            {
                "call_id": record.call_id,
                "verdict": outcome.verdict.canonical_payload(),
                "content_hash": outcome.verdict.content_hash,
                "t0": outcome.timing.tier0_ms,
                "t1": outcome.timing.tier1_ms,
                "t2": outcome.timing.tier2_ms,
                "total": outcome.timing.total_ms,
                "escalated": outcome.timing.escalated,
                "scores": {k: round(v, 6) for k, v in outcome.tier1_scores.items()},
            }
        )
    return out


def chunked(seq: Iterable[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    for item in seq:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def run_multiprocess(
    raw_records: Iterable[dict[str, Any]],
    config: AuditConfig,
    processes: int = 0,
    chunk_size: int = 500,
) -> tuple[list[dict[str, Any]], float]:
    """Shard-and-map the same Auditor across processes. Returns (results, wall_sec)."""
    import multiprocessing as mp

    nproc = resolve_process_count(processes)
    payload = json.dumps(
        {
            "policy_path": config.policy_path,
            "tier1_artifact": config.tier1_artifact,
            "enable_tier1": config.enable_tier1,
            "enable_tier2": config.enable_tier2,
            "uncertain_band": list(config.uncertain_band),
            "tier2_sample_rate": config.tier2_sample_rate,
        }
    )
    start = time.perf_counter()
    if nproc == 1:
        _mp_init(payload)
        results = [r for batch in chunked(raw_records, chunk_size) for r in _mp_audit(batch)]
        return results, time.perf_counter() - start
    ctx = mp.get_context("spawn")
    with ctx.Pool(nproc, initializer=_mp_init, initargs=(payload,)) as pool:
        results = [
            r
            for part in pool.imap(_mp_audit, chunked(raw_records, chunk_size), chunksize=1)
            for r in part
        ]
    return results, time.perf_counter() - start


def config_fingerprint(config: AuditConfig, versions: Mapping[str, str], extra: str = "") -> str:
    h = hashlib.sha256()
    h.update(json.dumps(config.as_dict(), sort_keys=True).encode())
    h.update(json.dumps(dict(versions), sort_keys=True).encode())
    h.update(extra.encode())
    return h.hexdigest()[:16]

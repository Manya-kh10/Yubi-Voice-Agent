"""Container-aware resource limits.

A container is not the host. ``os.cpu_count()`` reports the *machine's* logical
CPUs even when the cgroup grants a 2-CPU quota and 3 GiB of memory, so sizing a
worker pool from it is how a benchmark turns into an OOM kill: each worker in
the throughput path loads scikit-learn and the Tier 1 artifact, so 16 workers
under a 3.6 GiB limit is not a slow run, it is a dead one.

Everything here degrades to a sane default rather than raising: a missing or
unreadable cgroup file simply means "no limit known".
"""

from __future__ import annotations

import os
from pathlib import Path

#: Steady-state RSS of one audit worker (interpreter + numpy/scipy +
#: scikit-learn + the Tier 1 artifact). Measured at 129 MiB in the shipped
#: image auditing 2,000 held-out calls; budgeted at 256 MiB so that an
#: unusually long call or a fatter model still cannot tip the pool into an OOM
#: kill. Used only to cap the pool, never to allocate.
WORKER_RSS_MB = 256

_CGROUP_V2_CPU = Path("/sys/fs/cgroup/cpu.max")
_CGROUP_V2_MEM = Path("/sys/fs/cgroup/memory.max")
_CGROUP_V1_QUOTA = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
_CGROUP_V1_PERIOD = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
_CGROUP_V1_MEM = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")

# Above this a "limit" is really "unlimited" (cgroup v1 writes a huge number).
_UNLIMITED_BYTES = 1 << 50


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def cgroup_cpu_quota() -> float | None:
    """CPU quota in cores, or None if unlimited/unknown."""
    try:
        raw = _CGROUP_V2_CPU.read_text().split()
    except OSError:
        raw = []
    if len(raw) == 2 and raw[0] != "max":
        try:
            quota, period = int(raw[0]), int(raw[1])
            if quota > 0 and period > 0:
                return quota / period
        except ValueError:
            pass
    quota = _read_int(_CGROUP_V1_QUOTA)
    period = _read_int(_CGROUP_V1_PERIOD)
    if quota and quota > 0 and period and period > 0:
        return quota / period
    return None


def memory_limit_bytes() -> int | None:
    """Memory limit in bytes, or None if unlimited/unknown."""
    for path in (_CGROUP_V2_MEM, _CGROUP_V1_MEM):
        try:
            raw = path.read_text().strip()
        except OSError:
            continue
        if raw == "max":
            return None
        try:
            value = int(raw)
        except ValueError:
            continue
        if 0 < value < _UNLIMITED_BYTES:
            return value
    return None


def available_cpus() -> int:
    """Logical CPUs this process may actually use."""
    try:
        affinity = len(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        affinity = os.cpu_count() or 1
    quota = cgroup_cpu_quota()
    if quota is not None:
        affinity = min(affinity, max(1, int(quota)))
    return max(1, affinity)


def resolve_process_count(
    requested: int = 0,
    *,
    per_worker_mb: int = WORKER_RSS_MB,
    reserve_mb: int = 384,
    hard_cap: int = 12,
) -> int:
    """How many worker processes to start.

    ``requested`` wins when positive and is still capped by memory, because an
    explicit ``--processes 32`` under a 3 GiB limit is a mistake, not a wish.
    Otherwise: one per available CPU, minus one for the parent, bounded by
    ``(memory_limit - reserve) / per_worker_mb`` and by ``hard_cap`` (past a
    dozen processes a single SQLite writer and the shard fan-in dominate).
    """
    cpus = available_cpus()
    by_cpu = requested if requested > 0 else max(1, cpus - 1)
    nproc = min(by_cpu, hard_cap)

    limit = memory_limit_bytes()
    if limit is not None:
        budget_mb = max(0, limit // (1024 * 1024) - reserve_mb)
        by_mem = max(1, budget_mb // per_worker_mb)
        nproc = min(nproc, int(by_mem))
    return max(1, int(nproc))


def describe() -> dict[str, object]:
    """Everything the benchmark report should print beside its numbers."""
    limit = memory_limit_bytes()
    return {
        "host_cpu_count": os.cpu_count(),
        "available_cpus": available_cpus(),
        "cgroup_cpu_quota": cgroup_cpu_quota(),
        "memory_limit_mb": None if limit is None else round(limit / 1048576, 1),
        "resolved_processes": resolve_process_count(),
    }

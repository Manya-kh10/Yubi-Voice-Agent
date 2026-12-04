"""The pool sizer must obey the container, not the host.

These tests point the module's cgroup paths at temporary files, so they
exercise the real parsing on any platform.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from auditor import limits


@pytest.fixture
def cgroup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Redirect the cgroup v2 files at temp paths and return a writer."""

    cpu = tmp_path / "cpu.max"
    mem = tmp_path / "memory.max"
    monkeypatch.setattr(limits, "_CGROUP_V2_CPU", cpu)
    monkeypatch.setattr(limits, "_CGROUP_V2_MEM", mem)
    monkeypatch.setattr(limits, "_CGROUP_V1_QUOTA", tmp_path / "absent-quota")
    monkeypatch.setattr(limits, "_CGROUP_V1_PERIOD", tmp_path / "absent-period")
    monkeypatch.setattr(limits, "_CGROUP_V1_MEM", tmp_path / "absent-mem")

    def write(cpu_text: str | None = None, mem_text: str | None = None) -> None:
        if cpu_text is not None:
            cpu.write_text(cpu_text)
        if mem_text is not None:
            mem.write_text(mem_text)

    return write


def test_no_cgroup_files_means_no_limit(cgroup) -> None:
    assert limits.cgroup_cpu_quota() is None
    assert limits.memory_limit_bytes() is None


def test_cpu_quota_is_read_as_cores(cgroup) -> None:
    cgroup(cpu_text="200000 100000\n")
    assert limits.cgroup_cpu_quota() == pytest.approx(2.0)
    assert limits.available_cpus() <= 2


def test_unlimited_cpu_quota(cgroup) -> None:
    cgroup(cpu_text="max 100000\n")
    assert limits.cgroup_cpu_quota() is None


def test_memory_limit_is_read(cgroup) -> None:
    cgroup(mem_text=str(3 * 1024**3))
    assert limits.memory_limit_bytes() == 3 * 1024**3


def test_memory_max_means_unlimited(cgroup) -> None:
    cgroup(mem_text="max\n")
    assert limits.memory_limit_bytes() is None


def test_absurd_v1_limit_is_treated_as_unlimited(cgroup) -> None:
    cgroup(mem_text=str(1 << 62))
    assert limits.memory_limit_bytes() is None


def test_memory_caps_the_pool_below_the_cpu_count(cgroup) -> None:
    """The failure this exists for: 16 CPUs, 3.6 GiB, 16 workers, OOM kill."""
    cgroup(cpu_text="max 100000\n", mem_text=str(int(3.66 * 1024**3)))
    n = limits.resolve_process_count(per_worker_mb=320, reserve_mb=384)
    assert 1 <= n <= 10
    assert n * 320 + 384 <= 3.66 * 1024


def test_an_explicit_request_is_still_capped_by_memory(cgroup) -> None:
    cgroup(mem_text=str(1024**3))  # 1 GiB
    assert limits.resolve_process_count(32, per_worker_mb=320, reserve_mb=384) <= 2


def test_pool_is_never_zero(cgroup) -> None:
    cgroup(mem_text=str(64 * 1024**2))  # less than one worker
    assert limits.resolve_process_count(8) == 1


def test_hard_cap_applies_without_limits(cgroup) -> None:
    assert limits.resolve_process_count(1000, hard_cap=12) == 12


def test_describe_is_json_safe(cgroup) -> None:
    import json

    json.dumps(limits.describe())

"""Statistics with intervals. No point estimate is reported without one.

Everything here is deterministic and dependency-light: Wilson intervals for
rates, Clopper-Pearson for the conservative one-sided bounds used by the review
sampler, expected calibration error for Tier 1, and exact-rank percentiles for
latency (no interpolation, so a reported p99 is a value we actually observed).
"""

from __future__ import annotations

import math
import platform
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Proportion intervals
# ---------------------------------------------------------------------------
def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (95% by default)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided upper confidence limit for a binomial proportion."""
    if n == 0:
        return 1.0
    if k >= n:
        return 1.0
    from scipy.stats import beta

    return float(beta.ppf(1.0 - alpha, k + 1, n - k))


def clopper_pearson_lower(k: int, n: int, alpha: float = 0.05) -> float:
    if n == 0:
        return 0.0
    if k <= 0:
        return 0.0
    from scipy.stats import beta

    return float(beta.ppf(alpha, k, n - k + 1))


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
@dataclass
class RuleScore:
    rule_id: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    support: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else float("nan")

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        if not (p == p) or not (r == r) or (p + r) == 0:
            return float("nan")
        return 2 * p * r / (p + r)

    def as_dict(self) -> dict[str, Any]:
        p_lo, p_hi = wilson_interval(self.tp, self.tp + self.fp)
        r_lo, r_hi = wilson_interval(self.tp, self.tp + self.fn)
        return {
            "rule_id": self.rule_id,
            "support": self.support,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": _round(self.precision),
            "precision_ci95": [round(p_lo, 4), round(p_hi, 4)],
            "recall": _round(self.recall),
            "recall_ci95": [round(r_lo, 4), round(r_hi, 4)],
            "f1": _round(self.f1),
        }


def score_rules(
    pairs: Iterable[tuple[set[str], set[str]]], rule_ids: Sequence[str]
) -> dict[str, RuleScore]:
    """Per-rule confusion from (expected, predicted) label-set pairs."""
    scores = {r: RuleScore(rule_id=r) for r in rule_ids}
    for expected, predicted in pairs:
        for r in expected:
            if r in scores:
                scores[r].support += 1
        for r in expected & predicted:
            if r in scores:
                scores[r].tp += 1
        for r in predicted - expected:
            if r in scores:
                scores[r].fp += 1
        for r in expected - predicted:
            if r in scores:
                scores[r].fn += 1
    return scores


def micro_average(scores: Mapping[str, RuleScore]) -> dict[str, Any]:
    tp = sum(s.tp for s in scores.values())
    fp = sum(s.fp for s in scores.values())
    fn = sum(s.fn for s in scores.values())
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec == prec and rec == rec and prec + rec) else float("nan")
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": _round(prec),
        "precision_ci95": [round(x, 4) for x in wilson_interval(tp, tp + fp)],
        "recall": _round(rec),
        "recall_ci95": [round(x, 4) for x in wilson_interval(tp, tp + fn)],
        "f1": _round(f1),
    }


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def expected_calibration_error(
    probs: Sequence[float], labels: Sequence[int], bins: int = 10
) -> tuple[float, list[dict[str, Any]]]:
    """Equal-width-bin ECE plus the reliability table behind it."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0:
        return (float("nan"), [])
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, bins - 1)
    ece = 0.0
    table: list[dict[str, Any]] = []
    for b in range(bins):
        mask = idx == b
        n = int(mask.sum())
        if n == 0:
            table.append({"bin": b, "lo": round(float(edges[b]), 3), "hi": round(float(edges[b + 1]), 3), "n": 0})
            continue
        conf = float(p[mask].mean())
        acc = float(y[mask].mean())
        ece += (n / p.size) * abs(conf - acc)
        table.append(
            {
                "bin": b,
                "lo": round(float(edges[b]), 3),
                "hi": round(float(edges[b + 1]), 3),
                "n": n,
                "mean_predicted": round(conf, 4),
                "observed_rate": round(acc, 4),
            }
        )
    return (round(ece, 5), table)


def average_precision(probs: Sequence[float], labels: Sequence[int]) -> float:
    y = np.asarray(labels, dtype=np.int8)
    if y.sum() == 0 or y.sum() == y.size:
        return float("nan")
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, np.asarray(probs, dtype=np.float64)))


# ---------------------------------------------------------------------------
# Latency / throughput
# ---------------------------------------------------------------------------
def percentiles(samples: Sequence[float], qs: Sequence[float] = (50, 95, 99)) -> dict[str, float]:
    """Nearest-rank percentiles: every reported value is an observed value."""
    if not samples:
        return {f"p{int(q)}": float("nan") for q in qs}
    ordered = sorted(samples)
    out: dict[str, float] = {}
    for q in qs:
        rank = max(0, min(len(ordered) - 1, int(math.ceil(q / 100.0 * len(ordered))) - 1))
        out[f"p{int(q)}"] = round(ordered[rank], 4)
    out["mean"] = round(sum(ordered) / len(ordered), 4)
    out["max"] = round(ordered[-1], 4)
    out["n"] = len(ordered)
    return out


@dataclass
class Environment:
    """Printed alongside every benchmark: numbers without a machine are noise."""

    python: str = field(default_factory=lambda: sys.version.split()[0])
    platform_name: str = field(default_factory=platform.platform)
    processor: str = field(default_factory=lambda: platform.processor() or "unknown")
    cpu_count: int = 0
    seed: int = 0
    workers: int = 0
    processes: int = 0

    def as_dict(self) -> dict[str, Any]:
        import os

        return {
            "python": self.python,
            "platform": self.platform_name,
            "processor": self.processor,
            "cpu_count": self.cpu_count or (os.cpu_count() or 0),
            "seed": self.seed,
            "workers": self.workers,
            "processes": self.processes,
        }


def peak_memory_mb() -> float:
    """Peak RSS in MiB. Falls back to the current process size where unavailable."""
    try:
        import resource  # POSIX

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:  # pragma: no cover - Windows
        try:
            import ctypes
            import ctypes.wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.wintypes.DWORD),
                    ("PageFaultCount", ctypes.wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PMC()
            counters.cb = ctypes.sizeof(_PMC)
            for dll, fn in (
                (ctypes.windll.psapi, "GetProcessMemoryInfo"),
                (ctypes.windll.kernel32, "K32GetProcessMemoryInfo"),
            ):
                func = getattr(dll, fn, None)
                if func is None:
                    continue
                func.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(_PMC), ctypes.wintypes.DWORD]
                func.restype = ctypes.wintypes.BOOL
                handle = ctypes.windll.kernel32.GetCurrentProcess()
                if func(handle, ctypes.byref(counters), counters.cb):
                    return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
            return float("nan")
        except Exception:
            return float("nan")


def _round(x: float, nd: int = 4) -> float:
    return round(x, nd) if x == x else float("nan")

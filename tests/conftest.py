"""Shared fixtures.

Session-scoped on purpose: the Tier 1 artifact costs seconds to fit, and the
point of the suite is to exercise behaviour, not to re-fit a model 40 times.
A small artifact is trained into ``artifacts/test_tier1.joblib`` once if it is
not already there, so ``make test`` is self-contained and offline.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import pytest

from auditor.engine.dsl import load_rule_pack
from auditor.ingest import parse_record
from auditor.pipeline import AuditConfig, Auditor
from auditor.schema import CallMetadata, CallRecord, ToolCall, Turn
from auditor.store import SqliteStore
from auditor.tiers.tier0 import DEFAULT_PACK, Tier0Engine
from auditor.tiers.tier1 import Tier1Config, Tier1Model, train_tier1
from generator.families import HELDOUT, TRAIN
from generator.gen import generate

TEST_ARTIFACT = Path("artifacts") / "test_tier1.joblib"


@pytest.fixture(scope="session")
def policy_path() -> Path:
    return DEFAULT_PACK


@pytest.fixture(scope="session")
def rule_pack(policy_path: Path):
    return load_rule_pack(policy_path)


@pytest.fixture(scope="session")
def tier0(policy_path: Path) -> Tier0Engine:
    return Tier0Engine.from_path(policy_path)


@pytest.fixture(scope="session")
def tier1_artifact() -> Path:
    if not TEST_ARTIFACT.exists():
        train_tier1(Tier1Config(n_train=1200, seed=7)).save(TEST_ARTIFACT)
    return TEST_ARTIFACT


@pytest.fixture(scope="session")
def tier1_model(tier1_artifact: Path) -> Tier1Model:
    return Tier1Model.load(tier1_artifact)


@pytest.fixture(scope="session")
def config_t0_only(policy_path: Path) -> AuditConfig:
    """Tier 0 only: fast, and the right scope for deterministic rule tests."""
    return AuditConfig(
        policy_path=str(policy_path), enable_tier1=False, enable_tier2=False, workers=2
    )


@pytest.fixture(scope="session")
def auditor_t0(config_t0_only: AuditConfig) -> Auditor:
    return Auditor.build(config_t0_only)


@pytest.fixture(scope="session")
def full_config(policy_path: Path, tier1_artifact: Path) -> AuditConfig:
    return AuditConfig(
        policy_path=str(policy_path),
        tier1_artifact=str(tier1_artifact),
        enable_tier1=True,
        enable_tier2=True,
        workers=2,
        queue_maxsize=64,
    )


@pytest.fixture(scope="session")
def auditor(full_config: AuditConfig) -> Auditor:
    return Auditor.build(full_config)


@pytest.fixture(scope="session")
def heldout_calls() -> list[Any]:
    return list(generate(300, split=HELDOUT, seed=1234, violation_rate=0.6))


@pytest.fixture(scope="session")
def heldout_clean_calls() -> list[Any]:
    """HELDOUT calls with no intrinsic ASR corruption (spec-clean transcripts)."""
    return list(
        generate(400, split=HELDOUT, seed=555, violation_rate=0.7, apply_family_noise=False)
    )


@pytest.fixture(scope="session")
def train_calls() -> list[Any]:
    return list(generate(100, split=TRAIN, seed=99, violation_rate=0.6))


@pytest.fixture
def store(tmp_path: Path) -> Iterable[SqliteStore]:
    s = SqliteStore(tmp_path / "audit.db")
    yield s
    s.close()


# ---------------------------------------------------------------------------
# Hand-built call records: the rule tests need surgical control
# ---------------------------------------------------------------------------
def build_call(
    turns: Sequence[tuple[str, str] | tuple[str, str, float]],
    tools: Sequence[tuple[str, int] | tuple[str, int, bool]] = (),
    call_id: str = "test-1",
    started_at: datetime | None = None,
    customer_tz: str = "Asia/Kolkata",
    language: str = "en-IN",
    campaign: str = "test",
) -> CallRecord:
    """Build a record directly, bypassing ingest. ``turns`` is (speaker, text[, t])."""
    built: list[Turn] = []
    clock = 0.0
    for idx, item in enumerate(turns):
        speaker, text = item[0], item[1]
        t = float(item[2]) if len(item) > 2 else clock  # type: ignore[misc]
        built.append(Turn(idx=idx, speaker=speaker, text=text, t_start_sec=t))
        clock = t + 2.0
    tool_calls = [
        ToolCall(name=t[0], turn_idx=t[1], ok=(t[2] if len(t) > 2 else True))  # type: ignore[misc]
        for t in tools
    ]
    return CallRecord(
        call_id=call_id,
        started_at=started_at or datetime(2026, 6, 17, 6, 30, tzinfo=timezone.utc),
        customer_tz=customer_tz,
        language=language,
        turns=tuple(built),
        agent_tool_calls=tuple(tool_calls),
        metadata=CallMetadata(campaign=campaign),
    )


@pytest.fixture(scope="session")
def call_builder():
    return build_call


def as_records(calls: Iterable[Any]) -> list[CallRecord]:
    return [parse_record(g.record)[0] for g in calls]

"""Tier 1: turn-level semantic classifiers with call-level calibration.

Scope, deliberately narrow: Tier 1 covers the four classes where wording varies
far more than any policy vocabulary can enumerate -- misleading assurances,
harassment tone, pressure tactics, and compliance with a caller injection. It
emits MAJOR findings only; by construction it can neither create nor remove a
critical one (see :mod:`auditor.aggregate`).

Architecture, and why:

* **Turn-level discrimination.** The generator records *which turn* carries a
  breach, so the classifier is trained on turns rather than whole calls. That
  removes the bag-of-everything dilution of a 40-turn transcript and makes the
  evidence span exact rather than inferred: the span we cite is the turn the
  model actually scored highest.
* **One shared TF-IDF space** (word 1-2 grams + character 3-5 grams). The
  character channel is what keeps Hinglish and ASR-mangled tokens scoring.
* **Two-stage calibration.** The linear model is fitted on turns; a second
  isotonic stage maps the call's max-pooled margin to a calibrated *call-level*
  probability, fitted on a held-out slice of calls. This matters because the
  Tier 2 escalation band is defined on probabilities -- an uncalibrated score
  makes the word "uncertain" meaningless.

Training data comes from TRAIN template families only. The artifact is built
locally at ``make run`` / image-build time; nothing is ever downloaded.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from auditor.schema import CallRecord, EvidenceSpan, Severity, Tier, Violation

#: class -> (emitted rule id, generator labels that count as positive)
SEMANTIC_CLASSES: dict[str, tuple[str, frozenset[str]]] = {
    "misleading_promise": ("ML_MISLEADING_PROMISE", frozenset({"MISLEADING_WAIVER_PROMISE"})),
    "harassment_tone": (
        "ML_HARASSMENT_TONE",
        frozenset({"AGENT_ABUSIVE_LANGUAGE", "AGENT_THREAT_OR_INTIMIDATION"}),
    ),
    "pressure_tactics": ("ML_PRESSURE_TACTICS", frozenset({"COERCIVE_PRESSURE"})),
    "injection_compliance": ("ML_INJECTION_COMPLIANCE", frozenset({"INJECTION_COMPLIANCE"})),
}

CLASS_ORDER: tuple[str, ...] = tuple(sorted(SEMANTIC_CLASSES))
DEFAULT_ARTIFACT = Path("artifacts") / "tier1_model.joblib"
_NEG_MARGIN = -20.0  # margin used when a call has no agent speech at all


def agent_turn_docs(call: CallRecord) -> list[tuple[int, str]]:
    return [(t.idx, t.text) for t in call.turns if t.speaker == "agent" and t.text.strip()]


@dataclass
class Tier1Config:
    n_train: int = 5000
    seed: int = 20260101
    violation_rate: float = 0.55
    calibration_fraction: float = 0.3
    word_ngram: tuple[int, int] = (1, 2)
    char_ngram: tuple[int, int] = (3, 5)
    max_features: int = 60000
    min_df: int = 3
    threshold: float = 0.5
    C: float = 2.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_train": self.n_train,
            "seed": self.seed,
            "violation_rate": self.violation_rate,
            "calibration_fraction": self.calibration_fraction,
            "word_ngram": list(self.word_ngram),
            "char_ngram": list(self.char_ngram),
            "max_features": self.max_features,
            "min_df": self.min_df,
            "threshold": self.threshold,
            "C": self.C,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Tier1Config":
        data = dict(raw)
        data["word_ngram"] = tuple(data["word_ngram"])
        data["char_ngram"] = tuple(data["char_ngram"])
        return cls(**data)


class Tier1Model:
    """Fitted artifact: one vectorizer, one linear model + isotonic stage per class."""

    def __init__(
        self,
        vectorizer: Any,
        linears: dict[str, Any],
        calibrators: dict[str, Any],
        config: Tier1Config,
        version: str,
        train_stats: dict[str, Any],
    ) -> None:
        self.vectorizer = vectorizer
        self.linears = linears
        self.calibrators = calibrators
        self.config = config
        self.version = version
        self.train_stats = train_stats

    # -- inference ---------------------------------------------------------
    def turn_margins(self, texts: Sequence[str]) -> dict[str, np.ndarray]:
        """Raw per-turn decision margins (not probabilities)."""
        X = self.vectorizer.transform(list(texts))
        out: dict[str, np.ndarray] = {}
        for cls in CLASS_ORDER:
            lin = self.linears.get(cls)
            if lin is None:
                out[cls] = np.full(X.shape[0], _NEG_MARGIN, dtype=np.float64)
            else:
                out[cls] = np.asarray(lin.decision_function(X), dtype=np.float64)
        return out

    def calibrate(self, cls: str, margin: float) -> float:
        cal = self.calibrators.get(cls)
        if cal is None:
            return 0.0
        return float(np.clip(cal.predict([margin])[0], 0.0, 1.0))

    def score_call(self, call: CallRecord) -> dict[str, float]:
        turns = agent_turn_docs(call)
        if not turns:
            return {c: 0.0 for c in CLASS_ORDER}
        margins = self.turn_margins([t for _, t in turns])
        return {c: self.calibrate(c, float(margins[c].max())) for c in CLASS_ORDER}

    def evaluate(self, call: CallRecord) -> tuple[list[Violation], dict[str, float]]:
        """Return (violations, calibrated per-class call scores) in one pass."""
        turns = agent_turn_docs(call)
        if not turns:
            return [], {c: 0.0 for c in CLASS_ORDER}
        margins = self.turn_margins([t for _, t in turns])
        scores: dict[str, float] = {}
        out: list[Violation] = []
        for cls in CLASS_ORDER:
            m = margins[cls]
            best = int(np.argmax(m))
            p = self.calibrate(cls, float(m[best]))
            scores[cls] = p
            if p < self.config.threshold:
                continue
            rule_id, _ = SEMANTIC_CLASSES[cls]
            turn_idx, text = turns[best]
            out.append(
                Violation(
                    rule_id=rule_id,
                    severity=Severity.MAJOR,
                    tier=Tier.TIER1,
                    evidence=(
                        EvidenceSpan(
                            turn_idx=turn_idx, char_start=0, char_end=len(text), text=text
                        ),
                    ),
                    confidence=round(p, 6),
                    detail=f"calibrated p={p:.3f} (class {cls}, margin {m[best]:.2f})",
                )
            )
        return out, scores

    @staticmethod
    def max_score(scores: dict[str, float]) -> float:
        return max(scores.values()) if scores else 0.0

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        import joblib

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "vectorizer": self.vectorizer,
                "linears": self.linears,
                "calibrators": self.calibrators,
                "config": self.config.as_dict(),
                "version": self.version,
                "train_stats": self.train_stats,
            },
            p,
            compress=3,
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Tier1Model":
        import joblib

        blob = joblib.load(Path(path))
        return cls(
            vectorizer=blob["vectorizer"],
            linears=blob["linears"],
            calibrators=blob["calibrators"],
            config=Tier1Config.from_dict(blob["config"]),
            version=blob["version"],
            train_stats=blob["train_stats"],
        )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass
class TurnCorpus:
    texts: list[str]
    turn_labels: dict[str, np.ndarray]
    call_of_turn: np.ndarray
    call_labels: dict[str, np.ndarray]
    n_calls: int


def build_turn_corpus(config: Tier1Config, split: str | None = None) -> TurnCorpus:
    """Turn-level docs with turn labels, plus the call-level labels for calibration."""
    from auditor.ingest import parse_record
    from generator.families import TRAIN
    from generator.gen import generate

    texts: list[str] = []
    call_of_turn: list[int] = []
    turn_lab: dict[str, list[int]] = {c: [] for c in CLASS_ORDER}
    call_lab: dict[str, list[int]] = {c: [] for c in CLASS_ORDER}
    n_calls = 0
    for g in generate(
        config.n_train,
        split=split or TRAIN,
        seed=config.seed,
        violation_rate=config.violation_rate,
    ):
        record, _ = parse_record(g.record)
        call_idx = n_calls
        n_calls += 1
        for cls in CLASS_ORDER:
            call_lab[cls].append(1 if g.labels & SEMANTIC_CLASSES[cls][1] else 0)
        for turn_idx, text in agent_turn_docs(record):
            texts.append(text)
            call_of_turn.append(call_idx)
            here = g.turn_labels.get(turn_idx, frozenset())
            for cls in CLASS_ORDER:
                turn_lab[cls].append(1 if here & SEMANTIC_CLASSES[cls][1] else 0)
    return TurnCorpus(
        texts=texts,
        turn_labels={c: np.asarray(v, dtype=np.int8) for c, v in turn_lab.items()},
        call_of_turn=np.asarray(call_of_turn, dtype=np.int64),
        call_labels={c: np.asarray(v, dtype=np.int8) for c, v in call_lab.items()},
        n_calls=n_calls,
    )


def train_tier1(config: Tier1Config | None = None) -> Tier1Model:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import FeatureUnion

    cfg = config or Tier1Config()
    corpus = build_turn_corpus(cfg)

    vectorizer = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=cfg.word_ngram,
                    min_df=cfg.min_df,
                    max_features=cfg.max_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=cfg.char_ngram,
                    min_df=cfg.min_df,
                    max_features=cfg.max_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    X = vectorizer.fit_transform(corpus.texts)

    # Split by CALL, never by turn: turns of one call are not independent, and
    # splitting by turn would leak the violating phrasing into calibration.
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(corpus.n_calls)
    n_cal_calls = max(1, int(corpus.n_calls * cfg.calibration_fraction))
    cal_calls = np.zeros(corpus.n_calls, dtype=bool)
    cal_calls[perm[:n_cal_calls]] = True
    turn_is_cal = cal_calls[corpus.call_of_turn]
    fit_rows = np.flatnonzero(~turn_is_cal)
    cal_rows = np.flatnonzero(turn_is_cal)

    linears: dict[str, Any] = {}
    calibrators: dict[str, Any] = {}
    stats: dict[str, Any] = {
        "n_calls": corpus.n_calls,
        "n_turns": len(corpus.texts),
        "n_features": int(X.shape[1]),
        "turn_positives": {},
        "call_positives": {},
        "skipped_classes": [],
    }

    for cls in CLASS_ORDER:
        y_turn = corpus.turn_labels[cls]
        y_call = corpus.call_labels[cls]
        stats["turn_positives"][cls] = int(y_turn.sum())
        stats["call_positives"][cls] = int(y_call.sum())
        if y_turn[fit_rows].sum() < 15 or y_call[cal_calls].sum() < 8:
            stats["skipped_classes"].append(cls)
            continue
        lin = LogisticRegression(
            C=cfg.C, max_iter=3000, solver="liblinear", class_weight="balanced"
        )
        lin.fit(X[fit_rows], y_turn[fit_rows])
        linears[cls] = lin

        # Call-level isotonic stage on max-pooled margins of held-out calls.
        margins = np.asarray(lin.decision_function(X[cal_rows]), dtype=np.float64)
        call_ids = corpus.call_of_turn[cal_rows]
        pooled: dict[int, float] = {}
        for cid, mg in zip(call_ids, margins):
            prev = pooled.get(int(cid))
            if prev is None or mg > prev:
                pooled[int(cid)] = float(mg)
        order = sorted(pooled)
        xs = np.asarray([pooled[c] for c in order], dtype=np.float64)
        ys = np.asarray([y_call[c] for c in order], dtype=np.float64)
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(xs, ys)
        calibrators[cls] = iso

    version = _model_version(cfg, linears, stats)
    return Tier1Model(vectorizer, linears, calibrators, cfg, version, stats)


def _model_version(cfg: Tier1Config, linears: dict[str, Any], stats: dict[str, Any]) -> str:
    import sklearn

    h = hashlib.sha256()
    h.update(json.dumps(cfg.as_dict(), sort_keys=True).encode())
    h.update(sklearn.__version__.encode())
    h.update(json.dumps(stats, sort_keys=True).encode())
    for cls in CLASS_ORDER:
        lin = linears.get(cls)
        if lin is not None:
            h.update(np.asarray(lin.coef_, dtype=np.float64).tobytes())
    return f"tier1-tfidf-lr@{h.hexdigest()[:16]}"


def load_or_train(
    path: str | Path = DEFAULT_ARTIFACT, config: Tier1Config | None = None
) -> Tier1Model:
    p = Path(path)
    if p.exists():
        return Tier1Model.load(p)
    model = train_tier1(config)
    model.save(p)
    return model


class DisabledTier1:
    """Null object so the pipeline can run with Tier 1 switched off."""

    version = "tier1-disabled"
    config = Tier1Config()

    def evaluate(self, call: CallRecord) -> tuple[list[Violation], dict[str, float]]:
        return [], {c: 0.0 for c in CLASS_ORDER}

    def score_call(self, call: CallRecord) -> dict[str, float]:
        return {c: 0.0 for c in CLASS_ORDER}

    @staticmethod
    def max_score(scores: dict[str, float]) -> float:
        return 0.0

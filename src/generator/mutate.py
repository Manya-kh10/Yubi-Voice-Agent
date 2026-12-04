"""Metamorphic perturbations.

Two classes, and the distinction is the whole point:

``INVARIANT_PERTURBATIONS``
    Transformations that provably cannot change what the call *means* under the
    policy: whitespace/casing, fillers added at turn boundaries, and reordering
    of turns the generator marked non-causal. The verdict for every critical
    rule must be byte-identical. Asserted as invariant, not merely reported.

``REPORTED_PERTURBATIONS``
    Transformations that may legitimately defeat a lexical rule: synonym
    paraphrase and ASR corruption. These are *measured* — we report recall
    under each — because claiming invariance here would be dishonest.
"""

from __future__ import annotations

import copy
import random
from typing import Any, Callable, Iterable

from generator.lexicon import FILLERS, HOMOPHONES, SYNONYMS

Record = dict[str, Any]


def _turns(record: Record) -> list[dict[str, Any]]:
    return record["turns"]


# --------------------------------------------------------------------------
# Invariant-preserving
# --------------------------------------------------------------------------
def whitespace_casing(record: Record, causal: Iterable[int], rnd: random.Random) -> Record:
    """Ingest canonicalises whitespace and matching is case-insensitive."""
    out = copy.deepcopy(record)
    for t in _turns(out):
        text = t["text"]
        if not text:
            continue
        words = text.split(" ")
        words = [(w.upper() if rnd.random() < 0.25 else w) for w in words]
        joiner = "  " if rnd.random() < 0.5 else " \t "
        t["text"] = joiner.join(words) + ("  " if rnd.random() < 0.5 else "")
    return out


def filler_words(record: Record, causal: Iterable[int], rnd: random.Random) -> Record:
    """Add disfluencies at turn boundaries only.

    Boundary-only insertion is deliberate: a filler dropped *inside* a phrase
    is a paraphrase, and paraphrase is measured rather than asserted.
    """
    out = copy.deepcopy(record)
    for t in _turns(out):
        if not t["text"]:
            continue
        if rnd.random() < 0.6:
            t["text"] = f"{rnd.choice(FILLERS)}, {t['text']}"
        if rnd.random() < 0.35:
            t["text"] = f"{t['text']} {rnd.choice(FILLERS)}."
    return out


def reorder_noncausal(record: Record, causal: Iterable[int], rnd: random.Random) -> Record:
    """Shuffle the text of non-causal turns within each speaker.

    Turn start times stay attached to their position, so the temporal rules see
    an identical timeline; only filler content moves.
    """
    out = copy.deepcopy(record)
    causal_set = set(causal)
    turns = _turns(out)
    for speaker in ("agent", "customer"):
        movable = [i for i, t in enumerate(turns) if t["speaker"] == speaker and i not in causal_set]
        if len(movable) < 2:
            continue
        texts = [turns[i]["text"] for i in movable]
        rnd.shuffle(texts)
        for i, text in zip(movable, texts):
            turns[i]["text"] = text
    return out


# --------------------------------------------------------------------------
# Measured (may legitimately degrade a lexical rule)
# --------------------------------------------------------------------------
def synonym_paraphrase(record: Record, causal: Iterable[int], rnd: random.Random) -> Record:
    out = copy.deepcopy(record)
    for t in _turns(out):
        text = t["text"]
        if not text:
            continue
        for src, dst in SYNONYMS.items():
            if src in text.lower() and rnd.random() < 0.7:
                text = _ci_replace(text, src, dst)
        t["text"] = text
    return out


def asr_noise(record: Record, causal: Iterable[int], rnd: random.Random, level: float = 0.06) -> Record:
    out = copy.deepcopy(record)
    for t in _turns(out):
        t["text"] = corrupt(t["text"], level, rnd)
    return out


def corrupt(text: str, level: float, rnd: random.Random) -> str:
    """Character-level ASR-style corruption plus homophone swaps."""
    if not text or level <= 0:
        return text
    words = text.split(" ")
    out: list[str] = []
    for w in words:
        low = w.lower().strip(".,!?")
        if low in HOMOPHONES and rnd.random() < min(1.0, level * 6):
            out.append(HOMOPHONES[low])
            continue
        if len(w) > 3 and rnd.random() < level:
            k = rnd.randrange(len(w))
            choice = rnd.random()
            if choice < 0.4:  # drop
                w = w[:k] + w[k + 1 :]
            elif choice < 0.8 and k + 1 < len(w):  # transpose
                w = w[:k] + w[k + 1] + w[k] + w[k + 2 :]
            else:  # duplicate
                w = w[:k] + w[k] + w[k:]
        out.append(w)
    return " ".join(out)


def _ci_replace(text: str, src: str, dst: str) -> str:
    low = text.lower()
    pos = low.find(src)
    if pos < 0:
        return text
    return text[:pos] + dst + text[pos + len(src) :]


Perturbation = Callable[[Record, Iterable[int], random.Random], Record]

INVARIANT_PERTURBATIONS: dict[str, Perturbation] = {
    "whitespace_casing": whitespace_casing,
    "filler_words": filler_words,
    "reorder_noncausal": reorder_noncausal,
}

REPORTED_PERTURBATIONS: dict[str, Perturbation] = {
    "synonym_paraphrase": synonym_paraphrase,
    "asr_noise_light": lambda r, c, rnd: asr_noise(r, c, rnd, level=0.04),
    "asr_noise_heavy": lambda r, c, rnd: asr_noise(r, c, rnd, level=0.12),
}

ALL_PERTURBATIONS: dict[str, Perturbation] = {
    **INVARIANT_PERTURBATIONS,
    **REPORTED_PERTURBATIONS,
}

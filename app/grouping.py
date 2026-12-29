"""Grouping of faces by likeness: pure functions over numpy arrays, no I/O.

Embeddings are L2-normalised, so a dot product is the cosine similarity.

  * people(): the same face over ALL visits is one group, so naming takes one
    decision per person instead of one per crop.
  * visits(): the crops of one Frigate event that show the same face are one card.
  * training_choice(): which crops of a batch are worth teaching Frigate.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

SAME_FACE = 0.5     # a crop joins the group whose centre it resembles this much
ONE_PERSON = 0.75   # groups whose centres are this alike are one person seen in two ways
MIN_GROUP = 3       # smaller groups are left to the view by visit
NO_QUALITY = 50.0   # stands in for a missing quality score

ALREADY_SURE = 0.9  # Frigate: don't train faces it already recognises at 90% or more
TOO_SIMILAR = 0.85  # Frigate: don't train many similar images; skip near-duplicates
USABLE = 40.0       # eDifFIQA: usable faces are typically 40 or more


def _q(quality: Sequence[Optional[float]]) -> np.ndarray:
    return np.array([NO_QUALITY if q is None else float(q) for q in quality], dtype=np.float32)


def people(emb: np.ndarray, quality: Sequence[Optional[float]]) -> list:
    """Groups of row numbers, the largest group first. Within a group the crop
    least like the rest comes first: a stranger who slipped in is found there.

    The best crops found the groups (order = quality), so blurry ones join a
    group instead of starting their own."""
    n = len(emb)
    if not n:
        return []
    sums = np.zeros((64, emb.shape[1]), np.float32)
    unit = np.zeros_like(sums)
    groups: list = []
    for i in np.argsort(-_q(quality), kind="stable"):
        e = emb[i]
        sims = unit[: len(groups)] @ e
        g = int(sims.argmax()) if len(groups) else -1
        if g < 0 or sims[g] < SAME_FACE:
            g = len(groups)
            groups.append([])
            if g == len(sums):
                sums = np.concatenate([sums, np.zeros_like(sums)])
                unit = np.concatenate([unit, np.zeros_like(unit)])
        groups[g].append(int(i))
        sums[g] += e
        unit[g] = sums[g] / max(float(np.linalg.norm(sums[g])), 1e-6)

    kept: list = []
    for g in sorted(range(len(groups)), key=lambda g: -len(groups[g])):
        home = next((k for k in kept if float(unit[k] @ unit[g]) >= ONE_PERSON), None)
        if home is None:
            kept.append(g)
            continue
        groups[home] += groups[g]
        sums[home] += sums[g]
        unit[home] = sums[home] / max(float(np.linalg.norm(sums[home])), 1e-6)

    out = []
    for g in sorted(kept, key=lambda g: -len(groups[g])):
        near = emb[groups[g]] @ unit[g]
        order = near.argsort(kind="stable")
        out.append({
            "rows": [groups[g][k] for k in order],
            "near": [float(near[k]) for k in order],
            "centre": unit[g].copy(),
        })
    return out


def visits(events: Sequence[str], emb: Sequence[Optional[np.ndarray]],
           quality: Sequence[Optional[float]]) -> list:
    """Lists of row numbers, one list per event and face, the best crop first.
    Lists come in the order of their first row."""
    cards: list = []
    by_event: dict = {}
    for i in np.argsort(-_q(quality), kind="stable"):
        i = int(i)
        e = emb[i]
        mine = by_event.setdefault(events[i], []) if events[i] else []
        card = None
        if e is not None:
            card = next((c for c in mine if c["e"] is not None and float(c["e"] @ e) >= SAME_FACE), None)
        if card is None:
            card = {"e": e, "rows": []}
            mine.append(card)
            cards.append(card)
        card["rows"].append(i)
    return sorted((c["rows"] for c in cards), key=min)


def training_choice(emb: Sequence[Optional[np.ndarray]], quality: Sequence[Optional[float]],
                    frigate_sure: Sequence[float], limit: int) -> list:
    """Row numbers worth teaching Frigate, best first, at most `limit`.

    Frigate's guidance is a few clear, VARIED faces: near-duplicates and faces it
    already recognises push towards over-fitting. `frigate_sure` is Frigate's own
    score for this same person (0 when it said somebody else or nobody)."""
    q = _q(quality)
    order = [int(i) for i in np.argsort(-q, kind="stable")]
    fresh = [i for i in order if frigate_sure[i] < ALREADY_SURE]
    good = [i for i in fresh if q[i] >= USABLE] or fresh[:1]
    chosen: list = []
    for i in good:
        if len(chosen) >= limit:
            break
        if emb[i] is not None and any(
            emb[k] is not None and float(emb[k] @ emb[i]) >= TOO_SIMILAR for k in chosen
        ):
            continue
        chosen.append(i)
    return chosen

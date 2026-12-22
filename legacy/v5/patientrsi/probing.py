"""Minimal-pair probing (GOAL §3.1): which families and bank items a round trains on. Pure functions.

Round r draws families with q_r(f) proportional to max(eps, fail_{r-1}(f)), where fail is the development share of
pairs the previous model does not order as the family predicts, and null pairs with the fixed share p0. GOAL G13: a pair
the practice does not change at all (PS = 0.5) counts as a failure too (``rsi.fail_ties``); as first written only
PS < 0.5 counted, which gave the families a patient ignores entirely the floor weight eps. Items come from the
pre-written training bank; within a round each family's items are used without replacement until exhausted, then
reshuffled; across rounds items are reused (every round samples new replies).
"""

import random
from collections import Counter
from typing import Any

from ocd_bench.spec import FAMILIES, NULL


def fail_rates(records: list[dict[str, Any]], ties: bool = False) -> dict[str, float]:
    """Per family: the share of pairs with PS < 0.5, or with ``ties`` PS <= 0.5."""
    out = {}
    for f in FAMILIES:
        values = [r["ps"] <= 0.5 if ties else r["ps"] < 0.5 for r in records if r["family"] == f]
        if values:
            out[f] = sum(values) / len(values)
    return out


def family_weights(fail: dict[str, float], eps: float) -> dict[str, float]:
    raw = {f: max(eps, fail.get(f, 0.0)) for f in FAMILIES}
    total = sum(raw.values())
    return {f: v / total for f, v in raw.items()}


def draw(bank: list[dict[str, Any]], weights: dict[str, float], n: int, null_share: float, seed: int) -> list[str]:
    """Item ids of one round: round(n * null_share) null pairs, the rest spread over families by ``weights``."""
    rng = random.Random(seed)
    pools: dict[str, list[str]] = {f: [] for f in (*FAMILIES, NULL)}
    for item in bank:
        pools[item["family"]].append(item["item_id"])
    n_null = round(n * null_share)
    families = rng.choices(list(FAMILIES), weights=[weights[f] for f in FAMILIES], k=n - n_null)
    counts = Counter(families)
    counts[NULL] = n_null
    chosen = []
    for fam in (*FAMILIES, NULL):
        chosen += take(pools[fam], counts.get(fam, 0), rng)
    rng.shuffle(chosen)
    return chosen


def take(pool: list[str], count: int, rng: random.Random) -> list[str]:
    if count and not pool:
        raise ValueError("the bank has no items for a family that was drawn")
    out: list[str] = []
    while len(out) < count:
        batch = list(pool)
        rng.shuffle(batch)
        out += batch[: count - len(out)]
    return out

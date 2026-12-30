"""The two rewards of GOAL section 3. Pure functions, no models."""

from statistics import mean, stdev

from ocd_bench.readings import valid
from ocd_bench.spec import NULL, direction

from .protocol import K

# Adjacent levels of the target score are at least 1/2 apart. With this weight, a reply that meets the target never
# falls below the mean of a group in which some reply misses it, whatever the identity scores are.
EPSILON = 1 / (2 * K - 1)
TIED = 0.5  # weight of groups whose replies all react alike, where only identity separates them


def target(item, side, m):
    """t(y|a): the behavior m of one reply, scored by what the clinician's line calls for."""
    family = item["base_family"]
    behavior = {"R1": min(m / 2, 1), "R6": (m + 1) / 2}.get(family, m)
    good = item["pole"] == "good" if item["family"] == NULL else side == "a"
    return behavior if good == (direction(family) > 0) else 1.0 - behavior


def reaction(items, records, replies, check=True):
    """r_react = f * t for the 2K replies of every contrast, line a first. ``check=False`` sets f = 1 for the ablation,
    which still rejects empty and truncated replies."""
    out = []
    for item, r in zip(items, records, strict=True):
        behavior = [("a", m) for m in r["m_a"]] + [("b", m) for m in r["m_b"]]
        fits = r["faithful"] if check else [valid(replies[i]) for i in r["replies_a"] + r["replies_b"]]
        out += [target(item, side, m) * ok for (side, m), ok in zip(behavior, fits, strict=True)]
    return out


def identity(reactions, posteriors):
    """r_id = r_react * (1 + eps * s) / (1 + eps)."""
    return [r * (1 + EPSILON * s) / (1 + EPSILON) for r, s in zip(reactions, posteriors, strict=True)]


def advantages(rewards, reactions):
    """Normalized within each line, as in the trainer, then halved where the reactions tie."""
    out = []
    for i in range(0, len(rewards), K):
        r = rewards[i : i + K]
        weight = TIED if len(set(reactions[i : i + K])) == 1 else 1.0
        out += [weight * (x - mean(r)) / (stdev(r) + 1e-4) for x in r]
    return out

"""The reaction reward and the identity reward. Pure functions, no models."""

from ocd_bench.readings import faithful, metric, valid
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


def react(item, side, reply, answers, check=True):
    """r_react = f * t of one reply, from the judge's answers about it. ``check=False`` sets f = 1 for the ablation,
    which still rejects empty and truncated replies."""
    fits = valid(reply) and (not check or faithful(answers))
    return target(item, side, metric(item, answers)) * fits


def reaction(items, records):
    """r_react for the 2K replies of every contrast, line a first."""
    out = []
    for item, r in zip(items, records, strict=True):
        behavior = [("a", m) for m in r["m_a"]] + [("b", m) for m in r["m_b"]]
        out += [target(item, side, m) * ok for (side, m), ok in zip(behavior, r["faithful"], strict=True)]
    return out


def identity(reaction, posterior):
    """r_id = r_react * (1 + eps * s) / (1 + eps)."""
    return reaction * (1 + EPSILON * posterior) / (1 + EPSILON)


def reactions(rewards):
    """r_react from r_id. Its levels are 0, 1/2 and 1, and the identity part lowers them by at most 1/16."""
    return (2 * rewards).round() / 2

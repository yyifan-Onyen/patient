"""How many prompt groups give GRPO nothing to learn from? A group whose rewards are all equal has no gradient.

Names are "policy" in the 12-21 run or "run/policy", for example ``cross-8b/vanilla-20261207``.
"""

import argparse
from collections import Counter

from ocd_bench.store import read_json
from patientrsi.protocol import K

from .acl_stats import locate


def kind(rewards):
    """Full, partial or no credit for the whole group, or a group with unequal rewards."""
    if len(set(rewards)) > 1:
        return "unequal"
    return "all full" if rewards[0] == 1 else "all zero" if rewards[0] == 0 else "all partial"


def shares(name):
    root, policy = locate(name)
    files = sorted((root / policy / "draws").glob("*.json"))
    counts = Counter()
    for f in files:
        rewards = read_json(f)["reward"]
        # One group is one prompt. Its rewards are adjacent.
        counts.update(kind(rewards[i : i + K]) for i in range(0, len(rewards), K))
    total = counts.total()
    return dict(updates=len(files), groups=total, **{k: 100 * n / total for k, n in sorted(counts.items())})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+", help="policies that normalize rewards within one prompt")
    for name in p.parse_args().names:
        print(name, {k: v if isinstance(v, int) else round(v, 1) for k, v in shares(name).items()})

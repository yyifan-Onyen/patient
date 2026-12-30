"""Verify the finite teaching problem for *all* informative policies.

Runs on the logged training pools only. Checks fixed and adaptive tests,
including arbitrary unbalanced choices, by an exhaustive recursion over
attainable survivor sets. An interrogator has access to the public table
and may request only the score of an identifying reply.
"""

import itertools
from collections import Counter
from functools import lru_cache

from .assessment import identity
from .freeze import commit, hashof, load
from .route_fit import ROOT, SIZES, TRIALS, opportunities, public_plan, results, verify


def split_counts(columns):
    # For any set of queries report the number of distinct response vectors.
    return [
        {
            str(size): count
            for size, count in Counter(
                len(set(zip(*subset, strict=True))) for subset in itertools.combinations(columns, m)
            ).items()
        }
        for m in range(1, len(columns) + 1)
    ]


def trees(patterns):
    @lru_cache(None)
    def depths(ids):
        if len(ids) == 1:
            return frozenset({(0,)})
        outcomes = set()
        for w in patterns:
            a = tuple(i for i in ids if w[i])
            b = tuple(i for i in ids if not w[i])
            if not (a and b):
                continue
            for x, y in itertools.product(depths(a), depths(b)):
                outcomes.add(tuple(sorted(1 + c for c in x + y)))
        assert outcomes
        return frozenset(outcomes)

    result = depths(tuple(range(len(patterns[0]))))
    return sorted(result), depths.cache_info().currsize


def linear(rules, bits):
    # Each output is a binary choice of one of three readings, with
    # two optional changes (retraction and complement).
    assert len(rules) == len(bits) == 12
    full = list(itertools.product((0, 1), repeat=4))
    assert set(rules) == {p for p in full if not (p[1] > p[0])}
    ones = []
    for coeff in full:
        v = tuple(sum(a * b for a, b in zip(x, coeff, strict=True)) % 2 for x in rules)
        if bits == v:
            ones.append(coeff)
    assert len(ones) == 1
    return ones[0]


def check(b, t):
    keys = list(opportunities(b, t))
    rules, y = public_plan()
    freq = Counter(tuple(f ^ y[g][0] for f in y[g]) for g in keys)
    assert sum(freq.values()) == len(keys)
    patterns = sorted(freq)
    coefs = [linear(rules, row) for row in patterns]
    lens, states = trees(patterns)
    counts = split_counts(patterns)
    record = load(results(b, t))
    for m, x in record["results"].items():
        assert record["checked"][m] == len(keys)
        assert x["program"] == [1, 1, 1, 0] and len(x["possible"]) == 1
    print(b, t, len(keys), states, lens, counts[3], coefs)
    return dict(
        b=b,
        t=t,
        widths=counts,
        lengths=lens,
        states=states,
        offers=len(keys),
        checks=record["checked"],
        coefs=coefs,
        freq=[freq[k] for k in patterns],
        fit=hashof(record),
    )


def run():
    design = verify()
    items = [check(b, t) for b, t in itertools.product(SIZES, TRIALS)]
    record = dict(design=design, audit=identity("binding/route_audit.py"), outcomes=items)
    commit(ROOT / "all-trees.json", record)
    print(hashof(record))


if __name__ == "__main__":
    run()

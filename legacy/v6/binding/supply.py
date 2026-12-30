"""Complete demonstration sets from a fixed number of graded replies.

This module does not update a model. It computes design probabilities for
independent random orderings of existing finite pools, and implements a
fixed schedule fitted to a distinct survey.
"""

from functools import lru_cache
from math import comb, prod

import numpy as np

EVENTS = ("hit", "mixed")
LIMIT = 96
GRID = (8, 16, 32, 64, 96)
CAPS = (1, 2, 4, 8)
PRIMARY = 32


@lru_cache(None)
def finite(s, n, event, limit=LIMIT):
    """CDF of the first hit or first occurrence of both grades."""
    assert 0 <= s <= n and event in EVENTS

    def at(k):
        assert k > 0
        if k > n:
            # Fill past the end for convolution. No legal budget can ask
            # for these indices (checked independently in bank()).
            k = n
        absent = comb(n - s, k) + (comb(s, k) if event == "mixed" else 0)
        return 1 - absent / comb(n, k)

    return np.array([0.0] + [at(k) for k in range(1, limit + 1)])


@lru_cache(None)
def prior(hits, n, event, limit=LIMIT):
    """Beta(1,1) survey posterior for the next fresh group."""
    assert 0 <= hits <= n and event in EVENTS
    out = [0.0]
    no = yes = 1.0
    a = hits + 1
    b = n - hits + 1
    for k in range(limit):
        no *= (b + k) / (a + b + k)
        yes *= (a + k) / (a + b + k)
        out.append(1 - no - (yes if event == "mixed" else 0.0))
    if event == "mixed":
        out[1] = 0.0
    return np.asarray(out)


def least(event):
    if event not in EVENTS:
        raise ValueError(event)
    return 1 if event == "hit" else 2


def verify_curves(curves, start, limit):
    assert curves.ndim == 2 and curves.shape[1] == limit + 1
    assert (curves[:, 0:start] == 0).all()
    # On the useful range both the hit and the mixed probability are
    # nondecreasing and concave, even conditional on the fixed banks.
    dif = np.diff(curves[:, start - 1 :], axis=1)
    assert dif.min() >= -1.0e-12 and np.diff(dif, axis=1).max() < 1.0e-12


def allocation(curves, event, objective, limit=LIMIT, grid=GRID):
    """Maximize posterior product or posterior sum, using contiguous prefixes.

    Each prompt must receive the minimum number that could achieve the
    requested event. Ties use the earliest prompt, independent of its label.
    """
    k = len(curves)
    start = least(event)
    verify_curves(curves, start, limit)
    assert min(grid) >= k * start and max(grid) <= limit
    if objective == "product":
        if np.any(curves[:, start] == 0):
            # An impossible event on at least one finite bank. All
            # allocations are equivalent for the product in that bank.
            assert np.any(curves[:, -1] == 0)
            return {b: (start,) * (k - 1) + (b - (k - 1) * start,) for b in grid}
        u = np.log(curves[:, start:])
    else:
        assert objective == "sum"
        u = curves[:, start:]
    delta = np.diff(u, axis=1)
    assert np.diff(delta, axis=1).max() < 1.0e-12
    active = np.zeros(k, dtype=int)
    out = {}
    axes = np.arange(k)
    for cost in range(k * start, limit + 1):
        if cost in grid:
            out[cost] = tuple((active + start).tolist())
        if cost == limit:
            break
        j = int(np.argmax(delta[axes, active]))
        active[j] += 1
    assert all(sum(v) == b for b, v in out.items())
    return out


def blocked(curves, chunk, limit=LIMIT):
    """Distribution of total cost when all requests come in blocks of q.

    At budget q*t the policy finishes iff the sum of individual stopping
    times rounded UP to a block is at most q*t. This is simultaneously an
    upper bound over every policy under the same block restriction.
    """
    assert chunk > 0 and limit % chunk == 0
    levels = curves[:, ::chunk]
    pmfs = np.diff(levels, axis=1)
    assert pmfs.min() >= -1.0e-13
    pmfs = np.maximum(0.0, pmfs)
    total = np.array([1.0])
    for pmf in pmfs:
        total = np.convolve(total, np.r_[0.0, pmf])[: limit // chunk + 1]
    ret = np.cumsum(total)[np.arange(limit + 1) // chunk]
    assert ret.max() < 1 + 1.0e-12
    return np.clip(ret, 0.0, 1.0)


def bank(support, survey, event, limit=LIMIT, grid=GRID):
    """One episode. No survey outcome contributes to the scored pool."""
    assert len(support) in (2, 4) and all(b % len(support) == 0 for b in grid)
    k = len(support)
    assert min(n for _, n in support) >= limit - (k - 1) * least(event)
    curves = np.stack([finite(s, n, event, limit) for s, n in support])

    def apply(plan):
        assert all(x <= support[j][1] for z in plan.values() for j, x in enumerate(z))
        return np.asarray([prod(curves[i, x] for i, x in enumerate(plan[b])) for b in grid])

    results = {"equal": apply({b: (b // k,) * k for b in grid})}
    for goal in ("sum", "product"):
        values = []
        for sample in survey:
            assert len(sample) == k
            fitted = np.stack([prior(s, n, event, limit) for s, n in sample])
            plan = allocation(fitted, event, goal, limit, grid)
            values.append(apply(plan))
        results[goal] = np.mean(values, axis=0)
    results["best"] = apply(allocation(curves, event, "product", limit, grid))
    for q in CAPS:
        results[f"block{q}"] = blocked(curves, q, limit)[list(grid)]
    for left, right in [
        ("block8", "block4"),
        ("block4", "block2"),
        ("block2", "block1"),
        ("equal", "best"),
        ("sum", "best"),
        ("product", "best"),
        ("best", "block1"),
    ]:
        assert np.max(results[left] - results[right]) < 1.0e-11, (left, right)
    return results

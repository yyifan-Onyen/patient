"""Sharp finite-sample ranges for one common format fallback.

Each of the two masked prompts occurs twice in an episode. A valid answer
is final. An unparseable answer triggers one independent call to a second
reader, identical across training rules, seeds and claim words. Only two
success probabilities of that reader matter. We bound the difference of
the resulting degree-(2,2) polynomials by exact integer subdivision.
"""

from dataclasses import dataclass
from itertools import product
from math import prod

CORNER = (0, 2, 6, 8)
SCALE = 10_000_000


def pair(first, second, k):
    """Twice the unnormalized quadratic Bernstein coefficients."""
    a, u = first
    b, v = second
    assert 0 <= a <= a + u <= k and 0 <= b <= b + v <= k
    return (2 * a * b, 2 * a * b + a * v + b * u, 2 * (a + u) * (b + v))


def surface(episode, k):
    assert len(episode) == 4
    left = pair(*episode[:2], k)
    right = pair(*episode[2:], k)
    return tuple(a * b for a, b in product(left, right))


def raw(cells, x, y, k):
    assert len(cells) == 4
    return prod((c + n * z) / k for (c, n), z in zip(cells, (x, x, y, y), strict=True))


def triples(axis):
    if axis == 0:
        return ((0, 3, 6), (1, 4, 7), (2, 5, 8))
    assert axis == 1
    return ((0, 1, 2), (3, 4, 5), (6, 7, 8))


def split(q, axis):
    """Two exact child patches, each expressed with denominator multiplied by four."""
    left = [0] * 9
    right = [0] * 9
    for i, j, k in triples(axis):
        a, b, c = q[i], q[j], q[k]
        left[i], left[j], left[k] = 4 * a, 2 * (a + b), a + 2 * b + c
        right[i], right[j], right[k] = a + 2 * b + c, 2 * (b + c), 4 * c
    return tuple(left), tuple(right)


def curvature(q, axis):
    return max(abs(q[i] - 2 * q[j] + q[k]) for i, j, k in triples(axis))


@dataclass(frozen=True)
class Enclosure:
    witness: float
    upper: float
    visited: int


def maximum(q, denom):
    """Lower witness and certified upper bound. All pruning uses integer arithmetic."""
    assert len(q) == 9 and all(type(t) is int for t in q)
    assert type(denom) is int and denom > 0
    pending = [(q, denom)]
    best, scale = max(q[i] for i in CORNER), denom
    ceiling, unit = best, scale
    visited = 0
    while pending:
        patch, d = pending.pop()
        visited += 1
        local = max(patch[i] for i in CORNER)
        if local * scale > best * d:
            best, scale = local, d
        upper = max(patch)
        if (upper * scale - best * d) * SCALE <= d * scale:
            if upper * unit > ceiling * d:
                ceiling, unit = upper, d
            continue
        axis = int(curvature(patch, 1) > curvature(patch, 0))
        parts = split(patch, axis)
        pending.extend((x, 4 * d) for x in sorted(parts, key=max))
    assert 0 <= (ceiling * scale - best * unit) * SCALE <= scale * unit
    return Enclosure(best / scale, ceiling / unit, visited)


def bounds(left, right, k):
    """Average the fixed seeds first. The same fallback must serve them all."""
    assert len(left) == len(right) > 0
    q = [0] * 9
    for a, b in zip(left, right, strict=True):
        for j, (u, v) in enumerate(zip(surface(a, k), surface(b, k), strict=True)):
            q[j] += u - v
    d = 4 * k**4 * len(left)
    hi = maximum(q, d)
    lo = maximum([-z for z in q], d)
    corners = [q[i] / d for i in CORNER]
    assert -lo.upper <= -lo.witness <= min(corners) <= max(corners) <= hi.witness <= hi.upper
    return dict(
        strict=corners[0],
        perfect=corners[-1],
        fixed_low=min(corners),
        fixed_high=max(corners),
        random_low=-lo.upper,
        random_high=hi.upper,
        low_witness=-lo.witness,
        high_witness=hi.witness,
        boxes=hi.visited + lo.visited,
    )

"""Optimal worst-case multiplication of two-claim success at one history.

The construction is a diagnostic. It deliberately increases the probability
of agreement without learning a fact and has no role in the trained policies.
The only argument used to choose the probabilities is a distribution of
possible single-word completions of a masked sentence.
"""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import fsum, hypot, isclose, sqrt


@dataclass(frozen=True)
class Kernel:
    # The next two rows give relative masses CONDITIONAL on a valid draw.
    raw: dict
    mass: dict
    yes: float
    scale: float
    valid: float

    def response(self, claim, transformed):
        row = self.mass if transformed else self.raw
        p = {w: self.valid * v for w, v in row.items()}
        if transformed:
            p[claim] = p.get(claim, 0.0) + self.valid * self.yes
        # Keyed by recovered fact. Predicting 'claim' means confirmation.
        assert abs(fsum(p.values()) - self.valid) < 1.0e-12
        return p


def norm(p, s):
    """A stable version of sum_j hypot(p[j],s) - (n-2)s for s >= 0."""
    if s < 0:
        return fsum(hypot(v, s) for v in p) - (len(p) - 2) * s
    return 2 * s + fsum(v**2 / (hypot(v, s) + s) for v in p)


@lru_cache(maxsize=8192)
def shift(p):
    """Minimize the convex normalizer. p is strictly positive and sorted."""
    assert p and min(p) > 0 and abs(fsum(p) - 1.0) < 1.0e-12
    n = len(p)
    if n <= 2:
        return 0.0, 1.0
    lo, hi = 0.0, 1.0

    def grad(s):
        return fsum(s / hypot(v, s) for v in p) - (n - 2)

    assert grad(lo) < 0 < grad(hi)
    for _ in range(64):
        mid = (lo + hi) / 2
        if grad(mid) > 0:
            hi = mid
        else:
            lo = mid
    s = (lo + hi) / 2
    z = norm(p, s)
    assert 0 < s < 1.0 and 0 < z <= 1.0 + 1.0e-14
    return s, z


def construct(counts, total=None):
    """No target, answer pair, actual proposal, paired history or case ID."""
    assert all(v > 0 for v in counts.values())
    valid = fsum(counts.values())
    if total is None:
        total = valid
    assert total > 0 and 0 <= valid <= total
    if not counts:
        return Kernel({}, {}, 0.0, 1.0, 0.0)
    p = {k: v / valid for k, v in counts.items()}
    s, z = shift(tuple(sorted(p.values())))
    if s == 0.0:
        return Kernel(p, p, 0.0, 1.0, valid / total)
    fixed = {k: (x**2 / (hypot(x, s) + s)) / z for k, x in p.items()}
    yes = 2 * s / z
    assert abs(fsum(fixed.values()) + yes - 1.0) < 1.0e-12
    for k in p:
        assert isclose(fixed[k] * (fixed[k] + yes), (p[k] / z) ** 2, rel_tol=1.0e-12, abs_tol=1.0e-15)
    return Kernel(p, fixed, yes, 1 / (z * z), valid / total)


def sample_bank(proposals):
    """Empty entries retain their probability of failing, even after remapping."""
    return construct(Counter(w for w in proposals if w), len(proposals))


def certificate(q, p):
    """Check the algebraic upper bound for an arbitrary positive kernel.

    q[z][i] is the probability of returning word i when the proposal is z,
    with the diagonal entry encoded as agreement. p is the baseline vector.
    """
    n = len(p)
    assert n >= 2 and len(q) == n and min(p) > 0
    assert all(min(row) > 0 and len(row) == n and abs(fsum(row) - 1) < 1.0e-10 for row in q)
    gamma = min(sqrt(q[i][i] * q[j][i]) / p[i] for i in range(n) for j in range(n) if j != i)
    floors = [(gamma * v) ** 2 / q[i][i] for i, v in enumerate(p)]
    d = 1 - fsum(floors)
    assert all(q[j][j] - b <= d + 1.0e-10 for j, b in enumerate(floors))
    assert gamma * norm(p, d / (2 * gamma)) <= 1.0 + 1.0e-9
    assert gamma * shift(tuple(sorted(p)))[1] <= 1.0 + 1.0e-9
    return gamma

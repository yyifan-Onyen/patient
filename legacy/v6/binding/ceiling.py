"""Scores for confirming a truth and correcting an alternative assertion.

The unit is one history with two independent calls. If the response ignores
the assertion until rendering yes or a corrected word, both probabilities
equal p, and all scores here reduce to p**2. This is a population result.
"""

from math import comb, fsum, sqrt


def capped(a, b, upper=None):
    """Largest degree-two minorant of the product immune to uniform gains.

    The asserted alternative and possible correct value are both chosen
    from any set of size n with 2 <= n <= upper. None allows any finite n.
    """
    assert 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0
    if upper is None:
        return b * min(a, b)
    assert upper >= 2 and isinstance(upper, int)
    return min(a * b, (b + (a - b) / upper) ** 2)


def budget(q, upper=None):
    """For ANY response kernel, sum of worst-case square roots is <= 1."""
    n = len(q)
    assert n >= 2 and (upper is None or upper >= n)
    for row in q:
        assert len(row) == n and min(row) >= 0.0 and fsum(row) <= 1.0 + 1.0e-12
    roots = []
    for i in range(n):
        a = q[i][i]
        b = min(q[j][i] for j in range(n) if j != i)
        value = sqrt(capped(a, b, upper))
        floor = min(sqrt(capped(a, q[j][i], upper)) for j in range(n) if j != i)
        assert abs(floor - value) <= 1.0e-12
        assert value <= (a + (n - 1) * b) / n + 1.0e-12
        roots.append(value)
    assert fsum(roots) <= 1.0 + 1.0e-12
    return roots


def symmetric(a, b, n):
    """A sharpness example for any point above the finite ceiling."""
    assert a > b > 0 and n >= 2
    z = a + (n - 1) * b
    return [[(a if i == j else b) / z for i in range(n)] for j in range(n)]


def finite(x, y, k):
    """x correct confirmations, y correct corrections from k independent draws each."""
    assert k >= 2 and 0 <= x <= k and 0 <= y <= k
    ordinary = x * y / k**2
    # Both estimates use individual outcomes. Only their minimum is biased.
    two = y * (y - 1) / (k * (k - 1))
    return ordinary, min(ordinary, two), capped(x / k, y / k)


def moments(a, b, k):
    """Exact expectation with independent binomials, including sampling bias."""

    def weights(p):
        return [comb(k, i) * p**i * (1 - p) ** (k - i) for i in range(k + 1)]

    values = [[x * y * z for z in finite(i, j, k)] for i, x in enumerate(weights(a)) for j, y in enumerate(weights(b))]
    raw, lower, plug = (fsum(column) for column in zip(*values, strict=True))
    assert abs(raw - a * b) < 1.0e-12 and lower <= capped(a, b) + 1.0e-12
    return dict(population=capped(a, b), ordinary=raw, lower=lower, plugin=plug)

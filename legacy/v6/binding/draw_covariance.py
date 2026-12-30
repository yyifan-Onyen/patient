"""Exact paired Monte Carlo variance for a difference of product estimates.

A row is a pair of Bernoulli vectors from the same per-request seeds, not
a pair of samples from different source profiles. Sampling is independent
across the four cells and across the K draw indices in each cell. Only draws
within one pair are allowed to be dependent. All numerators are integers.
"""

from dataclasses import dataclass
from math import prod, sqrt


@dataclass(frozen=True)
class Moments:
    x: int
    y: int
    cross: int
    lower: int
    upper: int
    denominator: int

    @property
    def difference(self):
        return self.x + self.y - 2 * self.cross


def moments(k, x, y, shared):
    """x and y count successes. shared counts successes in the same draw."""
    assert k >= 2 and len(x) == len(y) == len(shared) > 0
    assert all(
        0 <= a <= k and 0 <= b <= k and max(0, a + b - k) <= c <= min(a, b)
        for a, b, c in zip(x, y, shared, strict=True)
    )
    m = len(x)
    mult = (k - 1) ** m
    base = k**m

    def variance(counts):
        return mult * prod(counts) ** 2 - base * prod(h * (h - 1) for h in counts)

    def covariance(matched):
        return mult * prod(x) * prod(y) - base * prod(a * b - c for a, b, c in zip(x, y, matched, strict=True))

    vx, vy = variance(x), variance(y)
    lo = covariance([max(0, a + b - k) for a, b in zip(x, y, strict=True)])
    hi = covariance([min(a, b) for a, b in zip(x, y, strict=True)])
    observed = covariance(shared)
    out = Moments(vx, vy, observed, vx + vy - 2 * hi, vx + vy - 2 * lo, mult * base**2)
    assert lo <= observed <= hi
    assert hi >= 0 and hi**2 <= vx * vy
    assert 0 <= out.lower <= out.difference <= out.upper
    return out


def combine(items):
    assert len({a.denominator for a in items}) == 1
    n = len(items)
    denom = items[0].denominator * n**2
    value = {k: sum(getattr(z, k) for z in items) for k in ("x", "y", "cross", "difference", "lower", "upper")}
    assert value["difference"] == value["x"] + value["y"] - 2 * value["cross"]
    return dict(
        estimates=n,
        denominator=denom,
        sums=value,
        mc_se=sqrt(value["difference"] / denom),
        independent_se=sqrt((value["x"] + value["y"]) / denom),
        sum_se=sqrt(value["x"] / denom) + sqrt(value["y"] / denom),
        marginal_se_range=[sqrt(value[s] / denom) for s in ("lower", "upper")],
        positive=sum(z.cross > 0 for z in items),
        negative=sum(z.cross < 0 for z in items),
        zero=sum(z.cross == 0 for z in items),
    )

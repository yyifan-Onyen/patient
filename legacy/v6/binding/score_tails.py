"""Exact two-sided matched randomization test for integer success counts.

Uses the ordinary generating function for a sum of independently signed
observations. Used only to check simulation error in the reported test.
"""

import math
import random
from fractions import Fraction
from itertools import product


def two_sided(y):
    """Return the inclusive tail and number of sign patterns on nonzero cases."""
    assert y and all(type(v) is int for v in y)
    units = sum(v != 0 for v in y)
    denominator = 2**units
    if not sum(y):
        return denominator, denominator
    divisor = math.gcd(*y)
    values = sorted(abs(v) // divisor for v in y if v)
    distance = abs(sum(y)) // divisor
    limit = (sum(values) - distance) // 2
    # The two outer tails are disjoint and symmetric. Count just the lower one.
    # Encode count of mass k as digit k in a base larger than the total
    # number of assignments. Degree truncation does not affect lower counts.
    width = units + 1
    mask = (1 << (width * (limit + 1))) - 1
    mass = 1
    for x in values:
        if x > limit:
            break
        mass = (mass + (mass << (width * x))) & mask
    # The low tail sum is less than the radix minus one. At x=1 all
    # coefficients add. The congruence recovers their exact sum.
    left = mass % ((1 << width) - 1)
    assert 0 < left <= denominator // 2
    return 2 * left, denominator


def audit(matrix, scale, summary, seedfield):
    """Input is paired trials by source, in integer multiples of 1/scale."""
    assert len(matrix) == 3 and scale > 0
    by_source = [sum(z) for z in zip(*matrix, strict=True)]
    by_run = list(map(sum, matrix))
    n = len(by_source)
    observed = sum(by_source) / (len(matrix) * n * scale)
    assert math.isclose(summary["delta"], observed, rel_tol=0, abs_tol=1e-12)
    for value, stated in zip(by_run, summary[seedfield], strict=True):
        assert math.isclose(value / (n * scale), stated, rel_tol=0, abs_tol=1e-12)

    def report(x):
        tail, total = two_sided(x)
        return dict(
            n=len(x),
            wins=sum(z > 0 for z in x),
            ties=x.count(0),
            losses=sum(z < 0 for z in x),
            extreme=tail,
            patterns=total,
            p=tail / total,
        )

    return dict(effect=observed, mc=summary["p"], sources=report(by_source), trials=report(by_run))


def family(results):
    assert len(results) == 2

    def q(key):
        record = results[key]["sources"]
        return Fraction(record["extreme"], record["patterns"])

    first, second = sorted(results, key=q)
    x = min(Fraction(1), 2 * q(first))
    y = max(x, q(second))
    for k, corrected in [(first, x), (second, y)]:
        results[k]["exact_holm"] = float(corrected)
        results[k]["exact_significant"] = bool(corrected < Fraction(1, 20))
    prior = 0.0
    for weight, k in zip((2, 1), sorted(results, key=lambda key: results[key]["mc"]), strict=True):
        prior = min(1.0, max(prior, weight * results[k]["mc"]))
        results[k]["mc_holm"] = prior
        results[k]["same_threshold"] = (prior < 0.05) == results[k]["exact_significant"]
    return results


def test():
    def compare(y):
        ref = [v for v in y if v]
        n = sum(
            abs(sum(x * s for x, s in zip(ref, signs, strict=True))) >= abs(sum(y))
            for signs in product([-1, 1], repeat=len(ref))
        )
        assert (n, 2 ** len(ref)) == two_sided(y)

    for n in range(1, 7):
        for y in product(range(-2, 3), repeat=n):
            compare(y)
    rng = random.Random(3246)
    for _ in range(100):
        compare([rng.randrange(-28, 29) * 42 for _ in range(11)])
    for n in (3, 120, 240, 1024):
        assert two_sided([1] * n) == (2, 2**n)
        r = n // 3
        assert two_sided([1] * (n - r) + [-1] * r) == (2 * sum(math.comb(n, i) for i in range(r + 1)), 2**n)
    print("Checked all small signed counts, independent enumeration and binomial cases.")


if __name__ == "__main__":
    test()

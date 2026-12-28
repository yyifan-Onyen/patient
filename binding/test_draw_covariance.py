"""Enumerate small joint laws independently of the implementation."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod
from random import Random
from unittest import TestCase

from .draw_covariance import combine, moments


def counts(k):
    # Sequence order: 00, 01, 10, 11.
    for seq in product(range(4), repeat=k):
        x = sum(z // 2 for z in seq)
        y = sum(z % 2 for z in seq)
        xy = seq.count(3)
        yield seq, (x, y, xy)


def law(weights, k):
    probs = Counter()
    for seq, obs in counts(k):
        prob = prod(weights[c] for c in seq)
        if prob:
            probs[obs] += prob
    assert sum(probs.values()) == sum(weights) ** k
    return probs


class PairedSampling(TestCase):
    def test_exact_law(self):
        for k, weights in (
            (2, [(2, 1, 1, 2), (1, 4, 2, 3), (7, 2, 1, 0), (1, 1, 2, 4)]),
            (2, [(0, 5, 5, 0)] * 4),
            (3, [(2, 1, 3, 8), (1, 3, 1, 1)]),
            (3, [(0, 0, 1, 0), (2, 0, 0, 1), (2, 3, 1, 0)]),
            (8, [(0, 1, 1, 1), (3, 1, 0, 5)]),
        ):
            m = len(weights)
            pieces = [list(law(u, k).items()) for u in weights]
            total = prod(sum(u) ** k for u in weights)
            mass = mean = second = expect = cross = baseline = 0
            for state in product(*pieces):
                terms, prob = zip(*state, strict=True)
                x, y, c = zip(*terms, strict=True)
                value = prod(x) - prod(y)
                p = prod(prob)
                z = moments(k, x, y, c)
                mass += p
                mean += p * value
                second += p * value**2
                expect += p * z.difference
                cross += p * z.cross
                baseline += p * prod(x) * prod(y)
            self.assertEqual(mass, total)
            px = prod(Fraction(w[2] + w[3], sum(w)) for w in weights)
            py = prod(Fraction(w[1] + w[3], sum(w)) for w in weights)
            self.assertEqual(Fraction(mean, total * k**m), px - py)
            self.assertEqual(
                Fraction(expect, total * z.denominator), Fraction(second, total * k ** (2 * m)) - (px - py) ** 2
            )
            self.assertEqual(Fraction(cross, total * z.denominator), Fraction(baseline, total * k ** (2 * m)) - px * py)

    def test_all_extrema(self):
        for k in range(2, 6):
            states = {x for seq, x in counts(k)}
            for a, b in product(states, repeat=2):
                x, y, c = zip(a, b, strict=True)
                calc = moments(k, x, y, c)
                span = [range(max(0, t + v - k), min(t, v) + 1) for t, v in zip(x, y, strict=True)]
                legal = [moments(k, x, y, w).difference for w in product(*span)]
                self.assertEqual((min(legal), max(legal)), (calc.lower, calc.upper))

    def test_main_dimensions(self):
        random = Random(584)
        collection = []
        for _ in range(5000):
            x, y = ([random.randrange(9) for _ in range(4)] for _ in range(2))
            c = [random.randint(max(0, a + b - 8), min(a, b)) for a, b in zip(x, y, strict=True)]
            z = moments(8, x, y, c)
            swapped = moments(8, y, x, c)
            self.assertEqual((z.x, z.y, z.cross), (swapped.y, swapped.x, swapped.cross))
            self.assertEqual(z.difference, moments(8, y, x, c).difference)
            self.assertEqual(moments(8, x, x, x).difference, 0)
            collection.append(z)
        r = combine(collection)
        self.assertLessEqual(r["marginal_se_range"][0], r["mc_se"])
        self.assertGreaterEqual(r["marginal_se_range"][1], r["mc_se"])

    def test_bad_counts(self):
        with self.assertRaises(AssertionError):
            moments(8, [8, 1], [8, 4], [4, 1])
        with self.assertRaises(AssertionError):
            moments(1, [1], [1], [1])
        with self.assertRaises(AssertionError):
            moments(8, [2], [2], [3])

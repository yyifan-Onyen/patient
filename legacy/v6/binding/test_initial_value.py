"""Finite checks for the independent sampling diagnostic."""

import itertools
import math
import unittest

from .initial_joint import estimate, scored, verify_order, weighted_range
from .initial_value import collisions, estimates, interval


def binomial(x, size):
    return [math.comb(size, j) * x**j * (1 - x) ** (size - j) for j in range(size + 1)]


class Selection(unittest.TestCase):
    def test_bias(self):
        for n, k, ps in [(4, 2, (0.05, 0.25, 0.7, 0.9)), (5, 3, (0.0, 0.15, 0.33, 0.7)), (9, 8, (1.0, 0.9, 0.4, 0.5))]:
            marginals = [binomial(p, n) for p in ps]
            target = scored(ps, k)
            full = math.prod(ps)
            total = [[0.0, 0.0] for _ in ps]
            integrated = 0.0
            for counts in itertools.product(range(n + 1), repeat=4):
                mass = math.prod(marginals[j][s] for j, s in enumerate(counts))
                if mass == 0:
                    continue
                integrated += mass
                vals = estimates([(s, n) for s in counts], k)
                self.assertLessEqual(max(x[1] for x in vals), k * math.prod(s / n for s in counts) + 1.0e-14)
                for j, row in enumerate(vals):
                    for i in (0, 1):
                        total[j][i] += row[i] * mass
            self.assertAlmostEqual(integrated, 1)
            for a, b in zip(total, target, strict=True):
                for x, y in zip(a, b, strict=True):
                    self.assertAlmostEqual(x, y, 12)
            self.assertLessEqual(max(x[1] for x in target), k * full + 1.0e-14)

    def test_missing(self):
        for s in range(95):
            vals = estimates([(s, 95), (1, 96), (90, 96), (0, 96)])
            self.assertEqual(sum(x[1] for x in vals), 0.0)
        self.assertEqual(len(collisions()), 4)
        self.assertEqual(verify_order(), 495)

    def test_uniform(self):
        a = [1 / 8] * 8
        z = estimates([(6, 10)] * 4) * 2
        val, lo, hi = weighted_range(z, a, 0, 10)
        self.assertAlmostEqual(val, 0.4 * 0.6**3)
        self.assertLessEqual(lo, val)
        self.assertGreaterEqual(hi, val)
        r = estimate(z, dict(paired=a, shuffle=a), 10)
        self.assertTrue(all(x["difference"] == [0.0, 0.0, 0.0] for x in r.values()))

    def test_interval(self):
        for n in [1, 16, 832.3]:
            self.assertAlmostEqual(interval(0.0, n, 0.023)[1], 1 - 0.023 ** (1 / n))
            self.assertAlmostEqual(interval(1.0, n, 0.023)[0], 0.023 ** (1 / n))
        for n in (4, 10, 30):
            for p in (0.001, 0.13, 0.5, 0.75, 0.99):
                tails = [0.0, 0.0]
                for s, prob in enumerate(binomial(p, n)):
                    lo, hi = interval(s / n, n, 0.04)
                    if hi < p:
                        tails[0] += prob
                    if lo > p:
                        tails[1] += prob
                self.assertLessEqual(max(tails), 0.04)

    def test_shared_event(self):
        # For three independent episodes and one look, enumerate the joint
        # distribution of weighted scores. The count does not depend on which
        # of the four positions is the unique error.
        for k in (2, 4):
            rows = [(0.1, 0.8, 0.5, 0.99), (0.51, 0.44, 0.39, 0.54), (0.01, 0.03, 0.8, 0.8)]
            weights = [[0.55, 0.03, 0.0, 0.01], [0.15, 0.0, 0.0, 0.0], [0.08, 0.05, 0.02, 0.11]]
            for term in (0, 1):
                scores = [scored(row, k) for row in rows]
                probs = [[x[term] for x in group] for group in scores]
                for p in probs:
                    p.append(1 - sum(p))
                truth = sum(
                    sum(x * y for x, y in zip(w, p[:4], strict=True)) for w, p in zip(weights, probs, strict=True)
                )
                cap = [max(w) for w in weights]
                m = sum(cap)
                for alpha in (-4.0, -1.0, 0.3, 2.0, 5.0):
                    mgf = 0.0
                    for profile in itertools.product(range(5), repeat=len(rows)):
                        mass = math.prod(p[j] for p, j in zip(probs, profile, strict=True))
                        observation = sum([*w, 0.0][j] for w, j in zip(weights, profile, strict=True))
                        mgf += mass * math.exp(alpha * observation / max(cap))
                    bound = (1 + (math.exp(alpha) - 1) * truth / m) ** (m / max(cap))
                    self.assertLessEqual(mgf, bound + 1.0e-10)


if __name__ == "__main__":
    unittest.main()

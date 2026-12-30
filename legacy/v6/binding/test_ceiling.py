"""Independent checks of the score inequalities and finite-sample behavior."""

from fractions import Fraction
from itertools import product
from unittest import TestCase, main

import numpy as np

from .ceiling import budget, capped, moments, symmetric
from .hedge import construct


def rational(n, k):
    rows = [v for v in product(range(k + 1), repeat=n) if sum(v) <= k]
    checked = 0
    for q in product(rows, repeat=n):
        for upper in (n, n + 1, None):
            # Verify the squared bound by exact integer comparisons. The floor
            # uses all false alternatives, never just one chosen alternative.
            for i in range(n):
                a, b = q[i][i], min(q[j][i] for j in range(n) if i != j)
                cap = min(a * b, (b + Fraction(a - b, upper)) ** 2) if upper else b * min(a, b)
                assert n * n * cap <= (a + (n - 1) * b) ** 2
        checked += 1
        budget([[v / k for v in row] for row in q])
    return checked


class Tests(TestCase):
    def test_baseline(self):
        for n in range(2, 18):
            p = np.arange(1, n + 1, dtype=float)
            p /= p.sum()
            for upper in (n, n + 5, None):
                for x, y in zip(p, budget([p] * n, upper), strict=True):
                    self.assertAlmostEqual(x, y)
                for x in np.arange(0, 11) / 10:
                    for y in np.arange(0, 11) / 10:
                        self.assertLessEqual(capped(x, y, upper), x * y + 1.0e-13)
                        self.assertAlmostEqual(capped(x, y, 2), x * y)

    def test_small(self):
        counts = [rational(n, k) for n, k in ((2, 8), (3, 3), (4, 1))]
        self.assertEqual(counts, [2025, 8000, 625])
        print("Exact kernels", sum(counts))

    def test_any(self):
        rng = np.random.default_rng(273377)
        for n in range(2, 17):
            for _ in range(64):
                q = rng.dirichlet(np.ones(n) * 0.4, size=n)
                for upper in (n, n + 5, None):
                    budget(q, upper)
                    budget(q * rng.random((n, 1)), upper)
                p = rng.dirichlet(np.ones(n))
                h = construct(dict(enumerate(p)))
                responses = [h.response(i, True) for i in range(n)]
                kernel = [[v.get(i, 0.0) for i in range(n)] for v in responses]
                roots = budget(kernel)
                if n > 2:
                    self.assertLess(min(x - y for x, y in zip(roots, p, strict=True)), 0)
                self.assertGreaterEqual(h.scale, 1 - 1.0e-12)

    def test_tight(self):
        for n in range(3, 14):
            for d in (1.01, 1.5, 2, n - 1):
                a, b = 1, 1 / d
                q = symmetric(a, b, n)
                roots = budget(q, n)
                for v in roots:
                    self.assertAlmostEqual(v, 1 / n)
                s = a + (n - 1) * b
                self.assertAlmostEqual(capped(a, b, n), (s / n) ** 2)
                self.assertGreater((capped(a, b, n) + 1.0e-7) / s**2, 1 / n**2)
                self.assertLess(capped(q[0][0], q[1][0]), 1 / n**2)
        q = symmetric(1.0, 1.0 / 3, 4)
        self.assertAlmostEqual(q[0][0] * q[1][0], 1.0 / 12)
        self.assertAlmostEqual(capped(q[0][0], q[1][0]), 1.0 / 36)
        self.assertAlmostEqual(capped(q[0][0], q[1][0], 4), 1.0 / 16)

    def test_sampling(self):
        for k in (2, 4, 8, 16):
            for i, j in product(range(11), repeat=2):
                moments(i / 10, j / 10, k)
        for k in (4, 8, 16, 32, 64, 128):
            d = moments(0.5, 0.5, k)
            self.assertTrue(d["lower"] < d["plugin"] < d["population"])
            print("Equal rates", k, d)


if __name__ == "__main__":
    main()

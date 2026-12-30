"""Numerical checks against the full unconstrained claim-by-word table."""

import math
from itertools import combinations, product
from unittest import TestCase, main

import numpy as np
from scipy.optimize import minimize

from .hedge import certificate, construct, sample_bank


def free_table(p):
    """Independent convex formulation in the logs of all table entries."""
    n = len(p)
    eye = np.eye(n * n + 1)
    ij = [(i, j) for i in range(n) for j in range(n) if i != j]
    mat = np.array([eye[i * n + i] + eye[j * n + i] - eye[-1] for i, j in ij])
    target = np.array([2 * math.log(p[i]) for i, _j in ij])

    def budget(u):
        return 1 - np.exp(u[:-1].reshape(n, n)).sum(1)

    def dbudget(u):
        return -np.vstack([np.exp(u[i * n : i * n + n]) @ eye[i * n : i * n + n] for i in range(n)])

    start = np.r_[np.tile(np.log(p), n), 0.0]
    # Column scaling reduces numerical error in the solver on rare words.
    scale = np.r_[1 / np.tile(p, n), 1.0]
    result = minimize(
        lambda u: -u[-1],
        start / scale,
        method="SLSQP",
        jac=lambda u: -eye[-1],
        constraints=[
            dict(type="ineq", fun=lambda u: budget(u * scale), jac=lambda u: dbudget(u * scale) * scale),
            dict(type="ineq", fun=lambda u: mat @ (u * scale) - target, jac=lambda u: mat * scale),
        ],
        options=dict(ftol=1.0e-11, maxiter=300),
    )
    assert result.success, result.message
    return math.exp(result.x[-1])


class Tests(TestCase):
    def test_uniform(self):
        for n in range(2, 101):
            out = construct({i: 1 for i in range(n)})
            self.assertAlmostEqual(out.scale, n * n / (4 * (n - 1)))
            self.assertAlmostEqual(out.response(0, True)[0], 0.5)
            self.assertAlmostEqual(out.response(0, True)[1], 0.5 / (n - 1))

    def test_integer(self):
        count = 0
        for n in range(2, 9):
            for breaks in combinations(range(1, 9), n):
                v = tuple(b - a for a, b in zip((0, *breaks[:-1]), breaks, strict=True))
                count += 1
                p = tuple(a / sum(v) for a in v)
                r = construct(dict(enumerate(v)))
                q = [list(r.response(i, True).values()) for i in range(n)]
                self.assertAlmostEqual(certificate(q, p) ** 2, r.scale)
        self.assertEqual(count, 247)

    def test_arbitrary(self):
        random = np.random.default_rng(278)
        for n in range(2, 14):
            for _ in range(50):
                p = tuple(random.dirichlet(np.ones(n)))
                q = random.dirichlet(np.ones(n), size=n)
                certificate(q, p)
                r = construct(dict(enumerate(p)))
                self.assertGreaterEqual(r.scale, 1 - 1.0e-13)
                self.assertLessEqual(r.scale, n * n / (4 * (n - 1)) + 1.0e-10)

    def test_general_solver(self):
        random = np.random.default_rng(42)
        for n in range(2, 9):
            for _ in range(8):
                p = random.dirichlet(np.ones(n))
                exact = construct(dict(enumerate(p))).scale
                self.assertAlmostEqual(free_table(p), exact, places=9)

    def test_invalid(self):
        self.assertEqual(sample_bank(["", ""]).response("a", True), {"a": 0.0})
        for x in [["", "a"], ["a", "a", "b", ""], ["a", "b", "c", ""]]:
            r = sample_bank(x)
            for z in "abcd":
                for alt in (True, False):
                    self.assertAlmostEqual(sum(r.response(z, alt).values()), (len(x) - 1) / len(x))
        self.assertEqual(sample_bank(["a"] * 8).yes, 0.0)

    def test_independent_banks(self):
        # Draw two independent banks of size 4. Enumerate the exact marginal
        # response probabilities, including a fourth symbol for invalid draws.
        for p in ((0.25,) * 4, (0.1, 0.35, 0.5, 0.05), (0.3, 0.6, 0.1, 0.0)):
            yes = np.zeros(3)
            replace = np.zeros(3)
            for draw in product(range(4), repeat=4):
                prob = math.prod(p[k] for k in draw)
                bank = sample_bank(["abc"[k] if k < 3 else "" for k in draw])
                for i, v in enumerate("abc"):
                    yes[i] += prob * bank.response(v, True)[v]
                    replace[i] += prob * bank.response("x", True).get(v, 0)
            self.assertTrue(np.all(yes * replace > np.square(p[:3])))


if __name__ == "__main__":
    main()

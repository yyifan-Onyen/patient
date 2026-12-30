"""Finite checks for the closed-form repair bound."""

from itertools import product
from math import isclose
from random import Random

from .repair_range import SCALE, bounds, maximum, raw, split, surface


def evaluate(q, x, y):
    def basis(t):
        return ((1 - t) ** 2, 2 * t * (1 - t), t**2)

    return sum(w * a * b for w, (a, b) in zip(q, product(basis(x), basis(y)), strict=True))


def test_stochastic():
    ok = 8, 0
    miss = 0, 8
    left = [(ok, miss, ok, ok)]
    right = [(miss, miss, ok, ok)]
    stats = bounds(left, right, 8)
    assert stats["fixed_high"] == stats["fixed_low"] == stats["random_low"] == 0
    assert stats["high_witness"] == stats["random_high"] == 0.25
    assert bounds(right, left, 8)["random_low"] == -0.25
    # Requiring a common backup across seeds can be stricter than
    # optimizing each seed separately.
    x = bounds([*left, *right], [*right, *left], 8)
    assert x["random_low"] == x["random_high"] == 0


def test_polynomial():
    rng = Random(2701)
    values = [(c, u) for c, u in product(range(9), repeat=2) if c + u <= 8]
    for _ in range(500):
        e = rng.choices(values, k=4)
        x, y = rng.random(), rng.random()
        q = surface(e, 8)
        value = evaluate(q, x, y)
        assert isclose(value / (4 * 8**4), raw(e, x, y, 8), abs_tol=1e-10)
        for axis in (0, 1):
            i, j = split(q, axis)
            u = [x, y]
            choice = i if u[axis] < 0.5 else j
            u[axis] = (2 * u[axis]) % 1
            assert isclose(evaluate(choice, *u) / 4, value, abs_tol=1e-10)


def test_grid():
    rng = Random(2702)
    for _ in range(120):
        q = [rng.randint(-999, 999) for _ in range(9)]
        hi = maximum(q, 1000)
        assert hi.upper - hi.witness <= 1 / SCALE + 1e-12
        assert all(evaluate(q, a / 16, b / 16) / 1000 <= hi.upper + 1e-12 for a, b in product(range(17), repeat=2))
    # Concave quadratic peak, off-grid in both directions
    # -(3x-1)^2 - (5y-3)^2 + 2
    v = [2 - a - b for a, b in product((1, -2, 4), (9, -6, 4))]
    hi = maximum(v, 20)
    assert hi.witness <= 0.1 <= hi.upper and hi.upper - hi.witness <= 1 / SCALE


if __name__ == "__main__":
    test_stochastic()
    test_polynomial()
    test_grid()
    print("Constant, mixed, interior, 500 random patches and 120 grid checks passed.")

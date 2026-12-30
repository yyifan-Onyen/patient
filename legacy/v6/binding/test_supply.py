"""Small exhaustive checks for complete demonstration acquisition."""

from itertools import combinations, product
from math import comb, prod

import numpy as np

from . import supply as s


def compositions(n, k, minimum):
    if k == 1:
        if n >= minimum:
            yield (n,)
    else:
        for a in range(minimum, n - minimum * (k - 1) + 1):
            for rest in compositions(n - a, k - 1, minimum):
                yield (a, *rest)


def first_time(v, n, event):
    if not v or (event == "mixed" and len(v) == n):
        return n + 1
    if event == "hit":
        return v[0]
    return max(v[0], min(set(range(1, n + 1)) - set(v)))


def probabilities():
    count = 0
    for n in range(1, 10):
        for a in range(n + 1):
            for event in s.EVENTS:
                times = [first_time(p, n, event) for p in combinations(range(1, n + 1), a)]
                exact = [sum(x <= j for x in times) / len(times) for j in range(n + 1)]
                np.testing.assert_allclose(s.finite(a, n, event, n), exact, atol=1.0e-13)
                # Integrate over beta posterior via the beta-binomial mass.
                cdf = [0.0]
                for j in range(1, n + 1):
                    vals = [comb(i + a, a) * comb(j - i + n - a, n - a) / comb(n + j + 1, n + 1) for i in range(j + 1)]
                    assert abs(sum(vals) - 1) < 1.0e-12
                    cdf.append(sum(vals[1:] if event == "hit" else vals[1:-1]))
                np.testing.assert_allclose(s.prior(a, n, event, n), cdf, atol=1.0e-13)
                count += 1
    return count


def optimal_fixed():
    rng = np.random.default_rng(619)
    count = 0
    limit = 15
    for event, fn, k in product(s.EVENTS, (s.finite, s.prior), (2, 3, 4)):
        for _ in range(12):
            curves = np.stack([fn(int(a), limit, event, limit) for a in rng.integers(limit + 1, size=k)])
            grid = range(k * s.least(event), limit + 1)
            for objective, op in (("product", prod), ("sum", sum)):
                solution = s.allocation(curves, event, objective, limit, grid)

                def value(cnt, op=op, curves=curves):
                    return op(curves[j, a] for j, a in enumerate(cnt))

                for b in grid:
                    oracle = max(map(value, compositions(b, k, s.least(event))))
                    assert abs(oracle - value(solution[b])) < 1.0e-10
                    count += 1
    return count


def adaptive():
    total = 0
    for n in (4, 6):
        for k in (2, 3):
            count = range(1, n, 2)
            for support in product(count, repeat=k):
                for event in s.EVENTS:
                    times = [[first_time(v, n, event) for v in combinations(range(1, n + 1), h)] for h in support]
                    cdf = np.stack([s.finite(h, n, event, n) for h in support])
                    for q in (1, 2):
                        all_times = np.array(list(product(*times)))
                        spent = ((all_times + q - 1) // q * q).sum(1)
                        probs = np.array([(spent <= b).mean() for b in range(n + 1)])
                        np.testing.assert_allclose(probs, s.blocked(cdf, q, n), atol=1.0e-14)
                        total += len(spent)
    return total


def test_probabilities():
    assert probabilities() > 0


def test_best_fixed():
    assert optimal_fixed() > 0


def test_streams():
    assert adaptive() > 0


if __name__ == "__main__":
    print(probabilities(), "CDFs,", optimal_fixed(), "fixed optima,", adaptive(), "ordered completion costs")
